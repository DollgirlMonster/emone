"""Tests for `tools/prepare_inkling2.py` against a synthetic checkpoint.

    cd benchmark && python3 -m unittest test_prepare_inkling2

The checkpoint is the real one's config with every size shrunk (hidden 64,
four experts, eight positions of relative bias) and the real
`hf_quant_config.json`, so every tensor name, format and layer kind is the
real model's; only the sizes differ. Its tensors are random, written by a
safetensors writer local to this file, and each output is held to the source
with the transform computed here, independently of the converter. Needs only
numpy; when `safetensors` is installed, one output file is also read with it.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import hashlib
import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import prepare_inkling2 as prep  # noqa: E402
import inkling2_tensors as plan_mod  # noqa: E402
from inkling2_model import Config  # noqa: E402

FIX = plan_mod.FIXTURES
NUMPY = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "F8_E4M3": np.uint8}


def small_config() -> dict:
    doc = json.loads((FIX / "config.json").read_text())
    t = doc["text_config"]
    t.update(
        hidden_size=64,
        num_attention_heads=4,
        swa_num_attention_heads=4,
        num_key_value_heads=2,
        swa_num_key_value_heads=2,
        head_dim=16,
        swa_head_dim=16,
        d_rel=4,
        rel_extent=8,
        sliding_window_size=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=32,
        vocab_size=40,
        unpadded_vocab_size=37,
    )
    t["loop_config"]["gate_rank"] = 4
    return doc


def write_safetensors(path: pathlib.Path, arrays: dict[str, tuple[str, np.ndarray]]) -> None:
    header, at, blobs = {"__metadata__": {"format": "pt"}}, 0, []
    for name, (dtype, a) in arrays.items():
        raw = np.ascontiguousarray(a).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [at, at + len(raw)]}
        blobs.append(raw)
        at += len(raw)
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"".join(blobs))


def read_safetensors(path: pathlib.Path) -> tuple[dict[str, np.ndarray], dict, int]:
    raw = path.read_bytes()
    (size,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + size])
    meta = header.pop("__metadata__", None)
    out = {}
    for name, info in header.items():
        b, e = info["data_offsets"]
        out[name] = np.frombuffer(
            raw[8 + size + b : 8 + size + e], dtype=NUMPY[info["dtype"]]
        ).reshape(info["shape"])
    return out, {"meta": meta, "header": header}, 8 + size


def synthetic(rng: np.random.Generator, doc: dict) -> dict[str, tuple[str, np.ndarray]]:
    """Random tensors in exactly the plan's names, dtypes and primary shapes."""
    quant = json.loads((FIX / "hf_quant_config.json").read_text())
    plan = plan_mod.plan(Config.from_dict(doc), quant)
    arrays: dict[str, tuple[str, np.ndarray]] = {}
    for t in plan:
        if t.stored == "f32":
            arrays[t.name] = ("F32", rng.normal(0, 1, t.shape).astype(np.float32))
        elif t.stored == "bf16":
            bits = rng.normal(0, 1, t.shape).astype(np.float32).view(np.uint32) >> 16
            arrays[t.name] = ("BF16", bits.astype(np.uint16))
        elif t.stored == "nvfp4":
            arrays[t.name] = ("U8", rng.integers(0, 256, t.shape, dtype=np.uint8))
        else:
            w = rng.integers(0, 256, t.shape, dtype=np.uint8)
            w[(w & 0x7F) == 0x7F] = 0x3C
            arrays[t.name] = ("F8_E4M3", w)
        for name, (dtype, shape) in t.companions.items():
            if name.endswith("_amax"):
                arrays[name] = (dtype, rng.uniform(0, 6, shape).astype(np.float32))
            elif name.endswith("_denominator"):
                arrays[name] = (dtype, np.array([2688.0], dtype=np.float32))
            elif t.stored == "nvfp4":
                arrays[name] = (dtype, rng.integers(0, 0x7F, shape, dtype=np.uint8))
            else:
                arrays[name] = (dtype, rng.integers(110, 140, shape, dtype=np.uint8))
    # outside the text model: skipped
    arrays["model.visual.proj_in.weight"] = ("BF16", np.zeros((3, 5), dtype=np.uint16))
    return arrays


class Checkpoint:
    """A synthetic checkpoint directory, one file or sharded."""

    def __init__(self, root: pathlib.Path, arrays=None, doc=None, sharded=False, seed=7):
        self.dir = root / "src"
        self.dir.mkdir()
        self.doc = doc or small_config()
        self.arrays = (
            arrays if arrays is not None else synthetic(np.random.default_rng(seed), self.doc)
        )
        (self.dir / "config.json").write_text(json.dumps(self.doc))
        (self.dir / "hf_quant_config.json").write_text((FIX / "hf_quant_config.json").read_text())
        (self.dir / "tokenizer_config.json").write_text("{}")
        if not sharded:
            write_safetensors(self.dir / "model.safetensors", self.arrays)
            return
        names = list(self.arrays)
        parts = {
            "model-00001-of-00002.safetensors": names[::2],
            "model-00002-of-00002.safetensors": names[1::2],
        }
        weight_map = {}
        for file, part in parts.items():
            write_safetensors(self.dir / file, {n: self.arrays[n] for n in part})
            weight_map.update({n: file for n in part})
        (self.dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )

    def src(self, name: str) -> np.ndarray:
        return self.arrays[name][1]


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*args)


class ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(cls.tmp.name)
        cls.ckpt = Checkpoint(root)
        cls.out = root / "out"
        cls.manifest = prep.convert(cls.ckpt.dir, cls.out)
        cls.got: dict[str, np.ndarray] = {}
        cls.layouts = {}
        for path in sorted(cls.out.glob("*.safetensors")):
            arrays, info, data_start = read_safetensors(path)
            cls.got.update(arrays)
            cls.layouts[path.name] = (info, data_start)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_files_and_manifest(self):
        names = sorted(p.name for p in self.out.iterdir())
        self.assertIn("globals.safetensors", names)
        self.assertIn("layer-23.safetensors", names)
        self.assertIn("inkling2.json", names)
        self.assertIn("tokenizer_config.json", names)
        self.assertFalse([n for n in names if n.endswith(".partial")])
        self.assertEqual(self.manifest["format"], "inkling2-snapshot")
        self.assertEqual(set(self.manifest["tensors"]), set(self.got))
        on_disk = json.loads((self.out / "inkling2.json").read_text())
        self.assertEqual(on_disk["tensors"], self.manifest["tensors"])
        for name, info in self.manifest["tensors"].items():
            self.assertEqual(list(self.got[name].shape), info["shape"], name)
        self.assertFalse([n for n in self.got if "visual" in n])

    def test_file_sizes_and_hashes(self):
        files = self.manifest["files"]
        self.assertEqual(set(files), {p.name for p in self.out.glob("*.safetensors")})
        for name, info in files.items():
            raw = (self.out / name).read_bytes()
            self.assertEqual(
                info, {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}, name
            )

    def test_tensor_count(self):
        plan = plan_mod.plan(
            Config.from_dict(self.ckpt.doc), json.loads((FIX / "hf_quant_config.json").read_text())
        )
        packed = [t for t in plan if t.stored in ("nvfp4", "mxfp8")]
        nvfp4 = [t for t in packed if t.stored == "nvfp4"]
        # the two cross-pass tensors become twelve, every packed weight gains a scale, NVFP4 an outer scale
        self.assertEqual(len(self.got), len(plan) - 2 + 12 + len(packed) + len(nvfp4))

    def test_data_is_64_aligned_and_contiguous(self):
        for file, (info, data_start) in self.layouts.items():
            self.assertEqual(data_start % 64, 0, file)
            self.assertEqual(info["meta"], {"format": "inkling2-snapshot"})
            ranges = sorted(v["data_offsets"] for v in info["header"].values())
            self.assertEqual(ranges[0][0], 0)
            for (_, end), (begin, _) in itertools.pairwise(ranges):
                self.assertEqual(end, begin, file)
            self.assertEqual(ranges[-1][1] + data_start, (self.out / file).stat().st_size)

    def test_copies_are_exact(self):
        s = self.ckpt.src
        for out, src in (
            ("embed", "model.llm.embed.weight"),
            ("unembed", "model.llm.unembed.weight"),
            ("layers.3.attn.wq", "model.llm.layers.3.attn.wq_du.weight"),
            ("layers.5.q_norm", "model.llm.layers.5.q_input_norm.weight"),
            ("layers.7.router_bias", "model.llm.layers.7.mlp.gate.bias"),
            ("layers.9.loop.k.down", "model.llm.layers.9.controllers.k.down_weight"),
            ("layers.2.experts.w13", "model.llm.layers.2.mlp.experts.w13_weight"),
            ("layers.2.experts.w13_scale", "model.llm.layers.2.mlp.experts.w13_weight_scale"),
            ("layers.21.experts.w2", "model.llm.layers.21.mlp.experts.w2_weight"),
            ("layers.21.experts.w2_scale", "model.llm.layers.21.mlp.experts.w2_weight_scale"),
        ):
            np.testing.assert_array_equal(self.got[out], s(src), err_msg=out)
            self.assertEqual(self.got[out].dtype, s(src).dtype, out)

    def test_transforms(self):
        s, g = self.ckpt.src, self.got
        # local layer: squeeze [C, 1, K]; global layer: flip the taps and transpose [K, C]
        np.testing.assert_array_equal(
            g["layers.4.attn.k_conv"], s("model.llm.layers.4.attn.k_sconv.weight")[:, 0, :]
        )
        static = s("model.llm.layers.5.attn.v_sconv.static_w")
        self.assertEqual(g["layers.5.attn.v_conv"].shape, (32, 4))
        for c in range(32):
            for i in range(4):
                self.assertEqual(g["layers.5.attn.v_conv"][c, i], static[3 - i, c])
        np.testing.assert_array_equal(
            g["layers.0.ffn_post_conv"], s("model.llm.layers.0.mlp_sconv.weight")[:, 0, :]
        )
        np.testing.assert_array_equal(
            g["layers.11.attn.rel_table"], s("model.llm.layers.11.attn.rel_logits_proj.proj").T
        )
        # attn_queries.{i} feeds layer i + 1; mlp_queries.{i} is layer i's
        np.testing.assert_array_equal(
            g["layers.1.attn_query"], s("model.llm.attn_res.attn_queries.0")
        )
        np.testing.assert_array_equal(
            g["layers.5.attn_query"], s("model.llm.attn_res.attn_queries.4")
        )
        self.assertEqual(g["layers.5.attn_query"].shape, (3, 64))
        self.assertNotIn("layers.0.attn_query", g)
        np.testing.assert_array_equal(
            g["layers.0.ffn_query"], s("model.llm.attn_res.mlp_queries.0")
        )

    def test_loop_message_queries(self):
        q = self.ckpt.src("model.llm.middle_cycle_cross_pass_queries")
        kv = self.ckpt.src("model.llm.middle_cycle_cross_pass_kv_queries")
        for i in range(12):
            got = self.got[f"layers.{6 + i}.loop.msg_query"]
            np.testing.assert_array_equal(
                got, np.stack([q[2 * i], kv[2 * i], kv[2 * i + 1], q[2 * i + 1]])
            )
        self.assertNotIn("layers.5.loop.msg_query", self.got)
        self.assertNotIn("layers.18.loop.msg_query", self.got)

    def test_outer_scales(self):
        for layer in (0, 19):
            for w in ("w13", "w2"):
                amax = self.ckpt.src(f"model.llm.layers.{layer}.mlp.experts.{w}_weight_amax")
                got = self.got[f"layers.{layer}.experts.{w}_outer"]
                self.assertEqual(got.dtype, np.float32)
                np.testing.assert_array_equal(got, amax / np.float32(2688.0))
        self.assertNotIn("layers.20.experts.w13_outer", self.got)

    def test_reads_back_with_safetensors(self):
        try:
            from safetensors import safe_open
        except ImportError:
            self.skipTest("safetensors is not installed")
        # the library validates the header and the byte ranges on open; bfloat16
        # needs ml_dtypes in numpy, so read back only float32 tensors
        with safe_open(str(self.out / "layer-05.safetensors"), "np") as f:
            self.assertEqual(set(f.keys()), {n for n in self.got if n.startswith("layers.5.")})
            for name in ("layers.5.experts.w13_outer", "layers.5.attn_query"):
                np.testing.assert_array_equal(f.get_tensor(name), self.got[name])


class InputFormTest(unittest.TestCase):
    """Other forms of the same checkpoint convert to the same snapshot."""

    def _convert(self, **kw) -> dict[str, np.ndarray]:
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            ckpt = Checkpoint(root, **kw)
            prep.convert(ckpt.dir, root / "out")
            got = {}
            for path in (root / "out").glob("*.safetensors"):
                got.update(read_safetensors(path)[0])
            return got

    def test_sharded_and_alternative_shapes(self):
        base = self._convert()
        sharded = self._convert(sharded=True)
        self.assertEqual(set(base), set(sharded))
        for name in base:
            np.testing.assert_array_equal(base[name], sharded[name], err_msg=name)
        arrays = synthetic(np.random.default_rng(7), small_config())
        for name in (
            "model.llm.layers.3.attn_sconv.weight",
            "model.llm.layers.3.attn.k_sconv.weight",
        ):
            dtype, a = arrays[name]
            arrays[name] = (dtype, a[:, 0, :].copy())
        for name in ("model.llm.attn_res.mlp_queries.3", "model.llm.attn_res.output_query"):
            dtype, a = arrays[name]
            arrays[name] = (dtype, a.reshape(1, -1).copy())
        alt = self._convert(arrays=arrays)
        for name in base:
            np.testing.assert_array_equal(base[name], alt[name], err_msg=name)


class RefusalTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.arrays = synthetic(np.random.default_rng(3), small_config())

    def tearDown(self):
        self.tmp.cleanup()

    def _refuses(self, message: str, arrays=None, doc=None):
        ckpt = Checkpoint(self.root, arrays=arrays if arrays is not None else self.arrays, doc=doc)
        out = self.root / "out"
        with self.assertRaisesRegex(prep.ConvertError, message):
            prep.convert(ckpt.dir, out)
        self.assertFalse(out.exists() and any(out.iterdir()), "wrote output before refusing")

    def _set(self, name: str, fn):
        dtype, a = self.arrays[name]
        a = a.copy()
        fn(a)
        self.arrays[name] = (dtype, a)

    def test_missing_tensor(self):
        del self.arrays["model.llm.layers.3.mlp_norm.weight"]
        self._refuses("does not match the plan")

    def test_wrong_dtype(self):
        self.arrays["model.llm.layers.3.mlp.gate.bias"] = ("BF16", np.zeros(4, dtype=np.uint16))
        self._refuses("dtype BF16, expected F32")

    def test_nvfp4_nan_scale(self):
        self._set(
            "model.llm.layers.2.mlp.experts.w2_weight_scale",
            lambda a: a.__setitem__((3, 0, 0), 0x7F),
        )
        self._refuses("expert 3: NVFP4 block scales")

    def test_nvfp4_negative_scale(self):
        self._set(
            "model.llm.layers.2.mlp.experts.w2_weight_scale",
            lambda a: a.__setitem__((1, 5, 1), 0x80 | 0x30),
        )
        self._refuses("expert 1: NVFP4 block scales")

    def test_zero_denominator(self):
        self._set(
            "model.llm.layers.4.mlp.experts.w13_weight_outer_scale_denominator",
            lambda a: a.__setitem__(0, 0),
        )
        self._refuses("denominator")

    def test_negative_amax(self):
        self._set("model.llm.layers.4.mlp.experts.w13_weight_amax", lambda a: a.__setitem__(2, -1))
        self._refuses("_amax")

    def test_mxfp8_nan_weight(self):
        self._set(
            "model.llm.layers.22.mlp.experts.w13_weight", lambda a: a.__setitem__((2, 0, 7), 0xFF)
        )
        self._refuses("expert 2: E4M3FN NaN")

    def test_mxfp8_nan_scale(self):
        self._set(
            "model.llm.layers.22.mlp.experts.w2_weight_scale",
            lambda a: a.__setitem__((0, 1, 0), 255),
        )
        self._refuses("UE8M0 byte 255")

    def test_mxfp8_square_block_scale(self):
        # what [32, 32] blocks would store: one scale per 32 rows too
        dtype, a = self.arrays["model.llm.layers.22.mlp.experts.w2_weight_scale"]
        self.arrays["model.llm.layers.22.mlp.experts.w2_weight_scale"] = (dtype, a[:, :2, :].copy())
        self._refuses("w2_weight_scale: shape")

    def test_unsupported_config(self):
        doc = small_config()
        doc["text_config"]["n_shared_experts"] = 1
        self._refuses("n_shared_experts", doc=doc)

    def test_output_not_empty(self):
        ckpt = Checkpoint(self.root, arrays=self.arrays)
        out = self.root / "out"
        out.mkdir()
        (out / "keep.txt").write_text("x")
        with self.assertRaisesRegex(prep.ConvertError, "not empty"):
            prep.convert(ckpt.dir, out)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["keep.txt"])

    def test_plan_mode_writes_nothing(self):
        ckpt = Checkpoint(self.root, arrays=self.arrays)
        out = self.root / "out"
        self.assertEqual(quiet(prep.main, ["--input", str(ckpt.dir), "--plan"]), 0)
        self.assertFalse(out.exists())
        del self.arrays["model.llm.norm.weight"]
        broken = self.root / "broken"
        broken.mkdir()
        bad = Checkpoint(broken, arrays=self.arrays)
        self.assertEqual(quiet(prep.main, ["--input", str(bad.dir), "--plan"]), 1)


if __name__ == "__main__":
    unittest.main()
