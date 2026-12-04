#!/usr/bin/env python3
"""Convert a local Inkling 2 Mini checkpoint into the snapshot emone's kernels read.

    tools/prepare_inkling2.py --input DIR --plan           # check, write nothing
    tools/prepare_inkling2.py --input DIR --output DIR     # convert

`--input` is a directory already holding the checkpoint (`config.json`,
`hf_quant_config.json`, `model.safetensors` or a sharded index, and the
tokenizer files). This script reads it and fetches nothing: downloading the
model is an operator's job (AGENTS.md).

What it does, in order, refusing at the first problem:

1. Builds the tensor plan (`benchmark/inkling2_tensors.py`) from the two
   configs and holds every safetensors header to it: names, dtypes, shapes,
   and the packed experts' companions. Nothing is written if any differ.
2. Checks the packed experts' bytes, also before writing anything: NVFP4 block scales finite and
   nonnegative, the per-expert `amax / outer_scale_denominator` finite; MXFP8
   weights not NaN and UE8M0 scales not 255. The stored MXFP8 block is (1, 32)
   whatever `hf_quant_config.json` says (it says [32, 32]); step 1 checks the
   scale shape, which is what decides it.
3. Writes `globals.safetensors` and one `layer-NN.safetensors` per layer under
   emone's names, with llama.cpp's converter's transforms (see `TRANSFORMS`).
   Every transform is a relayout: no value is rounded or rescaled except the
   NVFP4 outer scale, which is `amax / denominator` in float32 as llama.cpp
   computes it. Floating-point tensors keep their dtype (bfloat16 or float32);
   experts keep their bytes, gate and up rows still interleaved in `w13`.
4. Writes `inkling2.json`: the format, the source files' sizes and header
   hashes, each output file's size and sha256, and every output tensor with its file, dtype, shape, source names
   and transform. Copies the config and tokenizer files beside it.

Each file is written under a `.partial` name and renamed when complete. The
output directory must not exist or must be empty, and the free space is
checked against the total before anything is written.

The vision tower and the MTP head are left out, as llama.cpp leaves them out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - environment, not logic
    sys.exit(f"missing dependency: {exc}\n  {sys.executable} -m pip install numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
from inkling2_model import Config  # noqa: E402
import inkling2_tensors as plan_mod  # noqa: E402

FORMAT = "inkling2-snapshot"
VERSION = 1
ALIGN = 64

# numpy views of each safetensors dtype; bfloat16 and FP8 are moved as raw bits
NUMPY = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "F8_E4M3": np.uint8}
ITEMSIZE = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}

SIDECARS = (
    "config.json",
    "hf_quant_config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "tiktoken.model",
)

# checkpoint suffix under model.llm.layers.{i}. -> emone name under layers.{i}.
LAYER_NAMES = {
    "attn.wq_du.weight": "attn.wq",
    "attn.wk_dv.weight": "attn.wk",
    "attn.wv_dv.weight": "attn.wv",
    "attn.wo_ud.weight": "attn.wo",
    "attn.gate_attn.weight": "attn.gate",
    "attn.wr_du.weight": "attn.wr",
    "attn.attn_sink_proj.weight": "attn.sink",
    "attn.q_l2_clip.scale": "attn.q_clip_scale",
    "attn.rel_l2_clip.scale": "attn.rel_clip_scale",
    "attn.rel_logits_proj.proj": "attn.rel_table",
    "attn.k_sconv.weight": "attn.k_conv",
    "attn.v_sconv.weight": "attn.v_conv",
    "attn.k_sconv.static_w": "attn.k_conv",
    "attn.v_sconv.static_w": "attn.v_conv",
    "attn.k_sconv.weight_proj": "attn.k_conv_proj",
    "attn.v_sconv.weight_proj": "attn.v_conv_proj",
    "attn_sconv.weight": "attn_post_conv",
    "mlp_sconv.weight": "ffn_post_conv",
    "attn_norm.weight": "attn_norm",
    "q_input_norm.weight": "q_norm",
    "k_input_norm.weight": "k_norm",
    "v_input_norm.weight": "v_norm",
    "mlp_norm.weight": "ffn_norm",
    "mlp.gate.weight": "router",
    "mlp.gate.bias": "router_bias",
    "mlp.experts.w13_weight": "experts.w13",
    "mlp.experts.w2_weight": "experts.w2",
}
for _c in ("attn", "k", "v", "mlp"):
    for _w in ("down", "gain", "forget"):
        LAYER_NAMES[f"controllers.{_c}.{_w}_weight"] = f"loop.{_c}.{_w}"

TRANSFORMS = {
    "copy": "bytes as stored",
    "reshape": "same bytes, the canonical shape",
    "squeeze": "[C, 1, K] to [C, K]",
    "flip_t": "[K, C] taps flipped and transposed to [C, K], tap 0 the oldest",
    "transpose": "[d_rel, extent] to [extent, d_rel], a row per distance",
    "regroup": "rows [q[2i], kv[2i], kv[2i+1], q[2i+1]] for core layer start + i",
    "outer": "amax[e] / denominator in float32",
}


class ConvertError(Exception):
    pass


@dataclass(frozen=True)
class Source:
    """One tensor in a safetensors file: where its bytes are."""

    path: Path
    dtype: str
    shape: tuple[int, ...]
    begin: int  # absolute file offset

    def array(self) -> np.ndarray:
        count = int(np.prod(self.shape)) if self.shape else 1
        return np.memmap(
            self.path, dtype=NUMPY[self.dtype], mode="r", offset=self.begin, shape=(count,)
        ).reshape(self.shape)


@dataclass
class Output:
    name: str
    dtype: str
    shape: tuple[int, ...]
    sources: list[str]
    transform: str
    make: object  # () -> np.ndarray, called once when the file is written

    @property
    def nbytes(self) -> int:
        return (
            int(np.prod(self.shape)) * ITEMSIZE[self.dtype] if self.shape else ITEMSIZE[self.dtype]
        )


# --------------------------------------------------------------------------- reading


def read_header(path: Path) -> tuple[dict, int, bytes]:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ConvertError(f"{path}: too short for a safetensors file")
        (size,) = struct.unpack("<Q", raw)
        if size > 100 << 20:
            raise ConvertError(f"{path}: header of {size} bytes is not plausible")
        blob = f.read(size)
    try:
        header = json.loads(blob)
    except json.JSONDecodeError as exc:
        raise ConvertError(f"{path}: header is not JSON: {exc}") from exc
    return header, 8 + size, blob


def model_files(src: Path) -> list[Path]:
    index = src / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        names = sorted({f for n, f in weight_map.items() if n.startswith("model.llm.")})
        return [src / n for n in names]
    single = src / "model.safetensors"
    if not single.exists():
        raise ConvertError(f"{src}: no model.safetensors or model.safetensors.index.json")
    return [single]


def read_sources(files: list[Path]) -> tuple[dict[str, Source], list[dict]]:
    sources: dict[str, Source] = {}
    described = []
    for path in files:
        header, data_start, blob = read_header(path)
        header.pop("__metadata__", None)
        file_size = path.stat().st_size
        for name, info in header.items():
            begin, end = info["data_offsets"]
            dtype, shape = info["dtype"], tuple(info["shape"])
            if dtype not in ITEMSIZE:
                if name.startswith("model.llm."):
                    raise ConvertError(f"{name}: dtype {dtype} is not one this converter moves")
                continue
            want = (int(np.prod(shape)) if shape else 1) * ITEMSIZE[dtype]
            if end - begin != want or data_start + end > file_size:
                raise ConvertError(
                    f"{name}: byte range {begin}..{end} does not fit {dtype} {shape} in {path.name}"
                )
            if name in sources:
                raise ConvertError(f"{name} is in two files")
            sources[name] = Source(path, dtype, shape, data_start + begin)
        described.append(
            {
                "file": path.name,
                "bytes": file_size,
                "header_sha256": hashlib.sha256(blob).hexdigest(),
            }
        )
    return sources, described


# --------------------------------------------------------------------------- expert checks


def _check_nvfp4(name: str, scale: np.ndarray, amax: np.ndarray, denom: np.ndarray) -> np.ndarray:
    for e in range(scale.shape[0]):
        s = np.asarray(scale[e])
        if np.any(s & 0x80) or np.any(s == 0x7F):
            raise ConvertError(
                f"{name}_scale expert {e}: NVFP4 block scales must be finite and nonnegative"
            )
    a = np.asarray(amax, dtype=np.float32)
    d = np.asarray(denom, dtype=np.float32).reshape(())
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ConvertError(f"{name}_amax: expected finite nonnegative values")
    if not np.isfinite(d) or d <= 0:
        raise ConvertError(f"{name}_outer_scale_denominator: expected a finite positive value")
    with np.errstate(over="ignore"):
        outer = a / d
    if not np.all(np.isfinite(outer)):
        raise ConvertError(f"{name}: non-finite outer scale")
    return outer.astype(np.float32)


def _check_mxfp8(name: str, weight: np.ndarray, scale: np.ndarray) -> None:
    for e in range(weight.shape[0]):
        if np.any(np.asarray(scale[e]) == 255):
            raise ConvertError(f"{name}_scale expert {e}: UE8M0 byte 255 is NaN")
        w = np.asarray(weight[e]) & 0x7F
        if np.any(w == 0x7F):
            raise ConvertError(f"{name} expert {e}: E4M3FN NaN")


# --------------------------------------------------------------------------- the conversion plan


def _layer_name(t: plan_mod.Tensor) -> str:
    prefix = f"model.llm.layers.{t.layer}."
    if t.name.startswith(prefix):
        return f"layers.{t.layer}." + LAYER_NAMES[t.name[len(prefix) :]]
    if ".attn_res.attn_queries." in t.name:
        return f"layers.{t.layer}.attn_query"
    if ".attn_res.mlp_queries." in t.name:
        return f"layers.{t.layer}.ffn_query"
    raise ConvertError(f"{t.name}: no emone name")


GLOBAL_NAMES = {
    "model.llm.embed.weight": "embed",
    "model.llm.embed_norm.weight": "embed_norm",
    "model.llm.norm.weight": "norm",
    "model.llm.unembed.weight": "unembed",
    "model.llm.attn_res.output_query": "output_query",
}


def outputs(
    c: Config, tensors: list[plan_mod.Tensor], src: dict[str, Source], outer: dict[str, np.ndarray]
) -> dict[str, list[Output]]:
    """Every output tensor, grouped by file ("globals" or "layer-NN")."""
    files: dict[str, list[Output]] = {"globals": []}
    files.update({f"layer-{i:02d}": [] for i in range(c.layers)})
    cross = {}
    for t in tensors:
        s = src[t.name]
        if t.name in GLOBAL_NAMES:
            name, group = GLOBAL_NAMES[t.name], "globals"
        elif t.name.startswith("model.llm.middle_cycle_cross_pass_"):
            cross["kv" if "_kv_" in t.name else "q"] = (t, s)
            continue
        else:
            name, group = _layer_name(t), f"layer-{t.layer:02d}"
        files[group] += _outputs_for(c, t, s, name, src, outer)
    if set(cross) != {"q", "kv"}:
        raise ConvertError("the loop's cross-pass queries are missing")
    (tq, q), (tkv, kv) = cross["q"], cross["kv"]
    for i in range(c.core):
        layer = c.loop_start + i

        def stack(i=i):
            a, b = q.array(), kv.array()
            return np.stack([a[2 * i], b[2 * i], b[2 * i + 1], a[2 * i + 1]])

        files[f"layer-{layer:02d}"].append(
            Output(
                f"layers.{layer}.loop.msg_query",
                q.dtype,
                (4, c.hidden),
                [tq.name, tkv.name],
                "regroup",
                stack,
            )
        )
    return files


def _canonical(c: Config, name: str, t: plan_mod.Tensor) -> tuple[tuple[int, ...], str]:
    """The emone shape of a floating-point tensor and the transform that gets it there."""
    if name.endswith((".k_conv", ".v_conv")) and t.transform.startswith("flip"):
        return (t.shape[1], t.shape[0]), "flip_t"
    if name.endswith(("_conv", "_post_conv")):
        return (t.shape[0], c.conv_kernel), "squeeze"
    if name.endswith(".rel_table"):
        return (t.shape[1], t.shape[0]), "transpose"
    if name.endswith(("q_clip_scale", "rel_clip_scale", "attn_query")):
        return t.shape, "reshape"
    if name.endswith(("ffn_query",)) or name == "output_query":
        return (c.hidden,), "reshape"
    return t.shape, "copy"


def check_experts(tensors: list[plan_mod.Tensor], src: dict[str, Source]) -> dict[str, np.ndarray]:
    """Checks every packed expert's bytes; returns each NVFP4 tensor's outer scales."""
    outer = {}
    for t in tensors:
        if t.stored == "nvfp4":
            outer[t.name] = _check_nvfp4(
                t.name,
                src[t.name + "_scale"].array(),
                src[t.name + "_amax"].array(),
                src[t.name + "_outer_scale_denominator"].array(),
            )
        elif t.stored == "mxfp8":
            _check_mxfp8(t.name, src[t.name].array(), src[t.name + "_scale"].array())
    return outer


def _outputs_for(
    c: Config,
    t: plan_mod.Tensor,
    s: Source,
    name: str,
    src: dict[str, Source],
    outer: dict[str, np.ndarray],
) -> list[Output]:
    if t.stored in ("nvfp4", "mxfp8"):
        scale = src[t.name + "_scale"]
        outs = [
            Output(name, s.dtype, s.shape, [t.name], "copy", s.array),
            Output(
                name + "_scale", scale.dtype, scale.shape, [t.name + "_scale"], "copy", scale.array
            ),
        ]
        if t.stored == "nvfp4":
            values = outer[t.name]
            outs.append(
                Output(
                    name + "_outer",
                    "F32",
                    (s.shape[0],),
                    [t.name + "_amax", t.name + "_outer_scale_denominator"],
                    "outer",
                    lambda: values,
                )
            )
        return outs
    shape, how = _canonical(c, name, t)

    def make() -> np.ndarray:
        a = s.array()
        if how == "flip_t":
            return np.ascontiguousarray(a[::-1].T)
        if how == "transpose":
            return np.ascontiguousarray(a.T)
        return a.reshape(shape)

    return [Output(name, s.dtype, shape, [t.name], how, make)]


# --------------------------------------------------------------------------- writing


def _header_bytes(outs: list[Output]) -> tuple[bytes, list[int]]:
    header, offsets, at = {"__metadata__": {"format": FORMAT}}, [], 0
    for o in outs:
        header[o.name] = {
            "dtype": o.dtype,
            "shape": list(o.shape),
            "data_offsets": [at, at + o.nbytes],
        }
        offsets.append(at)
        at += o.nbytes
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-(8 + len(blob)) % ALIGN)  # the data starts 64-aligned
    return blob, offsets


def write_file(path: Path, outs: list[Output]) -> dict:
    """Writes one file; returns its size and the sha256 of its bytes."""
    blob, _ = _header_bytes(outs)
    partial = path.with_name(path.name + ".partial")
    digest, size = hashlib.sha256(), 0

    def put(chunk: bytes) -> None:
        nonlocal size
        f.write(chunk)
        digest.update(chunk)
        size += len(chunk)

    with open(partial, "wb") as f:
        put(struct.pack("<Q", len(blob)))
        put(blob)
        for o in outs:
            a = np.ascontiguousarray(o.make())
            if a.dtype != NUMPY[o.dtype] or a.shape != o.shape:
                raise ConvertError(
                    f"{o.name}: made {a.dtype} {a.shape}, planned {o.dtype} {o.shape}"
                )
            flat = a.reshape(-1)
            step = max(1, (64 << 20) // a.itemsize)
            for start in range(0, flat.size, step):
                put(flat[start : start + step].tobytes())
    os.replace(partial, path)
    return {"size": size, "sha256": digest.hexdigest()}


def file_size(outs: list[Output]) -> int:
    blob, _ = _header_bytes(outs)
    return 8 + len(blob) + sum(o.nbytes for o in outs)


# --------------------------------------------------------------------------- driver


def prepare(src: Path) -> tuple[Config, dict[str, list[Output]], list[dict]]:
    """Reads and checks everything; writes nothing."""
    for need in ("config.json", "hf_quant_config.json"):
        if not (src / need).exists():
            raise ConvertError(f"{src}: no {need}")
    try:
        c = Config.load(src / "config.json")
        quant = json.loads((src / "hf_quant_config.json").read_text())
        tensors = plan_mod.plan(c, quant)
    except (ValueError, KeyError) as exc:
        raise ConvertError(f"{src}: {exc!r}") from exc
    sources, described = read_sources(model_files(src))
    header = {n: {"dtype": s.dtype, "shape": list(s.shape)} for n, s in sources.items()}
    problems = plan_mod.check(tensors, header)
    if problems:
        shown = "\n  ".join(problems[:20])
        raise ConvertError(
            f"the checkpoint does not match the plan ({len(problems)} differences):\n  {shown}"
        )
    outer = check_experts(tensors, sources)
    return c, outputs(c, tensors, sources, outer), described


def convert(src: Path, out: Path) -> dict:
    c, files, described = prepare(src)
    if out.exists() and any(out.iterdir()):
        raise ConvertError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    total = sum(file_size(o) for o in files.values())
    free = shutil.disk_usage(out).free
    if free < total + (256 << 20):
        raise ConvertError(
            f"{out}: {free / 1e9:.1f} GB free, the snapshot needs {total / 1e9:.1f} GB"
        )
    manifest = {
        "format": FORMAT,
        "version": VERSION,
        "sources": described,
        "files": {},
        "tensors": {},
    }
    for group, outs in files.items():
        manifest["files"][f"{group}.safetensors"] = write_file(out / f"{group}.safetensors", outs)
        for o in outs:
            manifest["tensors"][o.name] = {
                "file": f"{group}.safetensors",
                "dtype": o.dtype,
                "shape": list(o.shape),
                "sources": o.sources,
                "transform": TRANSFORMS[o.transform],
            }
    for name in SIDECARS:
        if (src / name).exists():
            shutil.copyfile(src / name, out / name)
    (out / "inkling2.json.partial").write_text(json.dumps(manifest, indent=1) + "\n")
    os.replace(out / "inkling2.json.partial", out / "inkling2.json")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", type=Path, required=True, help="directory holding the checkpoint")
    ap.add_argument("--output", type=Path, help="directory to write the snapshot to (new or empty)")
    ap.add_argument(
        "--plan", action="store_true", help="check the checkpoint and print sizes; write nothing"
    )
    args = ap.parse_args(argv)
    try:
        if args.plan or args.output is None:
            c, files, _ = prepare(args.input)
            total = sum(file_size(o) for o in files.values())
            count = sum(len(o) for o in files.values())
            print(
                f"checkpoint matches the plan: {count} output tensors in {len(files)} files, "
                f"{total / 1e9:.2f} GB"
            )
            return 0
        manifest = convert(args.input, args.output)
        print(f"wrote {len(manifest['tensors'])} tensors to {args.output}")
        return 0
    except ConvertError as exc:
        print(f"prepare_inkling2: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
