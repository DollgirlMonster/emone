#!/usr/bin/env python3
"""A numpy forward pass of Inkling 2 Mini over the snapshot `tools/prepare_inkling2.py`
writes: decode, one token at a time, with every cache slot's KV and conv state.

    python3 benchmark/inkling2_forward.py --snapshot DIR --tokens 791,6037,328 --generate 8
    python3 benchmark/inkling2_forward.py --snapshot DIR --prompt "The capital of France is"

It is the reference the Swift forward is held to, and, run on the real
snapshot, a check of this repository's reading of the architecture against
llama.cpp's: give both the same token ids and compare the greedy tokens and the
top logits. `--prompt` needs the `tokenizers` package and the snapshot's
`tokenizer.json`; without them, pass ids with `--tokens` (llama.cpp's
`llama-tokenize --ids` prints them). No BOS is added, as llama.cpp adds none.

Nothing here is new arithmetic. The order of the layer visits is
`inkling2_model.schedule`, executed as written (each visit reads the states the
schedule names), and each operation is the tested reference in
`inkling2_layer_ref` (depth mix, short conv, clips, attention, the loop
controller) or `inkling2_ref` (dequantization, routing, `situ`). What this file
adds is the wiring inside one layer visit, transcribed from llama.cpp's
`build_layer`, `build_inputs` and `build_output` (`src/models/inkling2.cpp`,
master on 2026-12-04):

1. The attention inputs: layer 0 takes the stream as is; every other layer
   depth-mixes the blocks and the stream with its query (one on a local layer,
   three on a global one, for Q, K and V). On a looped pass each input then
   takes its message through the loop controller (`attn` for Q, `k`, `v`).
2. RMS norm: `attn_norm` on a local layer (once, or on each of the three
   inputs when they differ), `q_norm`, `k_norm`, `v_norm` on a global one.
3. Q, K, V and R projections. K and V go through their short conv (with the
   input-dependent taps on a global layer) and the conv state; Q and R are
   clipped with their scales, K without one, V RMS-normalized per head with
   no weight; Q and R times `tau` on a global layer.
4. Attention with the relative bias and the per-head sink logit
   (`sink @ q_input`), then the sigmoid gate, the output projection and the
   attention post conv.
5. At a block start the visit's input joins the blocks and the stream restarts
   from the attention output; otherwise the output is added to the input.
6. The FFN input: a depth mix with the FFN query, the `mlp` loop controller on
   a looped pass, `ffn_norm`, the routed MoE, the FFN post conv, and the
   residual add.

The output: a depth mix with `output_query`, `norm`, the unembedding, the
final softcap, and the padded vocabulary dropped.

Big matrix-vector products run in float32 (the bfloat16 weights widened once
and cached); the small operations run in the references' float64. An expert is
dequantized when first chosen and kept in a bounded cache.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

import inkling2_layer_ref as lr
import inkling2_ref as ref
from inkling2_model import Config, schedule

FORMAT = "inkling2-snapshot"
RAW = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "F8_E4M3": np.uint8}


class SnapshotError(Exception):
    pass


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


class Snapshot:
    """The tensors of a converted snapshot, read from the files on disk."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        try:
            self.manifest = json.loads((self.root / "inkling2.json").read_text())
        except FileNotFoundError as exc:
            raise SnapshotError(f"{self.root}: no inkling2.json") from exc
        if self.manifest.get("format") != FORMAT or self.manifest.get("version") != 1:
            raise SnapshotError(f"{self.root}: not an {FORMAT} v1")
        self.config = Config.load(self.root / "config.json")
        self.where: dict[str, tuple[Path, str, tuple[int, ...], int]] = {}
        for file in sorted({t["file"] for t in self.manifest["tensors"].values()}):
            path = self.root / file
            with open(path, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            for name, h in header.items():
                begin, end = h["data_offsets"]
                shape = tuple(h["shape"])
                count = int(np.prod(shape)) if shape else 1
                if end - begin != count * np.dtype(RAW[h["dtype"]]).itemsize:
                    raise SnapshotError(
                        f"{file}: {name} has {end - begin} bytes for {h['dtype']} {shape}"
                    )
                self.where[name] = (path, h["dtype"], shape, 8 + n + begin)
        for name, t in self.manifest["tensors"].items():
            got = self.where.get(name)
            if got is None or got[1] != t["dtype"] or list(got[2]) != t["shape"]:
                raise SnapshotError(f"{name}: the files and inkling2.json disagree")
        self._f32: dict[str, np.ndarray] = {}

    def __contains__(self, name: str) -> bool:
        return name in self.where

    def raw(self, name: str) -> np.ndarray:
        path, dtype, shape, begin = self.where[name]
        count = int(np.prod(shape)) if shape else 1
        return np.memmap(path, dtype=RAW[dtype], mode="r", offset=begin, shape=(count,)).reshape(
            shape
        )

    def f32(self, name: str) -> np.ndarray:
        """A floating-point tensor as float32, widened once and kept."""
        if name not in self._f32:
            dtype = self.where[name][1]
            a = self.raw(name)
            if dtype == "BF16":
                a = bf16_to_f32(a)
            elif dtype != "F32":
                raise SnapshotError(f"{name} is {dtype}, not floating point")
            self._f32[name] = np.ascontiguousarray(a, dtype=np.float32)
        return self._f32[name]

    def row(self, name: str, i: int) -> np.ndarray:
        """One row of a 2-D floating-point tensor, without widening the rest."""
        a = self.raw(name)[i]
        return bf16_to_f32(a) if self.where[name][1] == "BF16" else np.asarray(a, dtype=np.float32)


class Slot:
    """One cache slot: its keys and values, and its four conv histories."""

    def __init__(self, c: Config):
        self.keys: list[np.ndarray] = []
        self.values: list[np.ndarray] = []
        k1 = c.conv_kernel - 1
        self.conv = {
            "k": np.zeros((c.kv_dim, k1)),
            "v": np.zeros((c.kv_dim, k1)),
            "attn": np.zeros((c.hidden, k1)),
            "ffn": np.zeros((c.hidden, k1)),
        }


class Model:
    def __init__(self, snapshot: Snapshot, expert_cache: int = 128):
        self.s = snapshot
        self.c = snapshot.config
        self.plan = schedule(self.c)
        self.slots = [Slot(self.c) for _ in range(self.c.slots)]
        self.pos = 0
        self._experts: OrderedDict[tuple[int, int], tuple] = OrderedDict()
        self._expert_cache = expert_cache
        self.trace: list[dict] | None = None
        self.states: dict[str, np.ndarray] = {}  # the last token's named states, for tests

    # ------------------------------------------------------------------ pieces

    def mv(self, name: str, x: np.ndarray) -> np.ndarray:
        return (self.s.f32(name) @ np.asarray(x, dtype=np.float32)).astype(np.float64)

    def vec(self, name: str) -> np.ndarray:
        return self.s.f32(name).astype(np.float64)

    def expert(self, layer: int, e: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (layer, e)
        if key in self._experts:
            self._experts.move_to_end(key)
            return self._experts[key]
        mats = []
        for w in ("w13", "w2"):
            name = f"layers.{layer}.experts.{w}"
            if f"{name}_outer" in self.s:
                m = ref.dequant_nvfp4(
                    self.s.raw(name)[e],
                    self.s.raw(f"{name}_scale")[e],
                    float(self.s.raw(f"{name}_outer")[e]),
                )
            else:
                m = ref.dequant_mxfp8(self.s.raw(name)[e], self.s.raw(f"{name}_scale")[e])
            mats.append(m.astype(np.float32))
        gate, up = ref.split_w13(mats[0])
        out = (np.ascontiguousarray(gate), np.ascontiguousarray(up), mats[1])
        self._experts[key] = out
        if len(self._experts) > self._expert_cache:
            self._experts.popitem(last=False)
        return out

    def moe(self, layer: int, x: np.ndarray) -> np.ndarray:
        c, L = self.c, f"layers.{layer}."
        ids, weights = ref.route(
            self.mv(L + "router", x), self.vec(L + "router_bias"), c.top_k, c.route_scale
        )
        y = np.zeros(c.hidden)
        x32 = x.astype(np.float32)
        for e, w in zip(ids, weights, strict=True):
            gate, up, down = self.expert(layer, int(e))
            h = ref.situ(gate @ x32, up @ x32, c.situ_beta, c.situ_linear_beta)
            y += w * (down @ h.astype(np.float32)).astype(np.float64)
        if self.trace is not None:
            self.trace[-1]["experts"] = [int(e) for e in ids]
        return y

    def control(self, layer: int, which: str, cur: np.ndarray, message: np.ndarray) -> np.ndarray:
        L = f"layers.{layer}.loop.{which}."
        return lr.loop_control(
            cur, message, self.vec(L + "down"), self.vec(L + "gain"), self.vec(L + "forget")
        )

    def norm(self, name: str, x: np.ndarray) -> np.ndarray:
        return lr.rms_norm(x, self.c.rms_eps, self.vec(name))

    # ------------------------------------------------------------------ a visit

    def attention_inputs(self, v: dict, named: dict, layer: int, local: bool, messages):
        L = f"layers.{layer}."
        cur = named[v["input"]]
        inputs = [cur, cur, cur]
        if v["attn_mix"] is not None:
            states = np.stack([named[n] for n in v["attn_mix"]["states"]])
            queries = self.vec(L + "attn_query").reshape(-1, self.c.hidden)
            mixed = lr.depth_mix(states, queries)
            inputs = [mixed[0]] * 3 if local else [mixed[0], mixed[1], mixed[2]]
        if messages is not None:
            inputs = [
                self.control(layer, w, inputs[j], messages[j])
                for j, w in enumerate(("attn", "k", "v"))
            ]
        if local and messages is not None:
            return [self.norm(L + "attn_norm", x) for x in inputs]
        if local:
            x = self.norm(L + "attn_norm", inputs[0])
            return [x, x, x]
        return [
            self.norm(L + n, x) for n, x in zip(("q_norm", "k_norm", "v_norm"), inputs, strict=True)
        ]

    def attention(
        self, layer: int, local: bool, slot: Slot, inputs: list[np.ndarray]
    ) -> np.ndarray:
        c, L = self.c, f"layers.{layer}.attn."
        h, kv, d = c.heads, c.kv_heads, c.head_dim
        k_taps = None if local else self.mv(L + "k_conv_proj", inputs[1]).reshape(kv, c.conv_kernel)
        v_taps = None if local else self.mv(L + "v_conv_proj", inputs[2]).reshape(kv, c.conv_kernel)
        k, slot.conv["k"] = lr.short_conv_step(
            self.mv(L + "wk", inputs[1]), slot.conv["k"], self.vec(L + "k_conv"), k_taps
        )
        v, slot.conv["v"] = lr.short_conv_step(
            self.mv(L + "wv", inputs[2]), slot.conv["v"], self.vec(L + "v_conv"), v_taps
        )
        q = lr.l2_clip(
            self.mv(L + "wq", inputs[0]).reshape(h, d),
            self.vec(L + "q_clip_scale").reshape(h, d),
            c.qk_clip,
        )
        k = lr.l2_clip(k.reshape(kv, d), None, c.qk_clip)
        v = lr.rms_norm(v.reshape(kv, d), c.rms_eps)
        r = lr.l2_clip(
            self.mv(L + "wr", inputs[0]).reshape(h, c.d_rel),
            self.vec(L + "rel_clip_scale").reshape(h, c.d_rel),
            c.rel_clip,
        )
        if not local:
            tau = lr.log_scale(self.pos, c.log_scale_floor, c.log_scale_alpha)
            q, r = q * tau, r * tau
        slot.keys.append(k)
        slot.values.append(v)
        extent = c.window if local else c.rel_extent
        out = lr.attention_step(
            q,
            np.stack(slot.keys),
            np.stack(slot.values),
            0,
            self.pos,
            r,
            self.vec(L + "rel_table"),
            self.mv(L + "sink", inputs[0]),
            c.window if local else None,
            extent,
        )
        out = lr.gate(out.reshape(-1), self.mv(L + "gate", inputs[0]))
        out, slot.conv["attn"] = lr.short_conv_step(
            self.mv(L + "wo", out), slot.conv["attn"], self.vec(f"layers.{layer}.attn_post_conv")
        )
        return out

    def visit(self, v: dict, named: dict) -> None:
        layer, local = v["layer"], v["local"]
        L = f"layers.{layer}."
        slot = self.slots[v["slot"]]
        messages = None
        if v["messages"] is not None:
            bank = np.stack([named[n] for n in v["messages"]["states"]])
            messages = lr.depth_mix(bank, self.vec(L + "loop.msg_query"))
        if self.trace is not None:
            self.trace.append({"visit": v["visit"], "layer": layer, "slot": v["slot"]})
        inputs = self.attention_inputs(v, named, layer, local, messages)
        attn = self.attention(layer, local, slot, inputs)
        mid = attn if v["block_start"] else named[v["input"]] + attn
        named[v["mid"]] = mid
        x = lr.depth_mix(
            np.stack([named[n] for n in v["ffn_mix"]]), self.vec(L + "ffn_query").reshape(1, -1)
        )[0]
        if messages is not None:
            x = self.control(layer, "mlp", x, messages[3])
        y, slot.conv["ffn"] = lr.short_conv_step(
            self.moe(layer, self.norm(L + "ffn_norm", x)),
            slot.conv["ffn"],
            self.vec(L + "ffn_post_conv"),
        )
        named[v["output"]] = mid + y

    # ------------------------------------------------------------------ a token

    def step(self, token: int) -> np.ndarray:
        """Feeds one token at the next position; returns the logits for the next one."""
        c = self.c
        if not 0 <= token < c.vocab_unpadded:
            raise ValueError(f"token {token} is outside the vocabulary of {c.vocab_unpadded}")
        named = {"embed": self.norm("embed_norm", self.s.row("embed", token).astype(np.float64))}
        for v in self.plan["visits"]:
            self.visit(v, named)
        x = lr.depth_mix(
            np.stack([named[n] for n in self.plan["output_mix"]]),
            self.vec("output_query").reshape(1, -1),
        )[0]
        self.states = named
        logits = self.mv("unembed", self.norm("norm", x))
        logits = c.final_softcap * np.tanh(logits / c.final_softcap)
        self.pos += 1
        return logits[: c.vocab_unpadded]


def _tokenizer(root: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    path = root / "tokenizer.json"
    return Tokenizer.from_file(str(path)) if path.exists() else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--snapshot", type=Path, required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--tokens", help="comma-separated token ids")
    group.add_argument("--prompt", help="text, tokenized with the snapshot's tokenizer.json")
    ap.add_argument("--generate", type=int, default=1, help="greedy tokens to generate (default 1)")
    ap.add_argument("--top", type=int, default=5, help="logits to print for each generated token")
    ap.add_argument(
        "--expert-cache",
        type=int,
        default=128,
        help="dequantized experts kept, about 32 MB each at full size (default 128)",
    )
    args = ap.parse_args(argv)
    try:
        model = Model(Snapshot(args.snapshot), expert_cache=args.expert_cache)
    except (SnapshotError, ValueError, KeyError) as exc:
        print(f"inkling2_forward: {exc}", file=sys.stderr)
        return 1
    tok = _tokenizer(args.snapshot)
    if args.prompt is not None:
        if tok is None:
            print(
                "inkling2_forward: --prompt needs the tokenizers package and tokenizer.json; use --tokens",
                file=sys.stderr,
            )
            return 1
        ids = tok.encode(args.prompt, add_special_tokens=False).ids
    else:
        ids = [int(t) for t in args.tokens.split(",") if t.strip()]
    if not ids:
        print("inkling2_forward: no tokens", file=sys.stderr)
        return 1
    print(f"prompt ids: {','.join(map(str, ids))}")
    for t in ids[:-1]:
        model.step(t)
    nxt = ids[-1]
    generated = []
    for _ in range(args.generate):
        logits = model.step(nxt)
        top = np.argsort(-logits, kind="stable")[: args.top]
        nxt = int(top[0])
        generated.append(nxt)
        shown = ", ".join(f"{int(i)}:{logits[i]:.4f}" for i in top)
        print(f"pos {model.pos - 1}: next {nxt}  top [{shown}]")
        if nxt == model.c.eos:
            break
    print(f"generated ids: {','.join(map(str, generated))}")
    if tok is not None:
        print(f"generated text: {tok.decode(generated)!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
