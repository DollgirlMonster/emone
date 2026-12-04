#!/usr/bin/env python3
"""Every text-model tensor of Inkling 2 Mini, what emone does with it, and the
shape the checkpoint should hold it in.

    cd benchmark && python3 -m unittest test_inkling2_tensors
    python3 inkling2_tensors.py --check path/to/model.safetensors   # header only

`plan(config, quant)` reads the checkpoint's `config.json` and
`hf_quant_config.json` (copies in `tests/Emone/Kernels/Inkling2/Inkling2Fixtures`)
and returns one `Tensor` per text-model tensor, with its layer, its stored
format, the transform the converter applies, and its expected torch shape.
`hf_quant_config.json` lists every tensor by name, so the names and formats
here come from the checkpoint itself. The shapes do not: they are derived
from `config.json` and llama.cpp's loader (`src/models/inkling2.cpp`,
`inkling2-loop.cpp`, `create_tensor`) and converter (`conv_inkling2.py`),
master on 2026-12-04, because the safetensors header was not readable when
this was written. `--check` holds a local file's header to the plan, reading
only the header, so the first run against the real file settles them. Shapes
marked `alternatives` are the ones llama.cpp's converter accepts in more than
one form.

The vision tower and the MTP head are not part of the text model and are left
out, as llama.cpp's converter leaves them out.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

from inkling2_model import Config

FIXTURES = Path(__file__).resolve().parent.parent / "tests/Emone/Kernels/Inkling2/Inkling2Fixtures"


@dataclass(frozen=True)
class Tensor:
    name: str
    layer: int | None
    role: str
    # "f32", "bf16", "nvfp4" or "mxfp8": the quant group's format as stored
    stored: str
    # torch shape before any transform; for packed experts, of the weight bytes
    shape: tuple[int, ...]
    transform: str = "none"
    alternatives: tuple[tuple[int, ...], ...] = ()
    # companion tensors of a packed weight: name -> (dtype, shape)
    companions: dict[str, tuple[str, tuple[int, ...]]] = field(default_factory=dict)


# safetensors dtype names for each stored format (the weight itself)
DTYPES = {"f32": "F32", "bf16": "BF16", "nvfp4": "U8", "mxfp8": "F8_E4M3"}

_GROUP_FORMAT = {"float32": "f32", "bfloat16": "bf16", "nvfp4": "nvfp4", "mxfp8": "mxfp8"}


def formats(quant: dict) -> dict[str, str]:
    """Each text-model tensor named in `hf_quant_config.json`, to its format.
    Raises on a tensor named twice or a group format emone does not know."""
    out: dict[str, str] = {}
    for group in quant["model"]["parameter_groups"]:
        fmt = _GROUP_FORMAT.get(group["compute_dtype"])
        if fmt is None:
            raise ValueError(f"unknown quant group compute_dtype {group['compute_dtype']!r}")
        if fmt == "nvfp4" and group.get("weight_scale_format") != "amax_denominator":
            raise ValueError("NVFP4 group: expected weight_scale_format amax_denominator")
        for name in group["tensors"]:
            if not name.startswith("model.llm."):
                continue
            if name in out:
                raise ValueError(f"{name} is in two quant groups")
            out[name] = fmt
    return out


def _expected(c: Config) -> list[Tensor]:
    """What the text model should hold, with roles and shapes, before formats."""
    n, h, kv, d, k = c.hidden, c.heads, c.kv_heads, c.head_dim, c.conv_kernel
    p = "model.llm."
    out = [
        Tensor(p + "embed.weight", None, "token embedding", "", (c.vocab, n)),
        Tensor(p + "embed_norm.weight", None, "RMS norm on the embedding", "", (n,)),
        Tensor(p + "norm.weight", None, "final RMS norm", "", (n,)),
        Tensor(p + "unembed.weight", None, "output head (float32 accumulate)", "", (c.vocab, n)),
        Tensor(
            p + "attn_res.output_query",
            None,
            "depth-mix query of the output",
            "",
            (n,),
            alternatives=((1, n),),
        ),
        Tensor(
            p + "middle_cycle_cross_pass_queries",
            None,
            "loop message queries (q): core layer start+i takes rows 2i (attention), 2i+1 (FFN)",
            "",
            (2 * c.core, n),
            transform="regroup per core layer",
        ),
        Tensor(
            p + "middle_cycle_cross_pass_kv_queries",
            None,
            "loop message queries (kv): core layer start+i takes rows 2i (K), 2i+1 (V)",
            "",
            (2 * c.core, n),
            transform="regroup per core layer",
        ),
    ]
    for i in range(c.layers):
        L = f"{p}layers.{i}."
        local = c.is_local(i)
        extent = c.window if local else c.rel_extent

        def t(name: str, role: str, shape: tuple[int, ...], L=L, i=i, **kw) -> Tensor:
            return Tensor(L + name, i, role, "", shape, **kw)

        out += [
            t("attn.wq_du.weight", "Q projection", (h * d, n)),
            t("attn.wk_dv.weight", "K projection", (kv * d, n)),
            t("attn.wv_dv.weight", "V projection", (kv * d, n)),
            t("attn.wo_ud.weight", "attention output projection", (n, h * d)),
            t("attn.gate_attn.weight", "attention output gate (sigmoid)", (h * d, n)),
            t("attn.wr_du.weight", "relative query projection", (h * c.d_rel, n)),
            t("attn.attn_sink_proj.weight", "sink logit per head", (h, n)),
            t("attn.q_l2_clip.scale", "Q clip scale", (h, d), alternatives=((h * d,),)),
            t(
                "attn.rel_l2_clip.scale",
                "relative query clip scale",
                (h, c.d_rel),
                alternatives=((h * c.d_rel,),),
            ),
            t(
                "attn.rel_logits_proj.proj",
                "relative bias table",
                (c.d_rel, extent),
                transform="transpose to [extent, d_rel], a row per distance",
            ),
            t(
                "attn_sconv.weight",
                "attention post conv",
                (n, 1, k),
                transform="squeeze to [C, K]",
                alternatives=((n, k),),
            ),
            t(
                "mlp_sconv.weight",
                "FFN post conv",
                (n, 1, k),
                transform="squeeze to [C, K]",
                alternatives=((n, k),),
            ),
            t("mlp_norm.weight", "FFN input RMS norm", (n,)),
            t("mlp.gate.weight", "router", (c.experts, n)),
            t("mlp.gate.bias", "router score correction (selection only)", (c.experts,)),
        ]
        out.append(
            Tensor(
                f"{p}attn_res.mlp_queries.{i}",
                i,
                "FFN depth-mix query",
                "",
                (n,),
                alternatives=((1, n),),
            )
        )
        if i > 0:
            # attn_queries.{i-1} feeds layer i (llama.cpp's converter shifts it)
            q = 1 if local else 3
            out.append(
                Tensor(
                    f"{p}attn_res.attn_queries.{i - 1}",
                    i,
                    f"attention depth-mix quer{'y' if q == 1 else 'ies (Q, K, V)'}",
                    "",
                    (q, n),
                    alternatives=((n,),) if q == 1 else (),
                )
            )
        if local:
            out += [
                t("attn_norm.weight", "attention input RMS norm", (n,)),
                t(
                    "attn.k_sconv.weight",
                    "K conv, static taps",
                    (kv * d, 1, k),
                    transform="squeeze to [C, K]",
                    alternatives=((kv * d, k),),
                ),
                t(
                    "attn.v_sconv.weight",
                    "V conv, static taps",
                    (kv * d, 1, k),
                    transform="squeeze to [C, K]",
                    alternatives=((kv * d, k),),
                ),
            ]
        else:
            out += [
                t("q_input_norm.weight", "Q input RMS norm", (n,)),
                t("k_input_norm.weight", "K input RMS norm", (n,)),
                t("v_input_norm.weight", "V input RMS norm", (n,)),
                t(
                    "attn.k_sconv.static_w",
                    "K conv, static taps",
                    (k, kv * d),
                    transform="flip taps, transpose to [C, K] (tap 0 the oldest)",
                ),
                t(
                    "attn.v_sconv.static_w",
                    "V conv, static taps",
                    (k, kv * d),
                    transform="flip taps, transpose to [C, K] (tap 0 the oldest)",
                ),
                t(
                    "attn.k_sconv.weight_proj",
                    "K conv, input-dependent taps per KV head",
                    (k * kv, n),
                ),
                t(
                    "attn.v_sconv.weight_proj",
                    "V conv, input-dependent taps per KV head",
                    (k * kv, n),
                ),
            ]
        if c.loop_start <= i < c.loop_end:
            for ctl in ("attn", "k", "v", "mlp"):
                out += [
                    t(
                        f"controllers.{ctl}.down_weight",
                        f"loop controller ({ctl}) down",
                        (c.gate_rank, 2 * n),
                    ),
                    t(
                        f"controllers.{ctl}.gain_weight",
                        f"loop controller ({ctl}) gain",
                        (n, c.gate_rank),
                    ),
                    t(
                        f"controllers.{ctl}.forget_weight",
                        f"loop controller ({ctl}) forget",
                        (n, c.gate_rank),
                    ),
                ]
        for w, rows, cols, role in (
            ("w13_weight", 2 * c.expert_width, n, "experts gate/up, rows interleaved"),
            ("w2_weight", n, c.expert_width, "experts down"),
        ):
            out.append(Tensor(f"{L}mlp.experts.{w}", i, role, "", (c.experts, rows, cols)))
    return out


def _pack(t: Tensor, fmt: str) -> Tensor:
    """Fills in the stored format and, for packed experts, the byte shape and companions."""
    if fmt not in ("nvfp4", "mxfp8"):
        return Tensor(t.name, t.layer, t.role, fmt, t.shape, t.transform, t.alternatives)
    e, rows, cols = t.shape
    block = 16 if fmt == "nvfp4" else 32
    if cols % block:
        raise ValueError(f"{t.name}: {cols} columns do not divide into blocks of {block}")
    if fmt == "nvfp4":
        companions = {
            t.name + "_scale": ("F8_E4M3", (e, rows, cols // 16)),
            t.name + "_amax": ("F32", (e,)),
            t.name + "_outer_scale_denominator": ("F32", (1,)),
        }
        return Tensor(
            t.name,
            t.layer,
            t.role,
            fmt,
            (e, rows, cols // 2),
            "keep: E2M1 pairs, low nibble first",
            companions=companions,
        )
    # the stored block is (1, 32) though hf_quant_config.json says [32, 32]
    return Tensor(
        t.name,
        t.layer,
        t.role,
        fmt,
        (e, rows, cols),
        "keep: E4M3, one UE8M0 scale per 32 along a row",
        companions={t.name + "_scale": ("U8", (e, rows, cols // 32))},
    )


def plan(c: Config, quant: dict) -> list[Tensor]:
    """The text model's tensors, globals first, then layer by layer. Raises when
    `hf_quant_config.json` names a tensor the plan does not expect, leaves one
    out, or packs anything but the routed experts."""
    fmts = formats(quant)
    expected = _expected(c)
    names = [t.name for t in expected]
    if len(set(names)) != len(names):
        raise AssertionError("plan names a tensor twice")
    missing = sorted(set(names) - set(fmts))
    extra = sorted(set(fmts) - set(names))
    if missing or extra:
        raise ValueError(
            f"tensor list differs from hf_quant_config.json: missing {missing[:5]}, "
            f"unexpected {extra[:5]} ({len(missing)} and {len(extra)})"
        )
    out = []
    for t in expected:
        fmt = fmts[t.name]
        packed = fmt in ("nvfp4", "mxfp8")
        if packed != t.name.endswith(("w13_weight", "w2_weight")):
            raise ValueError(f"{t.name}: format {fmt}; only routed experts may be packed")
        out.append(_pack(t, fmt))
    return out


def read_header(path: Path) -> dict[str, dict]:
    """The tensors in a safetensors file's header, without reading any data."""
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        if size > 100 << 20:
            raise ValueError(f"{path}: header of {size} bytes is not plausible")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return header


def check(tensors: list[Tensor], header: dict[str, dict]) -> list[str]:
    """Differences between the plan and a header (text-model tensors only)."""
    problems = []
    want: dict[str, tuple[str, tuple[tuple[int, ...], ...]]] = {}
    for t in tensors:
        want[t.name] = (DTYPES[t.stored], (t.shape,) + t.alternatives)
        for name, (dtype, shape) in t.companions.items():
            want[name] = (dtype, (shape,))
    for name, (dtype, shapes) in want.items():
        got = header.get(name)
        if got is None:
            problems.append(f"missing {name}")
            continue
        if got["dtype"] != dtype:
            problems.append(f"{name}: dtype {got['dtype']}, expected {dtype}")
        if tuple(got["shape"]) not in shapes:
            problems.append(
                f"{name}: shape {tuple(got['shape'])}, expected {' or '.join(map(str, shapes))}"
            )
    for name in sorted(header):
        if name.startswith("model.llm.") and name not in want:
            problems.append(f"unexpected {name}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=FIXTURES / "config.json")
    ap.add_argument("--quant", type=Path, default=FIXTURES / "hf_quant_config.json")
    ap.add_argument(
        "--check",
        type=Path,
        nargs="*",
        default=[],
        help="safetensors files to hold to the plan (headers only; several shards are merged)",
    )
    args = ap.parse_args(argv)
    with open(args.quant, encoding="utf-8") as f:
        tensors = plan(Config.load(args.config), json.load(f))
    if not args.check:
        for t in tensors:
            layer = "-" if t.layer is None else t.layer
            print(f"{t.name}\t{layer}\t{t.stored}\t{t.shape}\t{t.transform}")
        return 0
    header: dict[str, dict] = {}
    for path in args.check:
        header.update(read_header(path))
    problems = check(tensors, header)
    for p in problems:
        print(p)
    print(f"{len(tensors)} tensors planned, {len(problems)} differences")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
