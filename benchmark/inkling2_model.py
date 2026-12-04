#!/usr/bin/env python3
"""Inkling 2 Mini's config, and the order a token visits its layers in.

    cd benchmark && python3 -m unittest test_inkling2_model

`Config.load` reads the checkpoint's `config.json` (a copy is in
`tests/Emone/Kernels/Inkling2/Inkling2Fixtures/config.json`) and refuses what
emone does not implement, the same checks llama.cpp's converter and loader
make. `schedule` writes out, symbolically, every layer visit of one token:
which physical layer and which cache slot it uses, what each depth mix sees,
and where the loop's messages come from. It is transcribed from llama.cpp's
graphs (`src/models/inkling2.cpp`, `build_layer` and `build_output`;
`src/models/inkling2-loop.cpp`, the graph constructor), master on 2026-12-04.

Names in the schedule: `embed` is the normalized token embedding; `out{v}` is
visit v's output; `mid{v}` is visit v's FFN input (the stream after
attention). A depth mix over `[a, b, c]` mixes those states; order does not
matter. No weights, no numbers: the schedule is the dataflow only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    hidden: int
    layers: int
    vocab: int
    vocab_unpadded: int
    heads: int
    kv_heads: int
    head_dim: int
    d_rel: int
    rel_extent: int
    window: int
    local_layers: frozenset[int]
    conv_kernel: int
    block_size: int
    experts: int
    top_k: int
    expert_width: int
    route_scale: float
    situ_beta: float
    situ_linear_beta: float
    qk_clip: float
    rel_clip: float
    log_scale_floor: int
    log_scale_alpha: float
    rms_eps: float
    final_softcap: float
    loop_start: int
    loop_end: int
    passes: int
    gate_rank: int
    eos: int

    @staticmethod
    def load(path: Path | str) -> "Config":
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        return Config.from_dict(doc)

    @staticmethod
    def from_dict(doc: dict) -> "Config":
        if doc.get("model_type") != "inkling2_loop":
            raise ValueError(f"not an Inkling 2 loop model: model_type {doc.get('model_type')!r}")
        t = doc["text_config"]
        loop = t["loop_config"]
        # what emone (and llama.cpp) implement; anything else is refused, not guessed at
        for key, want in (
            ("q_bias", False),
            ("o_bias", False),
            ("n_shared_experts", 0),
            ("use_value_norm_no_gamma", True),
            ("attn_res_normalize_values", True),
            ("use_gate_bias", True),
        ):
            if t.get(key, want) != want:
                raise ValueError(f"unsupported {key}={t[key]!r}")
        if loop.get("is_varloop", False):
            raise ValueError("variable loops are not supported")
        for key in ("swa_head_dim", "swa_num_attention_heads", "swa_num_key_value_heads"):
            base = {
                "swa_head_dim": "head_dim",
                "swa_num_attention_heads": "num_attention_heads",
                "swa_num_key_value_heads": "num_key_value_heads",
            }[key]
            if t.get(key, t[base]) != t[base]:
                raise ValueError(
                    f"{key} differs from {base}: per-layer head shapes are not supported"
                )
        c = Config(
            hidden=t["hidden_size"],
            layers=t["num_hidden_layers"],
            vocab=t["vocab_size"],
            vocab_unpadded=t["unpadded_vocab_size"],
            heads=t["num_attention_heads"],
            kv_heads=t["num_key_value_heads"],
            head_dim=t["head_dim"],
            d_rel=t["d_rel"],
            rel_extent=t["rel_extent"],
            window=t["sliding_window_size"],
            local_layers=frozenset(t["local_layer_ids"]),
            conv_kernel=t["sconv_kernel_size"],
            block_size=t["n_layers_per_attn_res_block"],
            experts=t["n_routed_experts"],
            top_k=t["num_experts_per_tok"],
            expert_width=t["intermediate_size"],
            route_scale=float(t["route_scale"]),
            situ_beta=float(t["mlp_gate_softcap"]),
            situ_linear_beta=float(t["mlp_up_softcap"]),
            qk_clip=float(t["qk_l2_clip_threshold"]),
            rel_clip=float(t["rel_l2_clip_threshold"]),
            log_scale_floor=t["log_scaling_n_floor"],
            log_scale_alpha=float(t["log_scaling_alpha"]),
            rms_eps=float(t["rms_norm_eps"]),
            final_softcap=float(t["final_logit_softcapping"]),
            loop_start=loop["core_start"],
            loop_end=loop["core_end"],
            passes=loop["num_passes"],
            gate_rank=loop["gate_rank"],
            eos=doc["eos_token_id"],
        )
        c.validate()
        return c

    def validate(self) -> None:
        def need(ok: bool, what: str) -> None:
            if not ok:
                raise ValueError(f"invalid Inkling 2 config: {what}")

        need(min(self.hidden, self.layers, self.heads, self.kv_heads, self.head_dim) > 0, "sizes")
        need(self.heads % self.kv_heads == 0, "heads must be a multiple of kv_heads")
        need(0 < self.vocab_unpadded <= self.vocab, "vocabulary")
        need(
            min(self.d_rel, self.rel_extent, self.window, self.block_size, self.log_scale_floor)
            > 0,
            "attention sizes",
        )
        need(2 <= self.conv_kernel <= 64, "conv kernel")
        need(0 < self.top_k <= self.experts, "experts")
        need(self.local_layers <= set(range(self.layers)), "local_layer_ids")
        for v in (
            self.rms_eps,
            self.qk_clip,
            self.rel_clip,
            self.situ_beta,
            self.situ_linear_beta,
            self.route_scale,
        ):
            need(
                v > 0 and v == v and v != float("inf"),
                "norm, clip and scale parameters must be finite and positive",
            )
        need(self.log_scale_alpha >= 0, "log scale alpha")
        need(0 < self.loop_start < self.loop_end <= self.layers, "loop core")
        need(
            self.loop_start % self.block_size == 0 and self.loop_end % self.block_size == 0,
            "loop core must start and end on block boundaries",
        )
        need(self.passes >= 2 and self.gate_rank >= 1, "loop passes and rank")

    def is_local(self, layer: int) -> bool:
        return layer in self.local_layers

    @property
    def core(self) -> int:
        return self.loop_end - self.loop_start

    @property
    def visits(self) -> int:
        return self.layers + (self.passes - 1) * self.core

    @property
    def slots(self) -> int:
        """KV and conv-state slots: one per visit (llama.cpp's n_layer_all)."""
        return self.visits

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    def conv_offsets(self) -> dict[str, int]:
        """Channel offsets of the four convolutions in one slot's conv state,
        in llama.cpp's order: K, V, attention output, FFN output."""
        kv = self.kv_dim
        return {
            "k": 0,
            "v": kv,
            "attn": 2 * kv,
            "ffn": 2 * kv + self.hidden,
            "total": 2 * kv + 2 * self.hidden,
        }


def layer_of_slot(c: Config, slot: int) -> int:
    """llama.cpp `layer_phys`: slots past the physical layers repeat the core."""
    return slot if slot < c.layers else c.loop_start + (slot - c.layers) % c.core


def schedule(c: Config) -> dict:
    """Every visit of one token, in order, and the output mix."""
    visits: list[dict] = []
    blocks: list[str] = []
    cur = "embed"

    def layer(slot: int, ip: int, messages: dict | None, pass_: int | None) -> None:
        nonlocal cur
        v = len(visits)
        il = layer_of_slot(c, slot)
        local = c.is_local(il)
        # layer 0 has no attention-input query: its input is the stream as is
        attn_mix = None if il == 0 else {"states": blocks + [cur], "queries": 1 if local else 3}
        block_start = ip % c.block_size == 0
        inp = cur
        if block_start:
            # a new residual stream: the earlier one joins the mixed blocks
            blocks.append(inp)
            mid_from = ["attn"]
        else:
            mid_from = [inp, "attn"]
        visits.append(
            {
                "visit": v,
                "pass": pass_,
                "layer": il,
                "slot": slot,
                "local": local,
                "input": inp,
                "attn_mix": attn_mix,
                "block_start": block_start,
                "mid": f"mid{v}",
                "mid_sum": mid_from,
                "ffn_mix": blocks + [f"mid{v}"],
                "messages": messages,
                "output": f"out{v}",
            }
        )
        cur = f"out{v}"

    for il in range(c.loop_start):
        layer(il, il, None, None)
    prelude, prelude_blocks = cur, list(blocks)
    for p in range(c.passes):
        bank: dict | None = None
        if p > 0:
            # the previous pass's blocks after the first core block, and its output
            bank = {"states": blocks[len(prelude_blocks) + 1 :] + [cur]}
            cur, blocks = prelude, list(prelude_blocks)
        for ip in range(c.loop_start, c.loop_end):
            slot = ip if p == 0 else c.layers + (p - 1) * c.core + (ip - c.loop_start)
            layer(slot, ip, bank, p)
    for il in range(c.loop_end, c.layers):
        layer(il, il, None, None)
    return {"visits": visits, "output_mix": blocks + [cur]}
