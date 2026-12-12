"""The ablation arms and the two stages that run them.

Every arm is the same skeleton (pre-norm blocks, SwiGLU FFN, tied embeddings) built from
`legacy/aether/model.py`; only the mixer in each of the 12 layers changes. The SSM and conv
mixers are parameter-matched to one attention mixer, so all arms are within 1% in size.

Init: every arm uses the standard GPT-2 rule (weights std 0.02, residual outputs divided by
sqrt(2 * n_layers)). The archived CPU lab used 0.02 / sqrt(fan_in), about 22x smaller at
d=512, for attention, conv and FFN weights while the SSM had its own init; the
`*_oldinit` arms reproduce that to measure how much it mattered.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "legacy"))

from aether.components.attention import CausalSelfAttention  # noqa: E402
from aether.model import AetherConfig, AetherForCausalLM  # noqa: E402


class SlidingWindowAttention(CausalSelfAttention):
    """Causal attention over the last `window` positions only, like LFM3's SWA layers."""

    def __init__(self, d_model, n_heads, d_k, max_seq_len, window):
        super().__init__(d_model, n_heads, d_k, max_seq_len=max_seq_len)
        self.window = window
        i = torch.arange(max_seq_len)
        gap = i.view(-1, 1) - i.view(1, -1)
        self.register_buffer("win_mask", (gap >= 0) & (gap < window), persistent=False)

    def forward(self, x):
        b, length, _ = x.shape

        def heads(t):
            return t.view(b, length, self.n_heads, self.d_k).transpose(1, 2)

        q = self._rope(heads(self.w_q(x)))
        k = self._rope(heads(self.w_k(x)))
        out = F.scaled_dot_product_attention(q, k, heads(self.w_v(x)),
                                             attn_mask=self.win_mask[:length, :length])
        return self.w_o(out.transpose(1, 2).reshape(b, length, self.n_heads * self.d_k))

    def init_state(self, batch, device=None, dtype=torch.float32):
        return dict(super().init_state(batch, device=device, dtype=dtype), t=0)

    def step(self, x, state):
        """One-token decode keeping only the last `window` keys (memory stays flat)."""
        b, t, h, dk = x.size(0), state["t"], self.n_heads, self.d_k
        q = self._rope(self.w_q(x).view(b, h, 1, dk), t)
        k = torch.cat([state["k"], self._rope(self.w_k(x).view(b, h, 1, dk), t)], dim=2)[:, :, -self.window:]
        v = torch.cat([state["v"], self.w_v(x).view(b, h, 1, dk)], dim=2)[:, :, -self.window:]
        out = F.scaled_dot_product_attention(q, k, v)
        return self.w_o(out.reshape(b, h * dk)), dict(k=k, v=v, t=t + 1)


@dataclass(frozen=True)
class Dims:
    vocab: int = 50257          # GPT-2 tokenizer
    d_model: int = 512
    d_inner: int = 1536
    n_layers: int = 12
    n_heads: int = 8
    d_k: int = 64
    max_seq: int = 1024
    ssm_head_dim: int = 32
    ssm_state_dim: int = 64
    chunk: int = 32             # compressed-attention chunk


@dataclass(frozen=True)
class Arm:
    block: tuple[str, ...]   # repeated over the layers (cut short if longer than the model)
    router: bool = False
    old_init: bool = False
    what: str = ""
    share: int = 0       # > 0: only this many distinct layers; layer i reuses layer i % share
    n_layers: int = 0    # > 0: this many layers instead of the experiment's


_LOOP6 = ("conv", "ssm", "conv", "attn", "conv", "attn")

ARMS: dict[str, Arm] = {
    "transformer": Arm(("attn", "attn", "attn", "attn"), what="baseline"),
    "v2": Arm(("conv", "ssm", "conv", "attn"), what="Aether v2"),
    "add_ssm": Arm(("attn", "ssm", "attn", "attn"), what="transformer + SSM only"),
    "add_conv": Arm(("conv", "attn", "conv", "attn"), what="transformer + conv only"),
    "no_attn": Arm(("conv", "ssm", "conv", "ssm"), what="v2 without attention"),
    "ssm3_attn": Arm(("ssm", "ssm", "ssm", "attn"), what="v2, conv -> SSM"),
    "conv3_attn": Arm(("conv", "conv", "conv", "attn"), what="v2, SSM -> conv"),
    "v2_fsa2": Arm(("conv", "ssm", "conv", "fsa2"), what="v2, attention -> compressed attention"),
    "v2_router": Arm(("conv", "ssm", "conv", "attn"), router=True, what="v2 + causal depth router"),
    # The block layout of LFM3, rebuilt from our parts; not Liquid's actual model.
    "lfm_style": Arm(("conv", "conv", "swa", "attn"), what="LFM-style: conv, conv, window attn, attn"),
    # Same layer counts as v2 (3 SSM in 12); only the SSM's position differs, LFM-style order.
    "balanced": Arm(("conv", "conv", "ssm", "attn"), what="v2, SSM moved next to attention"),
    # Between conv-only (0 SSM layers) and v2 (3): one SSM in twelve.
    "ssm_light": Arm(("conv", "ssm", "conv", "attn") + ("conv", "conv", "conv", "attn") * 2,
                     what="one SSM in twelve layers"),
    # Looping: 6 distinct layers run twice = the work of 12 layers with half the layer weights.
    # v2_6layer is the control: the same 6 layers run once. Looping must beat it to be worth it.
    "v2_loop2": Arm(_LOOP6, share=6, what="6 shared layers run twice"),
    "v2_6layer": Arm(_LOOP6, n_layers=6, what="the same 6 layers run once"),
    "transformer_oldinit": Arm(("attn", "attn", "attn", "attn"), old_init=True,
                               what="baseline, CPU-lab init"),
    "v2_oldinit": Arm(("conv", "ssm", "conv", "attn"), old_init=True, what="v2, CPU-lab init"),
}


def _standard_init(model: AetherForCausalLM) -> None:
    std = 0.02
    residual_std = std / math.sqrt(2.0 * model.config.n_layers)
    for block in model.blocks:
        for name, module in block.named_modules():
            if isinstance(module, nn.Linear):
                residual = name.endswith(("out_proj", "w_down", "w_o"))
                nn.init.normal_(module.weight, 0.0, residual_std if residual else std)
        if hasattr(block.mixer, "post_init"):   # the SSM's own init is part of its design
            block.mixer.post_init()


def build(name: str, dims: Dims = Dims(), max_positions: int | None = None) -> AetherForCausalLM:
    """max_positions: room for longer inputs at evaluation. Weights are unchanged by it."""
    arm = ARMS[name]
    positions = max_positions or dims.max_seq
    L = arm.n_layers or dims.n_layers
    layers =tuple(arm.block[i % len(arm.block)] for i in range(L))
    points = (L // 4, L // 2, 3 * L // 4) if arm.router else ()
    keep = (0.50, 0.70, 1.00) if arm.router else ()
    config = AetherConfig(
        vocab_size=dims.vocab, d_model=dims.d_model, d_inner=dims.d_inner, n_layers=L,
        n_heads=dims.n_heads, d_k=dims.d_k, max_seq_len=positions,
        arch="aether_v2", layer_pattern=tuple("attn" if m == "swa" else m for m in layers),
        ssm_head_dim=dims.ssm_head_dim, ssm_state_dim=dims.ssm_state_dim,
        fsa2_chunk_size=dims.chunk, mod_routing_points=points, mod_keep_ratios=keep,
    )
    model = AetherForCausalLM(config)
    for block, kind in zip(model.blocks, layers):
        if kind == "swa":
            block.mixer = SlidingWindowAttention(
                dims.d_model, dims.n_heads, dims.d_k, positions,
                window=dims.max_seq // 8)   # 128: a quarter of the training length
    if arm.share:
        for i in range(arm.share, L):
            model.blocks[i] = model.blocks[i % arm.share]
    if not arm.old_init:
        _standard_init(model)
    return model


# Settings shared by every arm in a stage. 16 x 512 = 8,192 tokens per step.
_COMMON = dict(batch=16, seq=512, lr=5e-4, eval_windows=64)

STAGES: dict[str, dict] = {
    # Ranking pass: early training only (about 20 minutes per arm on the RX 7600).
    "screen": dict(
        _COMMON, tokens=20_000_000, warmup=250, eval_every=250, ckpt_every=250,
        queue=[(a, 0) for a in (
            "transformer", "v2", "transformer_oldinit", "v2_oldinit", "add_ssm", "add_conv",
            "no_attn", "ssm3_attn", "conv3_attn", "v2_fsa2", "v2_router", "lfm_style")],
    ),
    # The comparison that counts (about 2.5 hours per arm). Highest-value arms first.
    "main": dict(
        _COMMON, tokens=150_000_000, warmup=1000, eval_every=500, ckpt_every=250,
        queue=[(a, 0) for a in (
            "transformer", "v2", "conv3_attn", "ssm3_attn", "lfm_style", "balanced", "ssm_light",
            "v2_loop2", "v2_6layer", "add_ssm", "add_conv", "no_attn", "v2_fsa2")] + [("transformer", 1), ("v2", 1)],
    ),
}
