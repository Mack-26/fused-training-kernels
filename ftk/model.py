"""A compact Llama-style decoder used to measure end-to-end training throughput.

`kernels` selects the implementation of the memory-bound ops; everything else (GEMMs,
SDPA attention, optimizer) is identical across variants:
  eager      plain PyTorch as in HF Llama (ftk.reference), full logits + F.cross_entropy
  ours       ftk Triton kernels (RMSNorm, SwiGLU, RoPE, fused linear-CE)
  ours_cuda  same, but RMSNorm and SwiGLU use the hand-written CUDA C++ kernels
  liger      Liger-Kernel's equivalents (external baseline)
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ftk import ops, reference

KERNELS = ("eager", "ours", "ours_cuda", "liger")


@dataclass
class LlamaConfig:
    vocab: int = 128256
    hidden: int = 2048
    inter: int = 8192
    layers: int = 16
    heads: int = 32
    kv_heads: int = 8
    eps: float = 1e-5
    rope_theta: float = 500000.0

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads


class _Ops:
    """Dispatches the four fused ops for one `kernels` choice."""

    def __init__(self, kernels: str):
        assert kernels in KERNELS, kernels
        self.kernels = kernels
        if kernels == "liger":
            from liger_kernel.transformers import functional as lf
            self.lf = lf

    def rmsnorm(self, x, w, eps):
        k = self.kernels
        if k == "eager":
            return reference.rmsnorm(x, w, eps)
        if k == "liger":
            return self.lf.liger_rms_norm(x, w, eps)
        return ops.rmsnorm(x, w, eps, backend="cuda" if k == "ours_cuda" else "triton")

    def swiglu(self, gate, up):
        k = self.kernels
        if k == "eager":
            return F.silu(gate) * up
        if k == "liger":
            return self.lf.liger_swiglu(gate, up)
        return ops.swiglu(gate, up, backend="cuda" if k == "ours_cuda" else "triton")

    def rope(self, q, k_, cos, sin):
        """q: [B,S,Hq,D], k: [B,S,Hk,D]; cos/sin [S, D/2]. Returns tensors in [B,S,H,D]."""
        if self.kernels == "eager":
            return reference.apply_rope_hf(q, k_, cos, sin)
        if self.kernels == "liger":
            # Liger expects [B,H,S,D] and full-width [1,S,D] cos/sin
            c = torch.cat([cos, cos], -1)[None].to(q.dtype)
            s = torch.cat([sin, sin], -1)[None].to(q.dtype)
            oq, ok = self.lf.liger_rope(q.transpose(1, 2), k_.transpose(1, 2), c, s)
            return oq.transpose(1, 2), ok.transpose(1, 2)
        return ops.apply_rope(q, k_, cos, sin)

    def lm_loss(self, h, w, labels):
        if self.kernels == "eager":
            logits = h @ w.t()
            return F.cross_entropy(logits.float(), labels)
        if self.kernels == "liger":
            return self.lf.liger_fused_linear_cross_entropy(h, w, labels)
        return ops.fused_linear_cross_entropy(h, w, labels)


class Block(nn.Module):
    def __init__(self, cfg: LlamaConfig, o: _Ops):
        super().__init__()
        self.cfg, self.o = cfg, o
        D = cfg.head_dim
        self.attn_norm = nn.Parameter(torch.ones(cfg.hidden))
        self.mlp_norm = nn.Parameter(torch.ones(cfg.hidden))
        self.q = nn.Linear(cfg.hidden, cfg.heads * D, bias=False)
        self.k = nn.Linear(cfg.hidden, cfg.kv_heads * D, bias=False)
        self.v = nn.Linear(cfg.hidden, cfg.kv_heads * D, bias=False)
        self.o_proj = nn.Linear(cfg.heads * D, cfg.hidden, bias=False)
        self.gate = nn.Linear(cfg.hidden, cfg.inter, bias=False)
        self.up = nn.Linear(cfg.hidden, cfg.inter, bias=False)
        self.down = nn.Linear(cfg.inter, cfg.hidden, bias=False)

    def forward(self, x, cos, sin):
        cfg, o = self.cfg, self.o
        B, S, _ = x.shape
        D = cfg.head_dim
        h = o.rmsnorm(x, self.attn_norm, cfg.eps)
        q = self.q(h).view(B, S, cfg.heads, D)
        k = self.k(h).view(B, S, cfg.kv_heads, D)
        v = self.v(h).view(B, S, cfg.kv_heads, D)
        q, k = o.rope(q, k, cos, sin)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), is_causal=True, enable_gqa=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(B, S, -1))
        h = o.rmsnorm(x, self.mlp_norm, cfg.eps)
        return x + self.down(o.swiglu(self.gate(h), self.up(h)))


class Llama(nn.Module):
    def __init__(self, cfg: LlamaConfig, kernels: str = "eager"):
        super().__init__()
        self.cfg = cfg
        self.o = _Ops(kernels)
        self.embed = nn.Embedding(cfg.vocab, cfg.hidden)
        self.blocks = nn.ModuleList(Block(cfg, self.o) for _ in range(cfg.layers))
        self.norm = nn.Parameter(torch.ones(cfg.hidden))
        self.lm_head = nn.Linear(cfg.hidden, cfg.vocab, bias=False)

    def rope_tables(self, S: int, device):
        D = self.cfg.head_dim
        inv = 1.0 / (self.cfg.rope_theta ** (torch.arange(0, D, 2, device=device).float() / D))
        ang = torch.arange(S, device=device).float()[:, None] * inv[None, :]
        return ang.cos(), ang.sin()

    def forward(self, input_ids, labels):
        B, S = input_ids.shape
        cos, sin = self.rope_tables(S, input_ids.device)
        x = self.embed(input_ids)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.o.rmsnorm(x, self.norm, self.cfg.eps)
        return self.o.lm_loss(x.reshape(B * S, -1), self.lm_head.weight, labels.reshape(-1))
