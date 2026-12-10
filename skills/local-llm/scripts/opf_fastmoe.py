"""Faster MoE forward for OpenAI Privacy Filter on Apple Silicon / CPU.

The reference non-Triton path gathers a full copy of 4 experts' weights for EVERY token
(self.mlp1_weight[expert_indices]) and upcasts them to fp32, so cost grows ~linearly
with tokens x expert size. This version groups tokens by expert and runs one matmul per
used expert instead. Same math (fp32 accumulate); spans verified identical to the
reference path. ~10x faster on CPU. Import this module before creating OPF() to activate.

Usage:
    import opf_fastmoe  # noqa: F401  (patches on import)
    from opf._api import OPF
    o = OPF(device="cpu")
"""
import torch
import torch.nn.functional as F
from opf._model import model as M

_orig_forward = M.MLPBlock.forward


def _fast_forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError("MLPBlock expects batched 3D tensor input")
    batch_shape = x.shape[:-1]
    t = self.norm(x).reshape(-1, x.shape[-1])
    g = F.linear(t.float(), self.gate.weight.float(), self.gate.bias.float())
    top = torch.topk(g, k=self.experts_per_token, dim=-1, sorted=True)
    w = torch.softmax(top.values, dim=1) / self.experts_per_token
    n_tok, k = top.indices.shape
    flat_e = top.indices.reshape(-1)
    flat_tok = torch.arange(n_tok, device=t.device).repeat_interleave(k)
    flat_w = w.reshape(-1)
    tf = t.float()
    out = torch.zeros((n_tok, self.mlp2_weight.shape[-1]), device=t.device, dtype=torch.float32)
    for e in torch.unique(flat_e).tolist():
        sel = flat_e == e
        toks = flat_tok[sel]
        h = tf[toks] @ self.mlp1_weight[e].float() + self.mlp1_bias[e].float()
        h = M.swiglu(h, limit=self.swiglu_limit, packed=self.packed_geglu).float()
        o = h @ self.mlp2_weight[e].float() + self.mlp2_bias[e].float()
        out.index_add_(0, toks, o * flat_w[sel, None])
    out = out * self.experts_per_token
    return x + out.to(x.dtype).reshape(*batch_shape, -1)


def enable():
    M.MLPBlock.forward = _fast_forward


def disable():
    M.MLPBlock.forward = _orig_forward


enable()
