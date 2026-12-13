"""A chunked gated delta rule for TRAINING Qwen3.5's linear-attention layers with mlx_lm.

Why: mlx_lm (0.31) trains Qwen3.5's GatedDeltaNet with `gated_delta_ops`, a Python loop over every token that keeps
each step's [heads, 128, 128] float32 state for the backward pass: about 2 MB x 3 per token per layer, so ~13 GB per
linear layer at local-silo's ~2.2k-token prompts. That cannot fit on a 16 GB Mac (and the loop is slow).

This is the chunk-parallel (WY / UT-transform) form used by flash-linear-attention and by transformers'
`torch_chunk_gated_delta_rule`, written in MLX ops: within a chunk of C tokens everything is matmuls; only one state
per chunk is kept. Same maths as the recurrence; `selftest()` checks outputs and gradients against mlx_lm's own
`gated_delta_ops` on the CPU.

`patch()` swaps it in for training only (use_kernel=False and no mask); inference keeps mlx_lm's Metal kernel.
"""
import mlx.core as mx
import mlx.nn as nn

CHUNK = 64


def _log_g(A_log, a, dt_bias):
    # log of mlx_lm's compute_g: g = exp(-exp(A_log) * softplus(a + dt_bias))
    return -mx.exp(A_log.astype(mx.float32)) * nn.softplus((a + dt_bias).astype(mx.float32))


def _inv_unit_lower(A, base=16):
    """(I - A)^-1 for strictly lower-triangular A [..., n, n]."""
    n = A.shape[-1]
    if n <= base:
        rows = [A[..., 0, :]]
        for i in range(1, n):
            X = mx.stack(rows, axis=-2)                                # [..., i, n] rows solved so far
            rows.append(A[..., i, :] + (A[..., i, :i, None] * X).sum(-2))
        return mx.stack(rows, axis=-2) + mx.eye(n, dtype=A.dtype)
    h = n // 2
    i11 = _inv_unit_lower(A[..., :h, :h], base)
    i22 = _inv_unit_lower(A[..., h:, h:], base)
    i21 = i22 @ A[..., h:, :h] @ i11
    top = mx.concatenate([i11, mx.zeros(i11.shape[:-1] + (n - h,), A.dtype)], axis=-1)
    return mx.concatenate([top, mx.concatenate([i21, i22], axis=-1)], axis=-2)


def gated_delta_chunked(q, k, v, log_g, beta, state=None, chunk=CHUNK):
    """q, k: [B, T, Hk, Dk]; v: [B, T, Hv, Dv]; log_g, beta: [B, T, Hv]; state: [B, Hv, Dv, Dk] (mlx_lm layout).
    q is expected already scaled (mlx_lm scales it before the call). Returns (y [B, T, Hv, Dv], state)."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    dtype = q.dtype
    if Hv // Hk > 1:
        q = mx.repeat(q, Hv // Hk, -2)
        k = mx.repeat(k, Hv // Hk, -2)
    # -> [B, H, T, D], float32
    q, k, v = (x.astype(mx.float32).transpose(0, 2, 1, 3) for x in (q, k, v))
    lg, beta = (x.astype(mx.float32).transpose(0, 2, 1) for x in (log_g, beta))
    pad = (-T) % chunk
    if pad:
        q, k, v = (mx.pad(x, [(0, 0), (0, 0), (0, pad), (0, 0)]) for x in (q, k, v))
        lg, beta = (mx.pad(x, [(0, 0), (0, 0), (0, pad)]) for x in (lg, beta))
    N = (T + pad) // chunk
    C = chunk

    def chunks(x):
        return x.reshape(B, Hv, N, C, *x.shape[3:])

    kb = chunks(k * beta[..., None])
    vb = chunks(v * beta[..., None])
    q, k = chunks(q), chunks(k)
    lg = mx.cumsum(chunks(lg), axis=-1)                       # [B, H, N, C] cumulative log decay in each chunk
    idx = mx.arange(C)
    lower = idx[:, None] >= idx[None, :]                     # incl. diagonal
    strict = idx[:, None] > idx[None, :]
    diff = lg[..., :, None] - lg[..., None, :]
    decay = mx.exp(mx.where(lower, diff, -mx.inf))            # [B, H, N, C, C], 0 above the diagonal

    # UT transform: Tinv = (I + strictly_lower(diag(beta) K K^T * decay))^-1. Exact blocked inverse (forward
    # substitution on 16x16 blocks, joined with the 2x2 block formula). A power series is NOT stable here: real keys
    # are highly correlated.
    A = mx.where(strict, -(kb @ k.swapaxes(-1, -2)) * decay, 0.0)   # [B, H, N, C, C]
    Tinv = _inv_unit_lower(A)
    u = Tinv @ vb                                              # [B, H, N, C, Dv]
    w = Tinv @ (kb * mx.exp(lg)[..., None])                   # [B, H, N, C, Dk]

    S = (mx.zeros((B, Hv, Dk, Dv), mx.float32) if state is None
         else state.astype(mx.float32).swapaxes(-1, -2))     # [B, H, Dk, Dv]
    outs = []
    for i in range(N):
        qi, ki, ui, wi, lgi = q[:, :, i], k[:, :, i], u[:, :, i], w[:, :, i], lg[:, :, i]
        attn = (qi @ ki.swapaxes(-1, -2)) * decay[:, :, i]   # lower incl. diagonal
        v_new = ui - wi @ S
        outs.append((qi * mx.exp(lgi)[..., None]) @ S + attn @ v_new)
        last = lgi[..., -1:]                                   # [B, H, 1]
        S = S * mx.exp(last)[..., None] + (ki * mx.exp(last - lgi)[..., None]).swapaxes(-1, -2) @ v_new
    y = mx.concatenate(outs, axis=2)[:, :, :T]                # [B, H, T, Dv]
    return y.transpose(0, 2, 1, 3).astype(dtype), S.swapaxes(-1, -2)


def patch():
    """Use the chunked form inside mlx_lm's Qwen3.5 / Qwen3-Next layers when training (use_kernel=False)."""
    import importlib
    from mlx_lm.models import gated_delta as gd
    original = gd.gated_delta_update

    def gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, use_kernel=True):
        if use_kernel or mask is not None:
            return original(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel)
        return gated_delta_chunked(q, k, v, _log_g(A_log, a, dt_bias), mx.sigmoid(b), state)

    patched = []
    for name in ('mlx_lm.models.qwen3_5', 'mlx_lm.models.qwen3_next', 'mlx_lm.models.qwen3_5_moe'):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(mod, 'gated_delta_update'):
            mod.gated_delta_update = gated_delta_update
            patched.append(name)
    return patched


def selftest(seed=0, hard=False):
    """Compare with mlx_lm's reference recurrence, outputs and gradients, on the CPU (no GPU use)."""
    from mlx_lm.models.gated_delta import gated_delta_ops
    mx.set_default_device(mx.cpu)
    mx.random.seed(seed)
    B, T, Hk, Hv, Dk, Dv = 2, 150, 2, 4, 16, 8
    q = mx.random.normal((B, T, Hk, Dk)) * Dk ** -1
    k = mx.random.normal((B, T, Hk, Dk)) * Dk ** -0.5
    if hard:  # like real keys: unit norm, strongly correlated; beta near 1 and almost no decay
        k = mx.random.normal((1, 1, Hk, Dk)) * 3 + mx.random.normal((B, T, Hk, Dk)) * 0.3
        k = k / mx.linalg.norm(k, axis=-1, keepdims=True)
    v = mx.random.normal((B, T, Hv, Dv))
    a = mx.random.normal((B, T, Hv)) - (6 if hard else 0)
    b = mx.random.normal((B, T, Hv)) + (4 if hard else 0)
    A_log = mx.random.normal((Hv,)) * 0.5
    dt_bias = mx.random.normal((Hv,)) * 0.5
    s0 = mx.random.normal((B, Hv, Dv, Dk)) * 0.1

    def ref(q, k, v, a, b):
        g = mx.exp(_log_g(A_log, a, dt_bias))
        kk, qq = mx.repeat(k, Hv // Hk, -2), mx.repeat(q, Hv // Hk, -2)
        return gated_delta_ops(qq, kk, v, g, mx.sigmoid(b), s0)

    def new(q, k, v, a, b):
        return gated_delta_chunked(q, k, v, _log_g(A_log, a, dt_bias), mx.sigmoid(b), s0, chunk=32)

    (y1, s1), (y2, s2) = ref(q, k, v, a, b), new(q, k, v, a, b)
    out = {'y_maxdiff': mx.abs(y1 - y2).max().item(), 'state_maxdiff': mx.abs(s1 - s2).max().item(),
           'y_scale': mx.abs(y1).max().item()}
    w = mx.random.normal(y1.shape)

    def loss(f):
        return lambda *xs: ((f(*xs)[0] * w).sum() + f(*xs)[1].sum())
    g1 = mx.grad(loss(ref), argnums=(0, 1, 2, 3, 4))(q, k, v, a, b)
    g2 = mx.grad(loss(new), argnums=(0, 1, 2, 3, 4))(q, k, v, a, b)
    out['grad_maxreldiff'] = max((mx.abs(x - y).max() / (mx.abs(x).max() + 1e-9)).item() for x, y in zip(g1, g2))
    out['ok'] = out['y_maxdiff'] < 1e-3 * max(1, out['y_scale']) and out['state_maxdiff'] < 1e-3 and \
        out['grad_maxreldiff'] < 1e-3
    return out


if __name__ == '__main__':
    import json
    print(json.dumps({'random': selftest(), 'correlated_keys': selftest(hard=True)}, indent=1))
