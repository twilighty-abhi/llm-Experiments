"""Merge an mlx_lm LoRA adapter into the ORIGINAL Hugging Face bf16 weights of Qwen3.5-4B (CPU, torch).

    train/.venv-convert/bin/python train/merge_lora_hf.py --base ~/dev/e2e-llamacpp/hf/Qwen3.5-4B \
        --adapter train/adapters/lsft-4b --out ~/dev/e2e-llamacpp/hf/Qwen3.5-4B-lsft

Why not `mlx_lm fuse --dequantize`: mlx_lm stores Qwen3.5 in its own sanitized layout (RMSNorm weights already +1,
conv1d axes moved, vision tower and MTP dropped), and the fused base would be the de-quantized 4/8-bit weights.
llama.cpp's convert_hf_to_gguf.py expects raw HF tensors (it adds the +1 itself), so converting a fused MLX model would
double-shift every norm. Merging the low-rank delta into the untouched HF tensors avoids both problems.

mlx_lm LoRALinear:  y = x W^T + scale * (x @ lora_a) @ lora_b,   lora_a [in, r], lora_b [r, out]
so in HF layout (W [out, in]):  W' = W + scale * (lora_a @ lora_b)^T
Adapter key  language_model.model.layers.N.<mod>.lora_a  ->  HF key  model.language_model.layers.N.<mod>.weight
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def hf_key(prefix):
    for old, new in (('language_model.model.', 'model.language_model.'), ('model.', 'model.language_model.')):
        if prefix.startswith(old):
            return new + prefix[len(old):] + '.weight'
    raise ValueError(f'unexpected adapter key {prefix}')


def load_adapter(adapter_dir):
    cfg = json.loads((Path(adapter_dir) / 'adapter_config.json').read_text())
    if cfg.get('fine_tune_type', 'lora') != 'lora':
        raise SystemExit(f'only plain LoRA adapters are supported, not {cfg.get("fine_tune_type")}')
    scale = float(cfg['lora_parameters']['scale'])
    w = load_file(str(Path(adapter_dir) / 'adapters.safetensors'))
    pairs = {}
    for k, v in w.items():
        prefix, part = k.rsplit('.', 1)
        pairs.setdefault(prefix, {})[part] = v
    deltas = {}
    for prefix, p in pairs.items():
        if set(p) != {'lora_a', 'lora_b'}:
            raise SystemExit(f'{prefix}: expected lora_a and lora_b, got {sorted(p)}')
        deltas[hf_key(prefix)] = (p['lora_a'], p['lora_b'])
    return deltas, scale, cfg


def merge(base, adapter, out, allow_missing=False):
    base, out = Path(base), Path(out)
    deltas, scale, cfg = load_adapter(adapter)
    out.mkdir(parents=True, exist_ok=True)
    idx = base / 'model.safetensors.index.json'
    shards = sorted(set(json.loads(idx.read_text())['weight_map'].values())) if idx.exists() else ['model.safetensors']
    used, report = set(), []
    for shard in shards:
        t = load_file(str(base / shard))
        for k in list(t):
            if k not in deltas:
                continue
            a, b = deltas[k]
            W = t[k]
            d = (a.float() @ b.float()).T * scale                   # [out, in]
            if d.shape != W.shape:
                raise SystemExit(f'{k}: delta {tuple(d.shape)} != weight {tuple(W.shape)}')
            merged = (W.float() + d).to(W.dtype)
            report.append({'key': k, 'w_absmax': W.float().abs().max().item(), 'delta_absmax': d.abs().max().item(),
                           'delta_rel_fro': (d.norm() / W.float().norm()).item()})
            t[k] = merged.contiguous()
            used.add(k)
        save_file(t, str(out / shard), metadata={'format': 'pt'})
        print(f'{shard}: {sum(1 for r in report if r["key"] in t)} tensors merged', flush=True)
    missing = sorted(set(deltas) - used)
    if missing and not allow_missing:
        raise SystemExit(f'{len(missing)} adapter tensors had no base weight, e.g. {missing[:3]}')
    for f in base.iterdir():                                         # config, tokenizer, chat template, index
        if f.is_file() and not f.name.endswith('.safetensors') and not f.name.startswith('.'):
            shutil.copy2(f, out / f.name)
    rel = sorted(r['delta_rel_fro'] for r in report)
    summary = {'merged': len(used), 'adapter_tensors': len(deltas), 'missing': missing, 'scale': scale,
               'rank': cfg['lora_parameters'].get('rank'), 'adapter_base_model': cfg.get('model'),
               'delta_rel_fro_median': rel[len(rel) // 2] if rel else None, 'delta_rel_fro_max': rel[-1] if rel else None}
    (out / 'lsft_merge.json').write_text(json.dumps({'summary': summary, 'tensors': report}, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


def selftest(tmp):
    """Tiny fake base + adapter: the merged weight must reproduce LoRALinear's output."""
    tmp = Path(tmp)
    (tmp / 'base').mkdir(parents=True, exist_ok=True)
    (tmp / 'adapter').mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    W = torch.randn(48, 32).to(torch.bfloat16)
    a, b, scale = torch.randn(32, 4) * 0.1, torch.randn(4, 48) * 0.1, 2.0
    save_file({'model.language_model.layers.0.mlp.up_proj.weight': W,
               'model.language_model.norm.weight': torch.ones(32)}, str(tmp / 'base' / 'model.safetensors'))
    (tmp / 'base' / 'config.json').write_text('{}')
    save_file({'language_model.model.layers.0.mlp.up_proj.lora_a': a,
               'language_model.model.layers.0.mlp.up_proj.lora_b': b}, str(tmp / 'adapter' / 'adapters.safetensors'))
    (tmp / 'adapter' / 'adapter_config.json').write_text(json.dumps(
        {'fine_tune_type': 'lora', 'lora_parameters': {'rank': 4, 'scale': scale}}))
    merge(tmp / 'base', tmp / 'adapter', tmp / 'out')
    W2 = load_file(str(tmp / 'out' / 'model.safetensors'))['model.language_model.layers.0.mlp.up_proj.weight']
    x = torch.randn(5, 32)
    want = x @ W.float().T + scale * (x @ a) @ b                      # what mlx_lm's LoRALinear computes
    got = x @ W2.float().T
    err = ((want - got).abs().max() / want.abs().max()).item()
    return {'rel_err': err, 'ok': err < 1e-2}                         # bf16 rounding of the merged weight


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base')
    ap.add_argument('--adapter')
    ap.add_argument('--out')
    ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--selftest', metavar='TMPDIR')
    a = ap.parse_args()
    if a.selftest:
        print(json.dumps(selftest(a.selftest), indent=1))
    else:
        merge(a.base, a.adapter, a.out, a.allow_missing)
