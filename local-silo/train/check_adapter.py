"""Quick check of a trained adapter before the (slow) GGUF export: greedy-generate a few validation samples with MLX.

    ~/dev/rapidmlx-venv/bin/python train/check_adapter.py --data train/data --adapter train/adapters/lsft-4b -n 12

Uses the same prompt rendering as llama-server with enable_thinking=false. No JSON grammar here, so "parses" is
stricter than the real serving path. Reports: parses as JSON, exact match with the reference reply, and for plan
samples, whether the action names and tables match. Also runs the base model (--compare-base) for a before/after.
"""
import argparse
import json
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler


def summary(reply):
    try:
        r = json.loads(reply)
    except ValueError:
        return None
    if 'actions' in r:
        return ('actions', tuple((a.get('do'), a.get('table') or a.get('file')) for a in r['actions']))
    return (next(iter(r), None),)


def run(model_id, adapter, rows):
    model, tok = load(model_id, adapter_path=adapter)
    out = {'n': 0, 'parses': 0, 'exact': 0, 'same_shape': 0, 'examples': []}
    for r in rows:
        msgs = r['messages']
        prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False,
                                         enable_thinking=False)
        text = generate(model, tok, prompt, max_tokens=400, sampler=make_sampler(temp=0.0), verbose=False).strip()
        want = msgs[-1]['content']
        out['n'] += 1
        out['parses'] += summary(text) is not None
        out['exact'] += text == want
        out['same_shape'] += summary(text) is not None and summary(text) == summary(want)
        if len(out['examples']) < 4:
            out['examples'].append({'want': want[:300], 'got': text[:300]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='train/data')
    ap.add_argument('--adapter', default='train/adapters/lsft-4b')
    ap.add_argument('--model', default=None, help='default: the model in the adapter config')
    ap.add_argument('-n', type=int, default=12)
    ap.add_argument('--compare-base', action='store_true')
    a = ap.parse_args()
    cfg = json.loads((Path(a.adapter) / 'adapter_config.json').read_text())
    model_id = a.model or cfg['model']
    rows = [json.loads(line) for line in open(Path(a.data) / 'valid.jsonl')][:a.n]
    res = {'adapter': run(model_id, a.adapter, rows)}
    if a.compare_base:
        res['base'] = run(model_id, None, rows)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    (Path(a.adapter) / 'check_adapter.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
