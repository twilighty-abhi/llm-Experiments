"""Token lengths of the SFT data under the real Qwen3.5 chat template (run with the MLX venv's python).

    ~/dev/rapidmlx-venv/bin/python train/token_stats.py train/data [--model mlx-community/Qwen3.5-4B-8bit]

Renders each sample exactly as mlx_lm's ChatDataset does (full conversation; the prompt part with the generation
prompt, for --mask-prompt), and prints p50/p95/max of total and trained (assistant) tokens, plus how many samples a
given --max-seq-length would cut. Writes DATA/token_stats.json.
"""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer
from huggingface_hub import snapshot_download


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--model', default='mlx-community/Qwen3.5-4B-8bit')
    ap.add_argument('--max-seq-length', type=int, default=4096)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(snapshot_download(a.model, local_files_only=True))
    out = {}
    for split in ('train', 'valid'):
        f = Path(a.data) / f'{split}.jsonl'
        if not f.exists():
            continue
        tot, trained = [], []
        for line in open(f):
            msgs = json.loads(line)['messages']
            full = tok.apply_chat_template(msgs, tokenize=True, return_dict=False)
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True, return_dict=False)
            full = full['input_ids'] if isinstance(full, dict) else full
            prompt = prompt['input_ids'] if isinstance(prompt, dict) else prompt
            tot.append(len(full))
            trained.append(len(full) - len(prompt))
        if not tot:
            continue
        s, t = sorted(tot), sorted(trained)
        pick = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
        out[split] = {'n': len(s), 'total': {'p50': pick(s, .5), 'p95': pick(s, .95), 'max': s[-1]},
                      'trained': {'p50': pick(t, .5), 'p95': pick(t, .95), 'max': t[-1]},
                      'sum_total_tokens': sum(s), 'sum_trained_tokens': sum(t),
                      f'over_{a.max_seq_length}': sum(x > a.max_seq_length for x in s)}
    if out:
        msgs = json.loads(open(Path(a.data) / 'train.jsonl').readline())['messages']
        out['render_tail'] = tok.apply_chat_template(msgs, tokenize=False)[-300:]
    (Path(a.data) / 'token_stats.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
