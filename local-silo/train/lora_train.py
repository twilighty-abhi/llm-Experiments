"""Run `mlx_lm lora` with two memory fixes for Qwen3.5-4B on a 16 GB Mac.

    ~/dev/rapidmlx-venv/bin/python train/lora_train.py -c train/lora.yaml [any mlx_lm lora flag, e.g. --iters 5]

Same flags as `python -m mlx_lm lora`. The two patches only change training; generation is untouched.

1. Chunked gated delta rule (qwen35_chunked.py): mlx_lm trains the linear-attention layers with a per-token loop
   that keeps ~6 MB per token per layer for the backward pass (~13 GB per layer at 2.2k tokens).
2. Logits only where the loss is: mlx_lm's default loss builds [tokens x 248k vocab] logits for the whole ~2.2k-token
   sequence (GBs) and then masks all but the ~50 assistant tokens. Here the hidden states of a fixed window of
   LSFT_LOSS_WINDOW positions (default 512) starting at the first assistant token go through the output head.
   Same loss value as mlx_lm's for any sample whose assistant reply fits the window (token_stats.py reports the
   longest; make_sft.py keeps replies short). A longer reply is trained on its first 512 tokens only.

LSFT_NO_WIRED=1 skips mlx_lm's mx.set_wired_limit(max_recommended): needed when another GPU process (llama-server)
is running, or Metal reports "Insufficient Memory". Not needed for an unattended run with nothing else on the GPU.

Measured (4-bit base, LoRA on 16 layers, grad checkpointing, GPU shared with an eval's llama-server): peak memory
3.6 GB at 256 tokens, 4.1 GB at 1024, 5.0 GB at 2048; 27.6 s per 2048-token step while sharing the GPU.
"""
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

import qwen35_chunked  # noqa: E402

WINDOW = int(os.environ.get('LSFT_LOSS_WINDOW', '512'))


def _text_model(model):
    return getattr(model, 'language_model', model)


def window_loss(model, batch, lengths):
    """mlx_lm's default_loss, computed on a window of WINDOW positions from the first trained target."""
    inputs, targets = batch[:, :-1], batch[:, 1:]
    tm = _text_model(model)
    h = tm.model(inputs)                                         # [B, T, H] final-norm hidden states
    T = inputs.shape[1]
    start = mx.maximum(lengths[:, 0:1] - 1, 0)                   # position whose next token is the first trained one
    end = lengths[:, 1:] - 1                                     # last trained position (inclusive)
    pos = start + mx.arange(WINDOW)[None, :]                     # [B, W]
    valid = pos <= mx.minimum(end, T - 1)
    pos = mx.minimum(pos, T - 1)
    hs = mx.take_along_axis(h, pos[..., None], axis=1)           # [B, W, H]
    tg = mx.take_along_axis(targets, pos, axis=1)
    if tm.args.tie_word_embeddings:
        logits = tm.model.embed_tokens.as_linear(hs)
    else:
        logits = tm.lm_head(hs)
    ce = nn.losses.cross_entropy(logits, tg) * valid
    ntoks = valid.sum()
    return ce.astype(mx.float32).sum() / ntoks, ntoks


def selftest():
    """window_loss == mlx_lm default_loss on a tiny random model (CPU)."""
    from mlx_lm.models import qwen3_5
    from mlx_lm.tuner.trainer import default_loss
    mx.set_default_device(mx.cpu)
    args = qwen3_5.ModelArgs.from_dict({
        'model_type': 'qwen3_5', 'text_config': {
            'model_type': 'qwen3_5_text', 'hidden_size': 64, 'intermediate_size': 128, 'num_hidden_layers': 4,
            'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 16, 'vocab_size': 300,
            'rms_norm_eps': 1e-6, 'full_attention_interval': 4, 'linear_num_key_heads': 2,
            'linear_num_value_heads': 4, 'linear_key_head_dim': 16, 'linear_value_head_dim': 16,
            'linear_conv_kernel_dim': 4, 'tie_word_embeddings': True, 'max_position_embeddings': 4096,
            'rope_parameters': {'rope_theta': 10000000, 'partial_rotary_factor': 0.25, 'rope_type': 'default'}}})
    model = qwen3_5.Model(args)
    model.train()
    batch = mx.random.randint(0, 300, (2, 90))
    lengths = mx.array([[60, 85], [40, 70]])
    a, na = default_loss(model, batch, lengths)
    b, nb = window_loss(model, batch, lengths)
    return {'default': a.item(), 'window': b.item(), 'ntoks': (na.item(), nb.item()),
            'ok': abs(a.item() - b.item()) < 1e-4 and na.item() == nb.item()}


def main():
    patched = qwen35_chunked.patch()
    print(f'[lora_train] chunked gated delta patched into: {", ".join(patched) or "nothing"}; '
          f'loss window {WINDOW} tokens', flush=True)
    if not patched:
        sys.exit('mlx_lm has no qwen3_5 module to patch')
    if os.environ.get('LSFT_NO_WIRED'):
        mx.set_wired_limit = lambda *a, **k: 0
        print('[lora_train] not wiring GPU memory (LSFT_NO_WIRED)', flush=True)
    from mlx_lm import lora
    from mlx_lm.tuner import trainer
    from mlx_lm.tuner.callbacks import TrainingCallback

    class Watch(TrainingCallback):
        """Logs every loss report as JSON lines (LSFT_LOSS_LOG) and applies the plan's stop rule: if the training
        loss is not falling after the first 25% of iterations (LSFT_STOP_IF_FLAT=1), stop."""

        def __init__(self, iters):
            self.iters, self.train = iters, []
            self.log = os.environ.get('LSFT_LOSS_LOG')
            self.stop_if_flat = os.environ.get('LSFT_STOP_IF_FLAT') == '1'
            self.checked = False

        def _write(self, row):
            if self.log:
                with open(self.log, 'a') as f:
                    f.write(json.dumps(row) + '\n')

        def on_train_loss_report(self, info):
            row = {k: float(v) if hasattr(v, 'item') or isinstance(v, (int, float)) else str(v)
                   for k, v in info.items()}
            self.train.append(row['train_loss'])
            self._write({'kind': 'train', **row})
            if row['train_loss'] != row['train_loss']:  # NaN: the weights are gone, stop now (2026-12-16)
                self._write({'kind': 'stop', 'reason': 'nan'})
                raise SystemExit('[lora_train] STOP: training loss is NaN')
            if self.stop_if_flat and not self.checked and row['iteration'] >= 0.25 * self.iters \
                    and len(self.train) >= 6:
                self.checked = True
                first = sum(self.train[:3]) / 3
                last = sum(self.train[-3:]) / 3
                if not last < 0.8 * first:
                    self._write({'kind': 'stop', 'first': first, 'last': last})
                    raise SystemExit(f'[lora_train] STOP: training loss not falling after 25% of iterations '
                                     f'(first {first:.3f}, now {last:.3f})')

        def on_val_loss_report(self, info):
            self._write({'kind': 'val', **{k: float(v) if hasattr(v, 'item') or isinstance(v, (int, float))
                                           else str(v) for k, v in info.items()}})

    run = lora.run

    def run_with_watch(args, training_callback=None):
        return run(args, training_callback=training_callback or Watch(args.iters))
    lora.run = run_with_watch

    def train(model, *args, **kwargs):
        # layers below the first LoRA layer need no gradients: keep them in eval mode so their linear attention
        # uses mlx_lm's fast Metal kernel instead of the trainable chunked form
        layers = model.layers
        first = next((i for i, l in enumerate(layers) if any(type(m).__name__.startswith('LoRA') for _, m in l.named_modules())), 0)

        def train_mode(mode=True):
            nn.Module.train(model, mode)
            if mode:
                for l in layers[:first]:
                    l.eval()
            return model
        model.train = train_mode
        print(f'[lora_train] layers 0..{first - 1} frozen in eval mode (fast kernel)', flush=True)
        return trainer.train(model, *args, loss=window_loss, **kwargs)
    lora.train = train
    lora.main()


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        import json
        print(json.dumps(selftest(), indent=1))
    else:
        main()
