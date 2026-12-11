import time, sys, subprocess, re
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
repo = sys.argv[1]
t=time.time(); model, tok = load(repo); print(f"load {time.time()-t:.1f}s, active {mx.get_active_memory()/1e9:.2f} GB")
msgs=[{"role":"user","content":"Write a 250-word explanation of how UPI payments work in India."}]
p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
for i in range(2):
    last=None
    for r in stream_generate(model, tok, p, max_tokens=300, sampler=make_sampler(temp=0.0)): last=r
    print(f"run{i}: prompt {last.prompt_tokens} tok @ {last.prompt_tps:.0f} tok/s | gen {last.generation_tokens} tok @ {last.generation_tps:.1f} tok/s | peak {last.peak_memory:.2f} GB")
long = "Summarise:\n" + ("Order T-1001 was delivered late and the customer asked for a GST invoice. " * 120)
p2 = tok.apply_chat_template([{"role":"user","content":long}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
for r in stream_generate(model, tok, p2, max_tokens=50, sampler=make_sampler(temp=0.0)): last=r
print(f"long prompt: {last.prompt_tokens} tok @ {last.prompt_tps:.0f} tok/s | peak {last.peak_memory:.2f} GB")
print(subprocess.run(["memory_pressure"],capture_output=True,text=True).stdout.strip().splitlines()[-1], "|", subprocess.run(["sysctl","-n","vm.swapusage"],capture_output=True,text=True).stdout.strip())
