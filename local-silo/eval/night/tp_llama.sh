#!/bin/bash
# local-silo night 2: llama-server on the ThinkPad's Radeon 680M (Vulkan), tailnet address only.
# --cache-ram 0: on 2026-12-11 the RAM prompt cache grew the server to 3.9 GB and the kernel killed it (VMs share the RAM).
MODEL=${1:-$HOME/e2e-silo/Qwen3.5-4B-Q4_K_M.gguf}; PORT=${2:-8080}
cd ~/e2e-silo/llamavk/llama-b13144
exec ./llama-server -m "$MODEL" --host 100.103.38.123 --port "$PORT" -ngl 99 -c 32768 -np 2 --cache-ram 0 \
  --jinja --chat-template-kwargs '{"enable_thinking":false}' --reasoning-budget 0 --no-webui --metrics
