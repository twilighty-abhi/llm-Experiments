#!/bin/bash
# 4B judge for the e2e privacy test: llama.cpp on the Radeon 680M (Vulkan), reachable only on the tailnet address.
cd ~/e2e-silo/llamavk/llama-b13144
exec ./llama-server -m ~/e2e-silo/Qwen3.5-4B-Q4_K_M.gguf --host 100.103.38.123 --port 8080 -ngl 99 -c 12288 -np 1 --cache-ram 0 \
  --jinja --chat-template-kwargs "{\"enable_thinking\":false}" --reasoning-budget 0 --no-webui --metrics
