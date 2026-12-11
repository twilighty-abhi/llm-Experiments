#!/bin/bash
# local-silo night 2: the GLiNER scanner on the ThinkPad CPU, tailnet address only.
MODEL=${1:-knowledgator/gliner-pii-base-v1.0}
cd ~/local-silo && exec ~/e2e-silo/gl/bin/python -m localsilo.scanner_server --host 100.103.38.123 --port 8300 \
  --threads 12 --model "$MODEL"
