#!/bin/bash
cd /Users/banhun/banhun28/lab/metastable-ood
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1
for MODEL in Qwen/Qwen2.5-3B Qwen/Qwen2.5-1.5B; do
  for DS in trivia hotpot medmcqa; do
    echo "=== $(date +%H:%M:%S) extract $MODEL $DS ==="
    uv run python experiments/v2_extract.py --model $MODEL --dataset $DS --n 600
  done
done
echo "=== ALL EXTRACTION DONE $(date +%H:%M:%S) ==="
