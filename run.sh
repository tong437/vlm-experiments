#!/usr/bin/env bash
set -euo pipefail

MODEL="/root/autodl-tmp/.autodl/lyt/models/Qwen3.5-4B"
SAMPLES="data/example_samples.jsonl"
OUTDIR="outputs/run_$(date +%Y%m%d_%H%M%S)"

python -m src.run_experiment \
  --model_name_or_path "$MODEL" \
  --samples_jsonl "$SAMPLES" \
  --output_dir "$OUTDIR" \
  --topk 256 \
  --max_samples 200 \
  --device auto \
  --dtype auto

echo "Done. Results saved to: $OUTDIR"
