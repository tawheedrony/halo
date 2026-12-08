#!/bin/bash
# Merge a LoRA adapter into its base model (read from adapter_config.json) in the Halo image, for serving without LoRA.
#   embedded_debug/cluster/merge.sh <run dir, checkpoint dir or adapter dir> <output dir>
set -euo pipefail
source "$(dirname "$0")/env.sh"
dir=$(readlink -f "$1"); OUT=$(readlink -m "$2")
[ -d "$dir/checkpoints" ] && dir="$dir/checkpoints"
last=$(ls -d "$dir"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
[ -n "$last" ] && dir=$last
[ -f "$dir/adapter_config.json" ] || { echo "no adapter_config.json in $dir"; exit 1; }
mkdir -p "$OUT"
docker run --rm --entrypoint bash -e HF_HOME="$HF_HOME" -e HALO_IN_CONTAINER=1 -e PYTHONPATH=/workspace \
  -v "$HF_HOME:$HF_HOME" -v "$dir:$dir:ro" -v "$OUT:$OUT" -w /workspace "$HALO_IMAGE" \
  -lc "python scripts/after_training/merge_peft_adapters.py --adapter_dir $dir --output_dir $OUT; rc=\$?; \
       chown -R $(id -u):$(id -g) $OUT; exit \$rc"
echo "merged $dir -> $OUT"
