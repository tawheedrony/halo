#!/bin/bash
# Serve the base model plus LoRA adapters with vLLM on one GPU; waits until the server answers.
#   embedded_debug/cluster/serve.sh <gpu> <port> <name>=<run dir, checkpoint dir or adapter dir> ...
# The base model is served as "base"; a run dir resolves to its highest checkpoint. Stop: docker rm -f firmfix-vllm-<port>
# BASE_MODEL may be a local directory (a merged model from merge.sh); SERVE_ARGS adds vLLM flags, e.g. for Qwen3.5:
#   SERVE_ARGS='--default-chat-template-kwargs {"enable_thinking":false}'

set -euo pipefail
source "$(dirname "$0")/env.sh"
GPU=$1; PORT=$2; shift 2
MODULES=(); MOUNTS=()
[ -d "$BASE_MODEL" ] && { BASE_MODEL=$(readlink -f "$BASE_MODEL"); MOUNTS+=(-v "$BASE_MODEL:$BASE_MODEL:ro"); }
read -r -a EXTRA <<< "${SERVE_ARGS:-}"
for spec in "$@"; do
  name=${spec%%=*}; dir=$(readlink -f "${spec#*=}")
  [ -d "$dir/checkpoints" ] && dir="$dir/checkpoints"
  last=$(ls -d "$dir"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
  [ -n "$last" ] && dir=$last
  [ -f "$dir/adapter_config.json" ] || { echo "$name: no adapter_config.json in $dir"; exit 1; }
  MODULES+=("$name=$dir"); MOUNTS+=(-v "$dir:$dir:ro"); echo "$name -> $dir"
done
docker rm -f "firmfix-vllm-$PORT" >/dev/null 2>&1 || true
docker run -d --name "firmfix-vllm-$PORT" --gpus "\"device=$GPU\"" --ipc=host -p "127.0.0.1:$PORT:8000" \
  -v "$HF_HOME:/root/.cache/huggingface" "${MOUNTS[@]}" "$VLLM_IMAGE" "$BASE_MODEL" \
  --served-model-name base --max-model-len 16384 --gpu-memory-utilization 0.85 --max-num-seqs 128 \
  ${MODULES:+--enable-lora --max-lora-rank 64 --max-loras ${#MODULES[@]} --lora-modules "${MODULES[@]}"} \
  "${EXTRA[@]}" >/dev/null
for _ in $(seq 1 120); do
  curl -sf "localhost:$PORT/v1/models" >/dev/null && { echo "serving on :$PORT"; exit 0; }
  docker ps -q -f name="firmfix-vllm-$PORT" | grep -q . || { docker logs --tail 40 "firmfix-vllm-$PORT"; exit 1; }
  sleep 10
done
echo "server on :$PORT not ready after 20 min"; exit 1
