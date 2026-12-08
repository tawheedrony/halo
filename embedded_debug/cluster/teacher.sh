#!/bin/bash
# Serve a teacher model with vLLM on one GPU as "teacher" for data generation; waits until it answers.
#   embedded_debug/cluster/teacher.sh <gpu> <port> <hub model id> [extra vllm serve args]
# Image: TEACHER_IMAGE (default $VLLM_IMAGE). Stop: docker rm -f firmfix-teacher-<port>
set -euo pipefail
source "$(dirname "$0")/env.sh"
GPU=$1; PORT=$2; MODEL=$3; shift 3
IMAGE="${TEACHER_IMAGE:-$VLLM_IMAGE}"
docker rm -f "firmfix-teacher-$PORT" >/dev/null 2>&1 || true
docker run -d --name "firmfix-teacher-$PORT" --gpus "\"device=$GPU\"" --ipc=host -p "127.0.0.1:$PORT:8000" \
  -v "$HF_HOME:/root/.cache/huggingface" "$IMAGE" "$MODEL" \
  --served-model-name teacher --max-model-len 32768 --gpu-memory-utilization 0.88 --max-num-seqs 128 \
  --enable-prefix-caching "$@" >/dev/null
for _ in $(seq 1 180); do
  curl -sf "localhost:$PORT/v1/models" >/dev/null && { echo "teacher $MODEL on :$PORT"; exit 0; }
  docker ps -q -f name="firmfix-teacher-$PORT" | grep -q . || { docker logs --tail 40 "firmfix-teacher-$PORT"; exit 1; }
  sleep 10
done
echo "teacher on :$PORT not ready after 30 min"; exit 1
