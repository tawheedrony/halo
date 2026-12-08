#!/bin/bash
# Score one served model on a FirmFix task file (test.jsonl or dev.jsonl) and write metrics next to the samples.
#   embedded_debug/cluster/eval.sh <port> <served name> <tasks.jsonl> <out dir> [extra run_eval args, e.g. --seeds 0]
# Same sampling as every reported run: temperature 0.6, top_p 0.95, 4096 tokens (1536 for T3/T4), seeds 0 1 2.
# Generation and grading run in $EVAL_IMAGE on an internal docker network: the model's C code is compiled and run
# there, and that network reaches the vLLM container but nothing outside the host.
set -euo pipefail
source "$(dirname "$0")/env.sh"
PORT=$1; NAME=$2; TASKS=$(readlink -f "$3"); OUT=$4; shift 4
mkdir -p "$OUT"; OUT=$(readlink -f "$OUT")
SERVER="firmfix-vllm-$PORT"
rm -f "$OUT"/*.report.json
docker network inspect "$EVAL_NET" >/dev/null 2>&1 || docker network create --internal "$EVAL_NET" >/dev/null
docker inspect -f '{{json .NetworkSettings.Networks}}' "$SERVER" | grep -q "\"$EVAL_NET\"" \
  || docker network connect "$EVAL_NET" "$SERVER"
docker run --rm --network "$EVAL_NET" --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$REPO:$REPO:ro" -v "$(dirname "$TASKS"):$(dirname "$TASKS"):ro" -v "$OUT:$OUT" -w "$ED" --entrypoint python3 "$EVAL_IMAGE" \
  eval/run_eval.py --model "$BASE_MODEL" --backend openai --base_url "http://$SERVER:8000/v1" \
  --served_name "$NAME" --data "$TASKS" --seeds 0 1 2 --concurrency 64 --out "$OUT" "$@" 2>&1 | tee "$OUT/run.log" \
  | grep -E "^seed|overall" || true
ls "$OUT"/*.report.json >/dev/null 2>&1 || { echo "run_eval wrote no report; see $OUT/run.log"; exit 1; }
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$REPO:$REPO:ro" -v "$(dirname "$TASKS"):$(dirname "$TASKS"):ro" -v "$OUT:$OUT" -w "$ED" --entrypoint python3 "$EVAL_IMAGE" \
  eval/metrics.py --tasks "$TASKS" --samples "$OUT" --out "$OUT/metrics.json"
