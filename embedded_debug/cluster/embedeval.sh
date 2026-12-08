#!/bin/bash
# Run embedeval's bugfix scenario (648 seeded bugs, temperature 0) against a served model, in a throwaway container.
#   embedded_debug/cluster/embedeval.sh <served name> <port> <out name> [embedeval args, default --scenario bugfix]
# EMBEDEVAL_MAX_TOKENS (default 4096) and EMBEDEVAL_WORKERS (default 16) go to embedeval_patch.py; answers are fetched
# in parallel, grading stays sequential and unchanged. Results: $FIRMFIX_DATA/evals/embedeval/<out name>/
set -euo pipefail
source "$(dirname "$0")/env.sh"
NAME=$1; PORT=$2; OUT=$3; shift 3
E="$FIRMFIX_DATA/ext/embedeval/repo"
[ "$(git -C "$E" rev-parse HEAD)" = "$EMBEDEVAL_COMMIT" ] || { echo "embedeval at $E is not $EMBEDEVAL_COMMIT; run setup.sh"; exit 1; }
mkdir -p "$FIRMFIX_DATA/evals/embedeval"
docker run --rm --network host --entrypoint bash \
  -v "$E:/src:ro" -v "$FIRMFIX_DATA/evals/embedeval:/out" -v "$(dirname "$0")/embedeval_patch.py:/tools/patch.py:ro" \
  -e HOSTED_VLLM_API_BASE="http://${EMBEDEVAL_HOST:-localhost}:$PORT/v1" -e HOSTED_VLLM_API_KEY=local \
  -e EMBEDEVAL_MAX_TOKENS="${EMBEDEVAL_MAX_TOKENS:-4096}" -e EMBEDEVAL_WORKERS="${EMBEDEVAL_WORKERS:-16}" \
  "$VLLM_IMAGE" -c "cp -r /src /work && cd /work && python3 /tools/patch.py && pip install -q -e . 2>&1 | tail -1 &&
    embedeval run --model hosted_vllm/$NAME --cases cases/ --output-dir /out/$OUT ${*:---scenario bugfix} 2>&1 | tail -8;
    chown -R $(id -u):$(id -g) /out/$OUT"
python3 -c "
import json, glob, sys
r = json.load(open(glob.glob('$FIRMFIX_DATA/evals/embedeval/$OUT/hosted_vllm/*-results.json')[0]))
print('$OUT', 'cases', r['overall']['total_cases'], 'pass@1 %.2f' % (100 * r['overall']['best_pass_at_1']))"
