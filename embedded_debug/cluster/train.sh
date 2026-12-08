#!/bin/bash
# LoRA SFT of one experiment on one GPU in the Halo Hopper image, with the recipe pointed at a local dataset.
#   embedded_debug/cluster/train.sh <exp_id> <gpu> <dataset_dir with train.jsonl> [--halo_key=value ...]
# Defaults match the reported runs (2 epochs, gradient_accumulation_steps=2); later overrides win.
# Output: $FIRMFIX_DATA/runs/<exp_id>/{recipe.yaml,train.log,run.json,checkpoints/}
set -euo pipefail
source "$(dirname "$0")/env.sh"
EXP=$1; GPU=$2; DS=$(readlink -f "$3"); shift 3
case "$RECIPE" in *qwen3_5*) echo "Qwen3.5 cannot train on Hopper with this image: its Triton miscompiles the gated" \
  "delta rule backward and fla refuses it. Train it on B200 (FIRMFIX_BASE=qwen3.5 modal_app.py)."; exit 1 ;; esac
[ -f "$DS/train.jsonl" ] || { echo "$DS/train.jsonl not found"; exit 1; }
RUN="$FIRMFIX_DATA/runs/$EXP"
[ -e "$RUN/checkpoints" ] && [ "${FORCE:-0}" != 1 ] && { echo "$RUN/checkpoints exists; FORCE=1 to overwrite"; exit 1; }
mkdir -p "$RUN"
sed "s|- tawheedrony/firmfix-sft@train|- $DS/train.jsonl|" "$REPO/$RECIPE" > "$RUN/recipe.yaml"
grep -q -- "- $DS/train.jsonl" "$RUN/recipe.yaml" || { echo "recipe has no dataset line to rewrite"; exit 1; }
ARGS=(--num_train_epochs=2 --gradient_accumulation_steps=2 "$@")
python3 - "$RUN/run.json" "$EXP" "$GPU" "$DS" "$BASE_MODEL" "$RECIPE" "$HALO_IMAGE" "$(git -C "$REPO" rev-parse HEAD)" "${ARGS[@]}" <<'PY'
import hashlib, json, sys, time
out, exp, gpu, ds, base, recipe, image, commit, *args = sys.argv[1:]
sha = hashlib.sha256(open(f"{ds}/train.jsonl", "rb").read()).hexdigest()
json.dump({"experiment_id": exp, "gpu": gpu, "dataset_dir": ds, "dataset_sha256": sha, "base_model": base,
           "recipe": recipe, "image": image, "git_commit": commit, "overrides": args,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, open(out, "w"), indent=1)
PY
echo "training $EXP on GPU $GPU -> $RUN (log: $RUN/train.log)"
docker run --rm --name "firmfix-train-$EXP" --gpus "\"device=$GPU\"" --ipc=host --ulimit memlock=-1 \
  --ulimit stack=67108864 --shm-size=32g --entrypoint bash \
  -e HF_HOME="$HF_HOME" -e HF_DATASETS_CACHE="$HF_HOME/datasets" -e TMPDIR="$FIRMFIX_DATA/tmp" \
  -e HALO_DATA_ROOT="$FIRMFIX_DATA" -e HALO_IN_CONTAINER=1 -e PYTHONPATH=/workspace \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$FIRMFIX_DATA:$FIRMFIX_DATA" -v "$DS:$DS:ro" -v "$RUN/recipe.yaml:/workspace/firmfix-recipe.yaml:ro" \
  -w /workspace "$HALO_IMAGE" \
  -lc "python scripts/training/sft.py /workspace/firmfix-recipe.yaml --output_dir=$RUN/checkpoints --report_to=none \
       ${ARGS[*]}; rc=\$?; chown -R $(id -u):$(id -g) $RUN/checkpoints 2>/dev/null; exit \$rc" \
  > "$RUN/train.log" 2>&1 && rc=0 || rc=$?
python3 - "$RUN" "$rc" <<'PY'
import json, re, sys, time
run, rc = sys.argv[1], int(sys.argv[2])
meta = json.load(open(f"{run}/run.json"))
log = open(f"{run}/train.log", errors="replace").read()
m = re.findall(r"'train_runtime': '?([\d.]+)", log)
meta.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), exit_code=rc,
            train_runtime_s=float(m[-1]) if m else None)
json.dump(meta, open(f"{run}/run.json", "w"), indent=1)
PY
echo "$EXP finished with exit code $rc"; exit $rc
