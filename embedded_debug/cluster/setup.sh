#!/bin/bash
# Prepare a Hopper host for FirmFix: preflight, images, data bundle, unit tests.
#   export FIRMFIX_DATA=/scratch/firmfix
#   embedded_debug/cluster/setup.sh [--from-modal | --from-dir <dir with the bundles> | --from-rsync <user@host:dir>]
set -euo pipefail
source "$(dirname "$0")/env.sh"

echo "== preflight"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
df -h "$FIRMFIX_DATA" | tail -1
free -g | sed -n 2p
command -v gcc >/dev/null || { echo "gcc is required on the host: the grader compiles and runs C"; exit 1; }
python3 -c 'import sys; assert sys.version_info >= (3, 10), sys.version' || { echo "python >= 3.10 required"; exit 1; }
for img in "$HALO_IMAGE" "$VLLM_IMAGE" ; do docker image inspect "$img" >/dev/null 2>&1 || docker pull "$img"; done
docker run --rm --gpus all --entrypoint nvidia-smi "$HALO_IMAGE" -L

echo "== data bundles"
for b in "${BUNDLES[@]}"; do
  read -r name sha <<< "$b"; B="$FIRMFIX_DATA/$name"
  case "${1:-}" in
    --from-modal) modal volume get firmfix "bundle/$name" "$B" --force ;;
    --from-dir) cp "$2/$name" "$B" ;;
    --from-rsync) rsync -P "$2/$name" "$B" ;;
    "") [ -f "$B" ] || { echo "no bundle at $B; pass --from-modal, --from-dir or --from-rsync"; exit 1; } ;;
  esac
  echo "$sha  $B" | sha256sum -c -
  tar xzf "$B" -C "$FIRMFIX_DATA" --skip-old-files
done
ls "$FIRMFIX_DATA"

echo "== external benchmarks"
for e in "${EXTERNAL[@]}"; do
  read -r name url commit <<< "$e"; R="$FIRMFIX_DATA/ext/$name/repo"
  [ -d "$R/.git" ] || git clone -q "$url" "$R"
  git -C "$R" fetch -q origin && git -C "$R" checkout -q "$commit" && echo "$name at ${commit:0:12}"
done

echo "== unit tests"
(cd "$ED" && python3 -m unittest discover -s tests -t . 2>&1 | tail -3)
echo "setup done"
