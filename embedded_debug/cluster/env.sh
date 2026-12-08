# Shared settings for the FirmFix scripts on a multi-GPU Hopper host. Source it; FIRMFIX_DATA must point at a large
# volume holding the unpacked data bundle (setup.sh) and receiving runs, caches and results.
: "${FIRMFIX_DATA:?set FIRMFIX_DATA to a large data directory, e.g. export FIRMFIX_DATA=/scratch/firmfix}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ED="$REPO/embedded_debug"
HALO_IMAGE="${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"
EVAL_IMAGE="${EVAL_IMAGE:-$HALO_IMAGE}"  # grades model C code: same gcc 13 as every reported number
EVAL_NET=firmfix-eval
export HF_HOME="${HF_HOME:-$FIRMFIX_DATA/hf}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
RECIPE="${RECIPE:-examples/sft/qwen3/qwen3-4b-firmfix-lora.yaml}"
EMBEDEVAL_COMMIT="b67d20d8dc6efde99d4e40c06580083e53d322ca"  # the revision every reported embedeval number used
# External benchmarks: embedeval is scored; all four are decontamination references (name url commit).
EXTERNAL=(
  "embedeval https://github.com/Ecro/embedeval.git $EMBEDEVAL_COMMIT"
  "EmbedGym https://github.com/functions-lab/EmbedGym.git 8776427cabc6249f7ca7e0b9968ae6467552d852"
  "LLM_4_HW-SW_Interface https://github.com/NOKHAB-Lab/LLM_4_HW-SW_Interface.git 7d14683a0d7a07b7750b08f728c6fb8005493d6e"
  "EmbedAgent https://github.com/icip-cas/EmbedAgent.git 877bae655797d01180b562a673a4dfdaaddbadd6"
)
EXTERNAL_DIRS=("$FIRMFIX_DATA"/ext/{embedeval,EmbedGym,LLM_4_HW-SW_Interface,EmbedAgent}/repo)
# Frozen data (name sha256): the generated datasets, results and adapters, and the dev split built from them.
BUNDLES=(
  "firmfix_data_v1.tgz 258be4783731d850dde953bed8411d39c83859206cf99d54c069be4afbeaf669"
  "firmfix_dev_v1.tgz 5496ed3dda90eeb175b81e059735f9d0ee9524d586a66561fb72f946c80ea15d"
)
mkdir -p "$FIRMFIX_DATA"/{runs,evals,hf,tmp,ext}
