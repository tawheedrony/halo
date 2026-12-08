"""Train and evaluate FirmFix on Modal in the public Halo image.

FIRMFIX_BASE picks the base model: qwen3 (default, Qwen3-4B-Instruct-2507 on H100) or qwen3.5 (Qwen3.5-4B in
non-thinking mode on B200, since Hopper's Triton miscompiles its gated delta rule backward).

    modal run embedded_debug/modal_app.py::upload --local-file <train.jsonl> --name <run>
    modal run embedded_debug/modal_app.py::train --name <run> [--max-steps 20]
    modal run embedded_debug/modal_app.py::evaluate --data <test.jsonl> [--adapter-run <run>] [--limit 20]

Training data lives on the `firmfix` Volume, not on the Hub: the recipe in examples/sft/qwen3/ is rewritten to
read /mnt/firmfix/data/<run>/train.jsonl. The image runs the Halo 1.3.0 it ships; FirmFix changes no Halo code.
"""

import json
import os
import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
BASES = {
    "qwen3": {
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "recipe": "examples/sft/qwen3/qwen3-4b-firmfix-lora.yaml",
        "gpu": "H100",
        "image": "hopper-1.3.0",
        "eval_args": [],
    },
    "qwen3.5": {
        "model": "Qwen/Qwen3.5-4B",
        "recipe": "examples/sft/qwen3_5/qwen3.5-4b-firmfix-lora.yaml",
        "gpu": "B200",
        "image": "blackwell-1.3.0",
        "eval_args": ["--no_thinking"],
    },
}
BASE_NAME = os.environ.get("FIRMFIX_BASE", "qwen3")
BASE = BASES[BASE_NAME]
RECIPE = BASE["recipe"]
VOL_ROOT = "/mnt/firmfix"
GPU = BASE["gpu"]

app = modal.App("firmfix")
volume = modal.Volume.from_name("firmfix", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{BASE['image']}")
    .entrypoint([])
    .run_commands("command -v gcc || (apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev)")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOL_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOL_ROOT}/hf/datasets",
            "TMPDIR": f"{VOL_ROOT}/tmp",
            "HALO_DATA_ROOT": VOL_ROOT,
            "HALO_IN_CONTAINER": "1",
            "FIRMFIX_BASE": BASE_NAME,
        }
    )
    .add_local_file(str(REPO / RECIPE), f"/workspace/{RECIPE}")
    .add_local_dir(str(REPO / "embedded_debug"), "/firmfix/embedded_debug", ignore=["**/__pycache__", "**/*.pyc"])
)


def _dirs() -> None:
    for sub in ("hf/datasets", "tmp", "checkpoints", "data", "evals"):
        Path(VOL_ROOT, sub).mkdir(parents=True, exist_ok=True)


@app.function(image=image, volumes={VOL_ROOT: volume}, timeout=600)
def put_file(name: str, filename: str, content: bytes) -> str:
    _dirs()
    dest = Path(VOL_ROOT, "data", name, filename)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    volume.commit()
    return str(dest)


@app.function(image=image, gpu=GPU, volumes={VOL_ROOT: volume}, timeout=8 * 3600)
def train_sft(name: str, max_steps: int = 0, extra: str = "") -> int:
    _dirs()
    data = Path(VOL_ROOT, "data", name, "train.jsonl")
    if not data.exists():
        raise FileNotFoundError(f"{data}: upload it first")
    recipe = Path(f"/workspace/{RECIPE}").read_text()
    recipe = recipe.replace("- taw21/firmfix-sft@train", f"- {data}")
    cfg = Path(VOL_ROOT, "data", name, "recipe.yaml")
    cfg.write_text(recipe)
    out = Path(VOL_ROOT, "checkpoints", name)
    cmd = ["python", "scripts/training/sft.py", str(cfg), f"--output_dir={out}", "--report_to=none"]
    if max_steps:
        cmd += [f"--max_steps={max_steps}", "--eval_strategy=no", f"--save_steps={max_steps}"]
    cmd += [x for x in extra.split() if x]
    print(" ".join(cmd), flush=True)
    log = out.with_suffix(".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        proc = subprocess.Popen(cmd, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
        rc = proc.wait()
    volume.commit()
    return rc


@app.function(image=image, gpu=GPU, volumes={VOL_ROOT: volume}, timeout=6 * 3600)
def run_eval(data_name: str, adapter_run: str = "", seeds: str = "0 1 2", limit: int = 0, extra: str = "") -> dict:
    _dirs()
    data = Path(VOL_ROOT, "data", data_name, "test.jsonl")
    adapter = ""
    if adapter_run:
        ckpts = sorted(
            Path(VOL_ROOT, "checkpoints", adapter_run).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])
        )
        adapter = str(ckpts[-1] if ckpts else Path(VOL_ROOT, "checkpoints", adapter_run))
    # Runs of different seeds may go to separate containers at once, so each seed set gets its own directory.
    suffix = "" if seeds == "0 1 2" else "-s" + seeds.replace(" ", "_")
    base = "base" if BASE_NAME == "qwen3" else f"base-{BASE_NAME}"
    out = Path(VOL_ROOT, "evals", (adapter_run or base) + f"-{data_name}{suffix}")
    cmd = [
        "python",
        "/firmfix/embedded_debug/eval/run_eval.py",
        "--model",
        BASE["model"],
        "--data",
        str(data),
        "--seeds",
        *seeds.split(),
        "--out",
        str(out),
        *BASE["eval_args"],
    ]
    if adapter:
        cmd += ["--adapter", adapter]
    if limit:
        cmd += ["--limit", str(limit)]
    cmd += [x for x in extra.split() if x]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    volume.commit()
    reports = sorted(out.glob("*.report.json"))
    return json.loads(reports[-1].read_text())


@app.local_entrypoint()
def upload(local_file: str, name: str, filename: str = "") -> None:
    p = Path(local_file)
    print(put_file.remote(name, filename or p.name, p.read_bytes()))


@app.local_entrypoint()
def train(name: str, max_steps: int = 0, extra: str = "") -> None:
    rc = train_sft.remote(name, max_steps, extra)
    if rc != 0:
        raise SystemExit(rc)


@app.local_entrypoint()
def evaluate(data_name: str, adapter_run: str = "", seeds: str = "0 1 2", limit: int = 0, extra: str = "") -> None:
    print(json.dumps(run_eval.remote(data_name, adapter_run, seeds, limit, extra), indent=1))
