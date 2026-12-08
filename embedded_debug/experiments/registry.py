"""Append-only JSONL registry of FirmFix experiments (training setup plus eval results) and its CSV export.

    python embedded_debug/experiments/registry.py add --json record.json | add --experiment-id X --learning-rate ...
    python embedded_debug/experiments/registry.py record --experiment-id E03-dev --run <run> --eval <dir> --split dev
    python embedded_debug/experiments/registry.py list | csv | backfill --data-root <data dir>
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.manifest import get_git_revision, sha256_file  # noqa: E402
from eval.run_eval import TASK_TYPES  # noqa: E402

FIELDS = ("experiment_id", "timestamp", "base_model", "model_revision", "dataset_version", "dataset_checksum",
          "training_recipe", "git_commit", "learning_rate", "lora_rank", "lora_alpha", "gradient_accumulation",
          "epochs", "supervised_tokens", "optimizer_steps", "gpu_type", "training_duration_s",
          "evaluation_configuration", "evaluation_results", "checkpoint_path", "notes", "status")
FLOAT_FIELDS = ("learning_rate", "epochs", "training_duration_s")
INT_FIELDS = ("lora_rank", "lora_alpha", "gradient_accumulation", "supervised_tokens", "optimizer_steps")
JSON_FIELDS = ("training_recipe", "evaluation_configuration", "evaluation_results")
REGISTRY_DIR = Path(__file__).resolve().parent
REPO_ROOT = REGISTRY_DIR.parents[1]
RECIPE = "examples/sft/qwen3/qwen3-4b-firmfix-lora.yaml"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# Runs evaluated on Modal; the first is the untuned base model. Reports of base and ds_v1 are the regraded ones.
BACKFILL_RUNS = (
    {"experiment_id": "qwen3-4b-instruct-2507-base", "run": None,
     "report": "results/ds_v1/base-ds_v1.regraded.report.json", "eval_logs": "modal_ds_v1_base.log"},
    {"experiment_id": "ds_v1", "run": "ds_v1",
     "report": "results/ds_v1/ds_v1-ds_v1.regraded.report.json", "eval_logs": "modal_ds_v1_sft*.log"},
    *({"experiment_id": r, "run": r, "report": f"results/{r}/{r}.report.json", "eval_logs": f"modal_{r}_sft*.log"}
      for r in ("ds_v1_t2", "ds_v1_t2s", "ds_v1_t2s2", "ds_v1_t2s3", "ds_v1_t2s4", "ds_v1_t2s5")),
)
TRAIN_COMMAND = re.compile(r"^python scripts/training/sft\.py .*$", re.M)
EVAL_COMMAND = re.compile(r"^python \S*run_eval\.py .*$", re.M)
OVERRIDE = re.compile(r"--(\w+)=(\S+)")
CHECKPOINT = re.compile(r"/checkpoints/[\w.-]+/checkpoint-(\d+)")
SNAPSHOT = re.compile(r"/snapshots/([0-9a-f]{40})/")
LOGGED_LR = re.compile(r"'learning_rate': '([^']+)'")
RECIPE_SCALAR = re.compile(r"^(\w+):\s*([^#\s][^#]*?)\s*(?:#.*)?$")


def load_records(path: Path) -> list[dict]:
    """All records of a registry file; [] when it does not exist yet."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_record(fields: dict) -> dict:
    """A record with every FIELDS key (absent ones None). Raises on an unknown key or a missing experiment_id."""
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise ValueError(f"unknown registry fields {sorted(unknown)}; allowed: {FIELDS}")
    if not fields.get("experiment_id"):
        raise ValueError("a registry record needs an experiment_id")
    return {f: fields.get(f) for f in FIELDS}


def append_record(path: Path, record: dict, replace: bool = False) -> None:
    """Append `record`; an existing experiment_id raises unless `replace`, which rewrites that record in place."""
    record = build_record(record)
    records = load_records(path)
    ids = [r["experiment_id"] for r in records]
    if record["experiment_id"] in ids:
        if not replace:
            raise ValueError(f"experiment_id {record['experiment_id']!r} is already registered; pass --replace")
        records[ids.index(record["experiment_id"])] = record
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def build_csv_row(record: dict) -> dict:
    """One flat CSV row: evaluation_results is spread into per-type and macro columns, other nested fields to JSON."""
    row = {f: json.dumps(v) if isinstance(v, (dict, list)) else v for f, v in record.items()
           if f != "evaluation_results"}
    results = record.get("evaluation_results") or {}
    macro = results.get("macro") or {}
    row["macro_mean"], row["macro_std"] = macro.get("mean"), macro.get("std")
    for t in TASK_TYPES:
        cell = (results.get("per_type") or {}).get(t) or {}
        row[f"{t}_mean"], row[f"{t}_std"], row[f"{t}_n"] = cell.get("mean"), cell.get("std"), cell.get("n")
    row["eval_n_tasks"] = results.get("n_tasks")
    return row


def write_csv(records: list[dict], path: Path) -> None:
    """Write every record as one CSV row (columns from build_csv_row)."""
    rows = [build_csv_row(r) for r in records]
    columns = list(rows[0]) if rows else [f for f in FIELDS if f != "evaluation_results"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def load_recipe_scalars(path: Path) -> dict:
    """Top-level scalar keys of a YAML recipe (lists and mappings skipped), numbers parsed."""
    out = {}
    for line in path.read_text().splitlines():
        m = RECIPE_SCALAR.match(line)
        if not m:
            continue
        value = m.group(2).strip("'\"")
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except ValueError:
                continue
        out[m.group(1)] = value
    return out


def find_logged_report(log_text: str) -> dict | None:
    """The first JSON report run_eval printed into a log, or None."""
    start = log_text.find("\n{\n")
    if start < 0:
        return None
    return json.JSONDecoder().raw_decode(log_text[start + 1:])[0]


def _last_commit(repo: Path, rel: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H", "--", rel], check=True,
                          capture_output=True, text=True).stdout.strip()


def build_eval_fields(data_root: Path, spec: dict, notes: list[str]) -> dict:
    """Eval-side fields of one BACKFILL_RUNS entry from its report and eval logs; appends provenance to `notes`."""
    report_path = data_root / spec["report"]
    report = json.loads(report_path.read_text())
    logs = sorted(data_root.glob(spec["eval_logs"]))
    if not logs:
        raise FileNotFoundError(f"no eval log matches {data_root / spec['eval_logs']}")
    texts = [p.read_text() for p in logs]
    commands = [m.group(0) for t in texts for m in EVAL_COMMAND.finditer(t)]
    ckpts = sorted({int(n) for t in texts for n in CHECKPOINT.findall(t)})
    if len(ckpts) > 1:
        raise ValueError(f"eval logs of {spec['experiment_id']} name several checkpoints {ckpts}")
    sampling = report.get("sampling")
    if sampling is None:
        logged = find_logged_report(texts[0])
        sampling = logged.get("sampling") if logged else None
        notes.append("sampling settings taken from the report run_eval printed in the eval log" if sampling
                     else "sampling settings not found in report or eval log")
    if "regraded_from" in report:
        notes.append(f"evaluation results are the regraded report ({report_path.name}), the original samples "
                     "re-scored with the current grader")
    data_args = sorted({m.group(1) for c in commands for m in re.finditer(r"--data \S*/data/([\w.-]+)/test\.jsonl", c)})
    test_files = {d: sha256_file(data_root / d / "test.jsonl") for d in data_args
                  if (data_root / d / "test.jsonl").is_file()}
    if len(test_files) != len(data_args):
        notes.append("test file of the eval command not found locally; its checksum is missing")
    per_type = report["per_type"]
    adapter = next((m.group(0) for c in commands for m in re.finditer(r"/mnt/\S+/checkpoint-\d+", c)), None)
    return {
        "evaluation_configuration": {"commands": commands, "eval_logs": [p.name for p in logs],
                                     "report": str(report_path), "seeds": report.get("seeds"),
                                     "sampling": sampling, "test_data_sha256": test_files},
        "evaluation_results": {"per_type": per_type, "macro": report["overall"], "seeds": report.get("seeds"),
                               "n_tasks": report.get("n_tasks", sum(v["n"] for v in per_type.values()))},
        "checkpoint_path": adapter,
        "optimizer_steps": ckpts[0] if ckpts else None,
        "base_model": report["model"],
    }


def build_training_fields(data_root: Path, run: str, recipe: dict, notes: list[str]) -> dict:
    """Training-side fields of a run from modal_<run>_train.log, its dataset and the recipe scalars (command-line
    overrides win); appends provenance to `notes`."""
    log = (data_root / f"modal_{run}_train.log").read_text()
    command = TRAIN_COMMAND.search(log)
    if command is None:
        raise ValueError(f"modal_{run}_train.log holds no sft.py command line")
    overrides = dict(OVERRIDE.findall(command.group(0)))
    summary = re.search(r"\{'train_runtime'.*?\}", log)
    final = json.loads(summary.group(0).replace("'", '"')) if summary else {}
    if not final:
        notes.append("train_runtime line not found in the train log; duration and supervised tokens are null")
    snapshot = SNAPSHOT.search(log)
    if snapshot is None:
        notes.append("base-model snapshot revision not found in the train log")
    lr = float(overrides.get("learning_rate", recipe["learning_rate"]))
    logged_lr = [float(x) for x in LOGGED_LR.findall(log)]
    if logged_lr and abs(max(logged_lr) - lr) > 0.02 * lr:
        notes.append(f"peak logged learning rate {max(logged_lr)} differs from the configured {lr}")
    saved = CHECKPOINT.findall(log)
    train_ds = data_root / run / "train.jsonl"
    if not train_ds.is_file():
        notes.append(f"{train_ds} not found; dataset_checksum is null")
    return {
        "model_revision": snapshot.group(1) if snapshot else None,
        "dataset_version": run,
        "dataset_checksum": sha256_file(train_ds) if train_ds.is_file() else None,
        "training_command": command.group(0),
        "overrides": overrides,
        "learning_rate": lr,
        "lora_rank": int(overrides.get("lora_r", recipe["lora_r"])),
        "lora_alpha": int(overrides.get("lora_alpha", recipe["lora_alpha"])),
        "gradient_accumulation": int(overrides.get("gradient_accumulation_steps",
                                                   recipe["gradient_accumulation_steps"])),
        "epochs": float(overrides.get("num_train_epochs", recipe["num_train_epochs"])),
        "supervised_tokens": final.get("num_unmasked_output_tokens_seen"),
        "training_duration_s": float(final["train_runtime"]) if final else None,
        "last_saved_step": int(saved[-1]) if saved else None,
        "logged_steps": len(logged_lr),
    }


def build_backfill_records(data_root: Path, recipe_path: Path, repo: Path, gpu_type: str,
                           runs: tuple[dict, ...] = BACKFILL_RUNS) -> list[dict]:
    """Records for `runs`, parsed from the reports, Modal logs and datasets under `data_root` and the recipe;
    a value no file holds is None and the record's notes say so."""
    recipe = load_recipe_scalars(recipe_path)
    rel = recipe_path.resolve().relative_to(repo.resolve()).as_posix()
    recipe_commit = _last_commit(repo, rel)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    records = []
    for spec in runs:
        notes = [f"backfilled from Modal runs; gpu_type {gpu_type!r} is the GPU given to backfill, not read from "
                 "the logs; git_commit is null because the logs do not record the repo revision"]
        ev = build_eval_fields(data_root, spec, notes)
        fields = {"experiment_id": spec["experiment_id"], "timestamp": stamp, "base_model": ev["base_model"],
                  "gpu_type": gpu_type, "git_commit": None, "status": "completed",
                  "evaluation_configuration": ev["evaluation_configuration"],
                  "evaluation_results": ev["evaluation_results"], "checkpoint_path": ev["checkpoint_path"]}
        if spec["run"] is None:
            notes.append("untuned base model: no training fields; model_revision is null because the eval log does "
                         "not record the snapshot; gpu_type is the evaluation GPU")
            fields.update(optimizer_steps=None)
        else:
            tr = build_training_fields(data_root, spec["run"], recipe, notes)
            if tr["last_saved_step"] != ev["optimizer_steps"]:
                notes.append(f"evaluated checkpoint step {ev['optimizer_steps']} differs from the last saved step "
                             f"{tr['last_saved_step']}")
            if recipe.get("logging_steps") == 1 and tr["logged_steps"] != ev["optimizer_steps"]:
                notes.append(f"{tr['logged_steps']} optimizer steps logged vs checkpoint step {ev['optimizer_steps']}")
            fields.update(
                {k: tr[k] for k in ("model_revision", "dataset_version", "dataset_checksum", "learning_rate",
                                    "lora_rank", "lora_alpha", "gradient_accumulation", "epochs",
                                    "supervised_tokens", "training_duration_s")},
                optimizer_steps=ev["optimizer_steps"],
                training_recipe={"path": rel, "recipe_commit": recipe_commit, "command": tr["training_command"],
                                 "overrides": tr["overrides"]})
            notes.append("supervised_tokens = num_unmasked_output_tokens_seen over the run; optimizer_steps = the "
                         "evaluated checkpoint's step; lr and LoRA rank/alpha from the recipe, GA and epochs from "
                         "the command-line overrides")
        fields["notes"] = "; ".join(notes)
        records.append(build_record(fields))
    return records


def build_cluster_record(experiment_id: str, run_dir: Path | None, eval_dir: Path, split: str, gpu_type: str,
                         repo: Path = REPO_ROOT) -> dict:
    """A record for a run of the cluster scripts: training fields from run_dir (run.json, recipe.yaml, train.log)
    when given, evaluation fields from eval_dir (run_eval's report and metrics.json). Raises on a missing report or
    a failed training run."""
    reports = sorted(eval_dir.glob("*.report.json"))
    if len(reports) != 1:
        raise FileNotFoundError(f"expected one *.report.json in {eval_dir}, found {len(reports)}")
    report = json.loads(reports[0].read_text())
    metrics_path = eval_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    data = Path(report["data"])
    notes = [f"evaluated on the {split} split"]
    fields = {
        "experiment_id": experiment_id, "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_model": report["model"], "gpu_type": gpu_type, "git_commit": get_git_revision(repo),
        "status": "completed",
        "evaluation_configuration": {"report": str(reports[0]), "split": split, "seeds": report.get("seeds"),
                                     "git_commit": get_git_revision(repo),
                                     "sampling": report.get("sampling"),
                                     "test_data_sha256": sha256_file(data) if data.is_file() else None},
        "evaluation_results": {"per_type": report["per_type"], "macro": report["overall"],
                               "macro_t1_t4": metrics.get("macro_t1_t4"),
                               "sample_weighted": metrics.get("sample_weighted"),
                               "seeds": report.get("seeds"), "split": split,
                               "n_tasks": report.get("n_tasks")},
    }
    if not metrics:
        notes.append("metrics.json missing: no T1-T4 macro or sample-weighted score")
    if run_dir is not None:
        run = json.loads((run_dir / "run.json").read_text())
        if run.get("exit_code") != 0:
            raise ValueError(f"{run_dir} did not finish cleanly (exit_code {run.get('exit_code')})")
        recipe = load_recipe_scalars(run_dir / "recipe.yaml")
        overrides = dict(OVERRIDE.findall(" ".join(run["overrides"])))
        log = (run_dir / "train.log").read_text(errors="replace")
        summary = re.search(r"\{'train_runtime'.*?\}", log)
        final = json.loads(summary.group(0).replace("'", '"')) if summary else {}
        snapshot = SNAPSHOT.search(log)
        steps = sorted(int(d.name.split("-")[1]) for d in (run_dir / "checkpoints").glob("checkpoint-*"))
        fields.update(
            model_revision=snapshot.group(1) if snapshot else None,
            dataset_version=Path(run["dataset_dir"]).name, dataset_checksum=run["dataset_sha256"],
            git_commit=run["git_commit"],
            training_recipe={"path": run["recipe"], "image": run["image"], "overrides": overrides},
            learning_rate=float(overrides.get("learning_rate", recipe["learning_rate"])),
            lora_rank=int(overrides.get("lora_r", recipe["lora_r"])),
            lora_alpha=int(overrides.get("lora_alpha", recipe["lora_alpha"])),
            gradient_accumulation=int(overrides.get("gradient_accumulation_steps",
                                                    recipe["gradient_accumulation_steps"])),
            epochs=float(overrides.get("num_train_epochs", recipe["num_train_epochs"])),
            supervised_tokens=final.get("num_unmasked_output_tokens_seen"),
            optimizer_steps=steps[-1] if steps else None,
            training_duration_s=run.get("train_runtime_s"),
            checkpoint_path=str(run_dir / "checkpoints" / f"checkpoint-{steps[-1]}") if steps else None)
        if not final:
            notes.append("train_runtime line not found in train.log; supervised_tokens is null")
        if run["git_commit"] != fields["evaluation_configuration"]["git_commit"]:
            notes.append("trained and evaluated at different commits")
    else:
        notes.append("untuned base model: no training fields")
    fields["notes"] = "; ".join(notes)
    return build_record(fields)


def _parse_flag(field: str, value: str):
    if field in FLOAT_FIELDS:
        return float(value)
    if field in INT_FIELDS:
        return int(value)
    if field in JSON_FIELDS:
        return json.loads(value)
    return value


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--registry", type=Path, default=REGISTRY_DIR / "registry.jsonl")
    sub = ap.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="append one record (from --json or field flags)")
    add.add_argument("--json", type=Path, default=None, help="a JSON file holding the record")
    add.add_argument("--replace", action="store_true", help="overwrite a record with the same experiment_id")
    for f in FIELDS:
        add.add_argument("--" + f.replace("_", "-"), dest=f, default=None,
                         help="JSON" if f in JSON_FIELDS else None)
    sub.add_parser("list", help="print one line per record")
    out_csv = sub.add_parser("csv", help="export the registry to CSV")
    out_csv.add_argument("--out", type=Path, default=REGISTRY_DIR / "results.csv")
    rec = sub.add_parser("record", help="register a cluster run from its run dir and eval dir")
    rec.add_argument("--experiment-id", required=True, help="unique id, e.g. E03-dev or E03-test")
    rec.add_argument("--run", type=Path, default=None, help="$FIRMFIX_DATA/runs/<exp>; omit for an untuned base")
    rec.add_argument("--eval", type=Path, required=True, help="eval.sh output dir")
    rec.add_argument("--split", choices=("dev", "test"), required=True)
    rec.add_argument("--gpu-type", default="H100")
    rec.add_argument("--replace", action="store_true")
    rec.add_argument("--csv", type=Path, default=REGISTRY_DIR / "results.csv")
    back = sub.add_parser("backfill", help="register the Modal runs listed in BACKFILL_RUNS")
    back.add_argument("--data-root", type=Path, required=True, help="directory holding results/, logs and datasets")
    back.add_argument("--recipe", type=Path, default=REPO_ROOT / RECIPE)
    back.add_argument("--gpu-type", default="H100")
    back.add_argument("--replace", action="store_true")
    back.add_argument("--csv", type=Path, default=REGISTRY_DIR / "results.csv")
    args = ap.parse_args()

    if args.command == "add":
        fields = json.loads(args.json.read_text()) if args.json else {}
        fields.update({f: _parse_flag(f, getattr(args, f)) for f in FIELDS if getattr(args, f) is not None})
        fields.setdefault("timestamp", datetime.now(UTC).isoformat(timespec="seconds"))
        fields.setdefault("git_commit", get_git_revision(REPO_ROOT))
        append_record(args.registry, fields, args.replace)
    elif args.command == "list":
        for r in load_records(args.registry):
            macro = (r.get("evaluation_results") or {}).get("macro") or {}
            print(f"{r['experiment_id']:<32} {r.get('dataset_version') or '-':<12} steps={r.get('optimizer_steps')} "
                  f"macro={macro.get('mean')}±{macro.get('std')} {r.get('status')}")
    elif args.command == "csv":
        write_csv(load_records(args.registry), args.out)
    elif args.command == "record":
        append_record(args.registry, build_cluster_record(args.experiment_id, args.run, args.eval, args.split,
                                                          args.gpu_type), args.replace)
        write_csv(load_records(args.registry), args.csv)
    else:
        for record in build_backfill_records(args.data_root, args.recipe, REPO_ROOT, args.gpu_type):
            append_record(args.registry, record, args.replace)
        write_csv(load_records(args.registry), args.csv)


if __name__ == "__main__":
    main()
