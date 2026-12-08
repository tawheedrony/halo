"""Tests for experiments.registry: append/replace/CSV, recipe and log parsing, and backfill on synthetic logs."""

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.registry import (  # noqa: E402
    FIELDS,
    RECIPE,
    REPO_ROOT,
    append_record,
    build_backfill_records,
    build_cluster_record,
    build_record,
    find_logged_report,
    load_recipe_scalars,
    load_records,
    write_csv,
)

PER_TYPE = {"T1": {"mean": 70.0, "std": 1.0, "n": 2}, "T2": {"mean": 10.0, "std": 0.5, "n": 1},
            "T3": {"mean": 90.0, "std": 0.0, "n": 1}, "T4": {"mean": 60.0, "std": 2.0, "n": 1},
            "T5": {"mean": 0.0, "std": 0.0, "n": 1}}
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "max_new_tokens": 4096}
SNAPSHOT = "cdbee75f17c01a7cc42f958dc650907174af0554"


def _train_log(run: str, saved: list[int], steps: int, with_summary: bool) -> str:
    lines = ["✓ Created objects.",
             f"python scripts/training/sft.py /mnt/firmfix/data/{run}/recipe.yaml --output_dir=/mnt/firmfix/"
             f"checkpoints/{run} --report_to=none --num_train_epochs=3 --gradient_accumulation_steps=4 "
             "--learning_rate=5e-05",
             f"loading configuration file config.json from cache at /mnt/firmfix/hf/hub/models--Qwen--Qwen3-4B-"
             f"Instruct-2507/snapshots/{SNAPSHOT}/config.json"]
    lines += [f"{{'loss': '0.5', 'learning_rate': '{5e-05 * (i + 1) / steps:.4g}', 'epoch': '0.1'}}"
              for i in range(steps)]
    lines += [f"INFO - Saved PEFT adapters to /mnt/firmfix/checkpoints/{run}/checkpoint-{n}" for n in saved]
    if with_summary:
        lines.append("{'train_runtime': '321.5', 'train_samples_per_second': '1.6', 'train_loss': '0.11', "
                     "'parallelism/dp_size': 1, 'num_unmasked_output_tokens_seen': 98765, 'epoch': '3'}")
    return "\n".join(lines) + "\n"


def _eval_log(run: str | None, step: int, report: dict) -> str:
    adapter = f" --adapter /mnt/firmfix/checkpoints/{run}/checkpoint-{step}" if run else ""
    data = run or "ds_base"
    return (f"└── ✓ Created Function run_eval.\npython /firmfix/embedded_debug/eval/run_eval.py --model "
            f"Qwen/Qwen3-4B-Instruct-2507 --data /mnt/firmfix/data/{data}/test.jsonl --seeds 0{adapter}\n"
            "seed 0: {'T1': '70.0'}\n" + json.dumps(report, indent=1) + "\n")


class TestRecords(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "registry.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_append_refuses_duplicate_unless_replace(self):
        append_record(self.path, {"experiment_id": "a", "learning_rate": 1e-4})
        append_record(self.path, {"experiment_id": "b"})
        with self.assertRaises(ValueError):
            append_record(self.path, {"experiment_id": "a"})
        append_record(self.path, {"experiment_id": "a", "learning_rate": 2e-4}, replace=True)
        records = load_records(self.path)
        self.assertEqual([r["experiment_id"] for r in records], ["a", "b"])
        self.assertEqual(records[0]["learning_rate"], 2e-4)
        self.assertEqual(list(records[1]), list(FIELDS))

    def test_record_validation(self):
        with self.assertRaises(ValueError):
            build_record({"experiment_id": "a", "lr": 1})
        with self.assertRaises(ValueError):
            build_record({"learning_rate": 1})

    def test_csv_flattens_results(self):
        append_record(self.path, {"experiment_id": "a", "training_recipe": {"path": "r.yaml"},
                                  "evaluation_results": {"per_type": PER_TYPE, "n_tasks": 6,
                                                         "macro": {"mean": 46.0, "std": 0.3}}})
        out = Path(self.tmp.name) / "results.csv"
        write_csv(load_records(self.path), out)
        with out.open() as f:
            (row,) = list(csv.DictReader(f))
        self.assertEqual((row["macro_mean"], row["macro_std"], row["T4_mean"], row["T5_n"], row["eval_n_tasks"]),
                         ("46.0", "0.3", "60.0", "1", "6"))
        self.assertEqual(json.loads(row["training_recipe"]), {"path": "r.yaml"})
        self.assertNotIn("evaluation_results", row)


class TestParsing(unittest.TestCase):
    def test_recipe_scalars(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "r.yaml"
            p.write_text("# head\nmodel_name_or_path: Qwen/Qwen3-4B\ndataset:\n- x@train\nlora_r: 64\n"
                         "learning_rate: 1.0e-04\nwarmup_steps: 0.05  # a fraction\nuse_peft: true\n")
            self.assertEqual(load_recipe_scalars(p), {"model_name_or_path": "Qwen/Qwen3-4B", "lora_r": 64,
                                                      "learning_rate": 1e-4, "warmup_steps": 0.05,
                                                      "use_peft": "true"})

    def test_logged_report(self):
        report = {"model": "m", "sampling": SAMPLING}
        self.assertEqual(find_logged_report(_eval_log(None, 0, report)), report)
        self.assertIsNone(find_logged_report("no report here\n"))


class TestBackfill(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.root = Path(self.tmp.name)
        base_report = {"model": "Qwen/Qwen3-4B-Instruct-2507", "adapter": None, "n_tasks": 6, "per_type": PER_TYPE,
                       "seeds": [0], "regraded_from": "/elsewhere/base.samples.jsonl",
                       "overall": {"mean": 46.0, "std": 0.0, "definition": "macro"}}
        run_report = {**base_report, "sampling": SAMPLING, "overall": {"mean": 50.0, "std": 0.1}}
        del run_report["regraded_from"], run_report["n_tasks"]
        for name, report in (("base", base_report), ("run_x", run_report), ("run_y", run_report)):
            (root / "results" / name).mkdir(parents=True)
            (root / "results" / name / f"{name}.report.json").write_text(json.dumps(report))
        (root / "modal_base_eval.log").write_text(_eval_log(None, 0, {**base_report, "sampling": SAMPLING}))
        for run in ("run_x", "run_y", "ds_base"):
            (root / run).mkdir()
            (root / run / "train.jsonl").write_text(f'{{"task_id": "{run}/fix0"}}\n')
            (root / run / "test.jsonl").write_text('{"task_id": "t/fix0"}\n')
        (root / "modal_run_x_train.log").write_text(_train_log("run_x", [10, 12], 12, True))
        (root / "modal_run_x_sft_s0.log").write_text(_eval_log("run_x", 12, run_report))
        (root / "modal_run_y_train.log").write_text(_train_log("run_y", [10], 10, False))
        (root / "modal_run_y_sft_s0.log").write_text(_eval_log("run_y", 12, run_report))
        self.runs = (
            {"experiment_id": "base", "run": None, "report": "results/base/base.report.json",
             "eval_logs": "modal_base_eval.log"},
            {"experiment_id": "run_x", "run": "run_x", "report": "results/run_x/run_x.report.json",
             "eval_logs": "modal_run_x_sft*.log"},
            {"experiment_id": "run_y", "run": "run_y", "report": "results/run_y/run_y.report.json",
             "eval_logs": "modal_run_y_sft*.log"},
        )
        self.records = {r["experiment_id"]: r for r in build_backfill_records(
            root, REPO_ROOT / RECIPE, REPO_ROOT, "H100", self.runs)}

    def tearDown(self):
        self.tmp.cleanup()

    def test_training_fields_come_from_logs_and_recipe(self):
        r = self.records["run_x"]
        recipe = load_recipe_scalars(REPO_ROOT / RECIPE)
        self.assertEqual(r["learning_rate"], 5e-05)  # the command-line override beats the recipe
        self.assertEqual((r["lora_rank"], r["lora_alpha"]), (recipe["lora_r"], recipe["lora_alpha"]))
        self.assertEqual((r["gradient_accumulation"], r["epochs"]), (4, 3.0))
        self.assertEqual((r["supervised_tokens"], r["training_duration_s"]), (98765, 321.5))
        self.assertEqual(r["optimizer_steps"], 12)
        self.assertEqual(r["checkpoint_path"], "/mnt/firmfix/checkpoints/run_x/checkpoint-12")
        self.assertEqual(r["model_revision"], SNAPSHOT)
        self.assertEqual(r["dataset_checksum"],
                         hashlib.sha256((self.root / "run_x" / "train.jsonl").read_bytes()).hexdigest())
        self.assertEqual(r["evaluation_results"]["n_tasks"], 6)
        self.assertEqual(r["evaluation_results"]["macro"]["mean"], 50.0)
        self.assertEqual(r["evaluation_configuration"]["sampling"], SAMPLING)
        self.assertIsNone(r["git_commit"])
        self.assertNotIn("differs", r["notes"])

    def test_missing_values_are_null_with_notes(self):
        r = self.records["run_y"]
        self.assertIsNone(r["supervised_tokens"])
        self.assertIsNone(r["training_duration_s"])
        self.assertIn("train_runtime line not found", r["notes"])
        self.assertIn("evaluated checkpoint step 12 differs from the last saved step 10", r["notes"])

    def test_base_record(self):
        r = self.records["base"]
        self.assertIsNone(r["optimizer_steps"])
        self.assertIsNone(r["learning_rate"])
        self.assertIsNone(r["checkpoint_path"])
        self.assertEqual(r["evaluation_configuration"]["sampling"], SAMPLING)  # read from the eval log
        self.assertIn("regraded", r["notes"])
        self.assertEqual(r["evaluation_results"]["per_type"]["T1"]["mean"], 70.0)


if __name__ == "__main__":
    unittest.main()


class TestClusterRecord(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.run, self.eval = root / "runs" / "E03", root / "evals" / "E03_dev"
        (self.run / "checkpoints" / "checkpoint-600").mkdir(parents=True)
        (self.run / "checkpoints" / "checkpoint-1200").mkdir()
        self.eval.mkdir(parents=True)
        (self.run / "recipe.yaml").write_text((REPO_ROOT / RECIPE).read_text())
        self.meta = {"experiment_id": "E03", "dataset_dir": str(root / "mixes" / "E03"), "dataset_sha256": "ab" * 32,
                     "base_model": "Qwen/Qwen3-4B-Instruct-2507", "recipe": RECIPE, "image": "halo:hopper-1.3.0",
                     "git_commit": "c" * 40, "overrides": ["--num_train_epochs=2", "--gradient_accumulation_steps=2",
                                                           "--learning_rate=5e-05"],
                     "exit_code": 0, "train_runtime_s": 3000.5}
        (self.run / "run.json").write_text(json.dumps(self.meta))
        (self.run / "train.log").write_text(
            f"cache at /x/snapshots/{SNAPSHOT}/config.json\n"
            "{'train_runtime': '3000.5', 'num_unmasked_output_tokens_seen': 12345, 'epoch': '2'}\n")
        report = {"model": "Qwen/Qwen3-4B-Instruct-2507", "data": str(root / "dev.jsonl"), "seeds": [0, 1, 2],
                  "sampling": SAMPLING, "per_type": PER_TYPE, "overall": {"mean": 46.0, "std": 0.3}, "n_tasks": 6}
        (self.eval / "Qwen__Qwen3-4B-Instruct-2507.report.json").write_text(json.dumps(report))
        (self.eval / "metrics.json").write_text(json.dumps({"macro_t1_t4": {"mean": 57.5, "std": 0.4},
                                                            "sample_weighted": {"mean": 50.0, "std": 0.1}}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_trained_run(self):
        rec = build_cluster_record("E03-dev", self.run, self.eval, "dev", "H100")
        self.assertEqual(set(rec), set(FIELDS))
        self.assertEqual(rec["learning_rate"], 5e-05)  # the override beats the recipe's 1e-4
        self.assertEqual((rec["gradient_accumulation"], rec["epochs"]), (2, 2.0))
        self.assertEqual((rec["lora_rank"], rec["lora_alpha"]), (64, 128))
        self.assertEqual(rec["optimizer_steps"], 1200)  # numeric, not lexical, highest checkpoint
        self.assertEqual(rec["supervised_tokens"], 12345)
        self.assertEqual(rec["model_revision"], SNAPSHOT)
        self.assertEqual((rec["dataset_version"], rec["git_commit"]), ("E03", "c" * 40))
        self.assertEqual(rec["evaluation_results"]["macro_t1_t4"]["mean"], 57.5)
        self.assertEqual(rec["evaluation_results"]["split"], "dev")
        self.assertIn("different commits", rec["notes"])

    def test_failed_run_refused(self):
        (self.run / "run.json").write_text(json.dumps({**self.meta, "exit_code": 1}))
        with self.assertRaises(ValueError):
            build_cluster_record("E03-dev", self.run, self.eval, "dev", "H100")

    def test_base_model_without_run(self):
        rec = build_cluster_record("E00-dev", None, self.eval, "dev", "H100")
        self.assertIsNone(rec["learning_rate"])
        self.assertIn("untuned base model", rec["notes"])
