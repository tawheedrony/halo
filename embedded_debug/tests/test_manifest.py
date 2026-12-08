"""Tests for eval.manifest on a synthetic dataset directory."""

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.manifest import build_manifest  # noqa: E402

TRAIN = [
    {
        "task_id": "uart_stm32_0001/fix0",
        "type": "T1",
        "family": "uart",
        "vendor": "stm32",
        "messages": [{"role": "user", "content": "u" * 10}, {"role": "assistant", "content": "a" * 7}],
    },
    {
        "task_id": "uart_stm32_0001/tests",
        "type": "T2",
        "family": "uart",
        "vendor": "stm32",
        "messages": [{"role": "user", "content": "u" * 20}, {"role": "assistant", "content": "a" * 14}],
    },
    {
        "task_id": "fault/train3",
        "type": "T3",
        "family": "fault",
        "vendor": "RP2040 (Cortex-M0+)",
        "messages": [{"role": "user", "content": "u" * 70}, {"role": "assistant", "content": "a" * 35}],
    },
]
TEST = [
    {
        "task_id": "spi_nrf52_0002/fix0",
        "type": "T1",
        "item_id": "spi_nrf52_0002",
        "family": "spi",
        "vendor": "nrf52",
        "prompt": "p",
        "reference": json.dumps({"bug_class": "off_by_one"}),
        "grading": "{}",
    },
    {
        "task_id": "spi_nrf52_0002/tests",
        "type": "T2",
        "item_id": "spi_nrf52_0002",
        "family": "spi",
        "vendor": "nrf52",
        "prompt": "p",
        "reference": json.dumps({"tests.c": "x"}),
        "grading": "{}",
    },
]


class TestManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ds = Path(self.tmp.name) / "ds_x"
        self.ds.mkdir()
        (self.ds / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in TRAIN))
        (self.ds / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in TEST))
        (self.ds / "stats.json").write_text(
            json.dumps({"counts": {"train": {"T1": 1, "T2": 1, "T3": 1}, "test": {"T1": 1, "T2": 1}}})
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_counts_checksums_and_estimates(self):
        m = build_manifest(self.ds, max_length=20)
        self.assertEqual(m["name"], "ds_x")
        self.assertEqual(m["files"]["train.jsonl"], hashlib.sha256((self.ds / "train.jsonl").read_bytes()).hexdigest())
        self.assertEqual(sorted(m["files"]), ["stats.json", "test.jsonl", "train.jsonl"])
        train, test = m["splits"]["train"], m["splits"]["test"]
        self.assertEqual(train["rows"], 3)
        self.assertEqual(train["by_type"], {"T1": 1, "T2": 1, "T3": 1})
        self.assertEqual(train["by_vendor"], {"RP2040 (Cortex-M0+)": 1, "stm32": 2})
        self.assertEqual(train["by_bug_class"], {"unknown": 3})
        self.assertEqual(train["unique_items"], 2)
        self.assertEqual(train["assistant_chars"], 56)
        # chars / 3.5 per row: 7 -> 2, 14 -> 4, 35 -> 10; whole rows 17 -> 5, 34 -> 10, 105 -> 30 (> 20).
        self.assertEqual(train["assistant_tokens"], 16)
        self.assertEqual(train["rows_over_max_length"], 1)
        self.assertEqual(test["by_bug_class"], {"off_by_one": 1, "unknown": 1})
        self.assertEqual(test["unique_items"], 1)
        self.assertEqual(test["rows_with_messages"], 0)
        self.assertFalse(m["tokens_exact"])
        self.assertIn("estimated", m["token_counts"])
        self.assertTrue(m["stats_counts_match"])
        head = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        self.assertEqual(m["git_revision"], head)

    def test_stats_mismatch_is_reported(self):
        (self.ds / "stats.json").write_text(json.dumps({"counts": {"train": {"T1": 5}, "test": {"T1": 1, "T2": 1}}}))
        self.assertFalse(build_manifest(self.ds)["stats_counts_match"])

    @unittest.skipIf(importlib.util.find_spec("transformers"), "transformers is installed: counts would be exact")
    def test_tokenizer_without_transformers_falls_back_to_estimate(self):
        m = build_manifest(self.ds, tokenizer_name="Qwen/Qwen3-4B-Instruct-2507")
        self.assertFalse(m["tokens_exact"])
        self.assertIn("unavailable", m["token_counts"])

    def test_empty_dir_raises(self):
        empty = Path(self.tmp.name) / "empty"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            build_manifest(empty)


if __name__ == "__main__":
    unittest.main()
