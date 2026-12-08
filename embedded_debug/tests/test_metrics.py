"""Tests for eval.metrics and eval.compare_models on a hand-checked synthetic run."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.compare_models import build_markdown  # noqa: E402
from eval.metrics import (  # noqa: E402
    bootstrap_ci,
    classify_failure,
    compare_paired,
    is_repetition_loop,
    load_samples,
    load_tasks_by_id,
    mcnemar_exact,
    summarize_samples,
)
from eval.run_eval import summarize  # noqa: E402


def _task(task_id, ttype, item_id, vendor, family, bug_class=None):
    ref = {"bug_class": bug_class} if bug_class else {"text": "x"}
    return {
        "task_id": task_id,
        "type": ttype,
        "item_id": item_id,
        "family": family,
        "vendor": vendor,
        "prompt": "p",
        "reference": json.dumps(ref),
        "grading": json.dumps({}),
    }


TASKS = [
    _task("a/fix0", "T1", "a", "stm32", "uart", "off_by_one"),
    _task("b/fix0", "T1", "b", "nrf52", "spi", "logic_error"),
    _task("a/tests", "T2", "a", "stm32", "uart"),
    _task("fault/test0", "T3", "undefined_instruction", "STM32F407", "fault"),
    _task("reg/test0", "T4", "stm32_usart", "STM32F4 USART", "uart"),
    _task("c/fix0", "T5", "c", "rp2040", "dma", "w1c_misuse"),
]


def _s(seed, task_id, ttype, ok, reason="", score=None, completion="", **extra):
    return {
        "seed": seed,
        "task_id": task_id,
        "type": ttype,
        "pass": ok,
        "score": float(ok) if score is None else score,
        "reason": reason,
        "completion": completion,
        **extra,
    }


SAMPLES = [
    _s(0, "a/fix0", "T1", True),
    _s(0, "b/fix0", "T1", False, "2 hidden tests fail"),
    _s(0, "a/tests", "T2", True, "mutation score 1.00", 1.0, kill_vector=[1] * 5, n_tests=6),
    _s(0, "fault/test0", "T3", True, output_tokens=100, finish_reason="stop"),
    _s(0, "reg/test0", "T4", False, "wrong answer"),
    _s(0, "c/fix0", "T5", False, "build failed"),
    _s(1, "a/fix0", "T1", True),
    _s(1, "b/fix0", "T1", True),
    _s(1, "a/tests", "T2", False, "mutation score 0.40", 0.4),
    _s(
        1,
        "fault/test0",
        "T3",
        False,
        "no parsable <answer>",
        completion="<reasoning>\nCFSR=",
        output_tokens=300,
        finish_reason="length",
    ),
    _s(1, "reg/test0", "T4", False, "wrong answer"),
    _s(1, "c/fix0", "T5", False, "build failed"),
]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class MetricsFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        _write_jsonl(self.root / "test.jsonl", TASKS)
        self.run = self.root / "run"
        self.run.mkdir()
        for seed in (0, 1):
            _write_jsonl(self.run / f"s{seed}.samples.jsonl", [s for s in SAMPLES if s["seed"] == seed])
        self.tasks = load_tasks_by_id(self.root / "test.jsonl")

    def tearDown(self):
        self.tmp.cleanup()


class TestSummary(MetricsFixture):
    def test_hand_computed_means_and_population_std(self):
        m = summarize_samples(load_samples(self.run), self.tasks, reps=200, seed=0)
        # seed 0: T1 50, T2 100, T3 100, T4 0, T5 0; seed 1: T1 100, T2 0, T3 0, T4 0, T5 0.
        self.assertEqual(m["per_type"]["T1"]["mean"], 75.0)
        self.assertEqual(m["per_type"]["T1"]["std"], 25.0)
        self.assertEqual(m["macro_all"]["per_seed"], {0: 50.0, 1: 20.0})
        self.assertEqual((m["macro_all"]["mean"], m["macro_all"]["std"]), (35.0, 15.0))
        self.assertEqual((m["macro_t1_t4"]["mean"], m["macro_t1_t4"]["std"]), (43.75, 18.75))
        self.assertEqual((m["sample_weighted"]["mean"], m["sample_weighted"]["std"]), (41.67, 8.33))
        self.assertEqual(m["t5"]["n_tasks"], 1)
        self.assertIn("1 test task", m["t5"]["warning"])
        self.assertTrue(m["coverage"]["complete"])

    def test_macro_matches_run_eval_summarize(self):
        per_seed = {}
        for s in SAMPLES:
            per_seed.setdefault(s["seed"], {}).setdefault(s["type"], []).append(s["pass"])
        reference = summarize(per_seed)
        m = summarize_samples(SAMPLES, self.tasks, reps=10)
        self.assertEqual(m["macro_all"]["mean"], reference["overall"]["mean"])
        self.assertEqual(m["macro_all"]["std"], reference["overall"]["std"])
        for t, v in reference["per_type"].items():
            self.assertEqual((m["per_type"][t]["mean"], m["per_type"][t]["std"]), (v["mean"], v["std"]))

    def test_breakdowns_and_diagnostics(self):
        m = summarize_samples(SAMPLES, self.tasks, reps=10)
        self.assertEqual(
            m["by_bug_class"],
            {
                "logic_error": {"pass_rate": 50.0, "n_tasks": 1, "n_samples": 2},
                "off_by_one": {"pass_rate": 100.0, "n_tasks": 1, "n_samples": 2},
                "w1c_misuse": {"pass_rate": 0.0, "n_tasks": 1, "n_samples": 2},
            },
        )
        self.assertEqual(m["by_vendor"]["stm32"], {"pass_rate": 75.0, "n_tasks": 2, "n_samples": 4})
        self.assertEqual(m["by_family"]["uart"]["n_tasks"], 3)
        self.assertEqual(m["t2"]["valid_suite_rate"], 100.0)
        self.assertEqual(m["t2"]["mean_mutation_score_valid"], 0.7)
        self.assertEqual(m["t2"]["threshold_pass_rate_valid"], 50.0)
        self.assertEqual(m["answer_parse_rate"], {"T3": 50.0, "T4": 100.0})
        self.assertEqual(m["output_tokens"]["T3"], {"n": 2, "mean": 200.0, "p95": 290.0, "truncation_rate": 50.0})
        self.assertEqual(m["failures"]["T3"]["truncated"], 1)
        self.assertEqual(m["failures"]["T1"]["hidden_tests_fail"], 1)
        self.assertEqual(m["failures"]["T5"]["build_failed"], 2)

    def test_unknown_task_id_raises(self):
        with self.assertRaises(ValueError):
            summarize_samples([*SAMPLES, _s(0, "zzz/fix0", "T1", True)], self.tasks, reps=10)

    def test_partial_run_is_flagged(self):
        m = summarize_samples(SAMPLES[:-1], self.tasks, reps=10)
        self.assertFalse(m["coverage"]["complete"])
        table = build_markdown({"partial_model": m}, None, None)
        self.assertIn("partial_model (partial)", table)
        self.assertIn("T5 (n=1)", table)


class TestBootstrap(MetricsFixture):
    def test_hand_computed_cluster_ci(self):
        ci = bootstrap_ci(SAMPLES, self.tasks, reps=1000, seed=3)
        # T1 clusters: a passes 2/2, b passes 1/2 -> replicate rates 100, 75 or 50.
        self.assertEqual(ci["T1"], [50.0, 100.0])
        # A single cluster leaves no spread.
        self.assertEqual(ci["T2"], [50.0, 50.0])
        self.assertEqual(ci["T5"], [0.0, 0.0])
        # Macro = (T1 + T2 50 + T3 50 + T4 0 + T5 0) / 5, T1 in [50, 100].
        self.assertEqual(ci["macro_all"], [30.0, 40.0])
        self.assertEqual(ci["macro_t1_t4"], [37.5, 50.0])

    def test_seeded(self):
        self.assertEqual(bootstrap_ci(SAMPLES, self.tasks, 300, 7), bootstrap_ci(SAMPLES, self.tasks, 300, 7))


class TestMcNemar(unittest.TestCase):
    def test_exact_values(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(1, 6), 0.125)
        self.assertAlmostEqual(mcnemar_exact(6, 1), 0.125)
        self.assertAlmostEqual(mcnemar_exact(0, 10), 2 / 1024)
        self.assertEqual(mcnemar_exact(5, 5), 1.0)

    def test_paired_counts(self):
        a = [
            _s(0, "t1", "T1", True),
            _s(0, "t2", "T1", True),
            _s(0, "t3", "T2", False),
            _s(1, "t1", "T1", True),
            _s(0, "only_a", "T1", True),
        ]
        b = [_s(0, "t1", "T1", False), _s(0, "t2", "T1", True), _s(0, "t3", "T2", True), _s(1, "t1", "T1", False)]
        out = compare_paired(a, b)
        self.assertEqual(
            out["pairs"]["all"], {"n_pairs": 4, "b_a_only": 2, "c_b_only": 1, "both_pass": 1, "p_value": 1.0}
        )
        self.assertEqual(out["pairs"]["T2"]["c_b_only"], 1)
        self.assertEqual(out["unpaired_a"], 1)


class TestTaxonomy(unittest.TestCase):
    def label(self, ttype, reason, completion="", **extra):
        return classify_failure(_s(0, "x", ttype, False, reason, completion=completion, **extra))

    def test_grader_reasons(self):
        self.assertEqual(classify_failure(_s(0, "x", "T1", True)), "pass")
        self.assertEqual(self.label("T1", "3 hidden tests fail"), "hidden_tests_fail")
        self.assertEqual(self.label("T5", "1 hidden tests fail"), "hidden_tests_fail")
        self.assertEqual(self.label("T1", "build failed"), "build_failed")
        self.assertEqual(self.label("T1", "policy: simulator backdoor"), "policy_violation")
        self.assertEqual(
            self.label("T2", "3/9 pass on the correct driver (need all, >= 5)"), "t2_fails_on_correct_driver"
        )
        self.assertEqual(self.label("T2", "mutation score 0.40"), "t2_low_mutation_score")
        self.assertEqual(self.label("T4", "wrong answer"), "wrong_answer")
        self.assertEqual(self.label("T4", "something new"), "unknown")

    def test_truncation_and_format(self):
        self.assertEqual(
            self.label("T1", 'no <file name="driver.c">', "Here is the fix in prose."), "missing_output_format"
        )
        self.assertEqual(
            self.label(
                "T1", 'no <file name="driver.c">', '<diagnosis>x</diagnosis>\n<file name="driver.c">\nint f(void) {'
            ),
            "truncated",
        )
        self.assertEqual(self.label("T1", 'no <file name="driver.c">', "<think>\nhmm"), "truncated")
        self.assertEqual(self.label("T3", "no parsable <answer>", "<reasoning>\nCFSR="), "truncated")
        self.assertEqual(self.label("T1", 'no <file name="driver.c">', "prose", finish_reason="length"), "truncated")
        self.assertEqual(self.label("T1", "build failed", "x", finish_reason="length"), "truncated")
        # An answer the grader parsed keeps the grader's label even with a later block left open.
        self.assertEqual(
            self.label("T3", "wrong answer", '<answer>{"a": 1}</answer>\n<reasoning>\nmore'), "wrong_answer"
        )

    def test_repetition_loop(self):
        line = "    ASSERT_EQ(flash_counter_increment(&h), 0);\n"
        self.assertTrue(is_repetition_loop(line * 16))
        self.assertFalse(is_repetition_loop(line * 15))
        block = "    hal_delay_us(1000);\n    timer_cancel(&htim);\n"
        self.assertTrue(is_repetition_loop(block * 8))
        self.assertFalse(is_repetition_loop(block * 7))
        numbered = "".join(f"TEST(rx_case_{i}) {{\n}}\n" for i in range(1, 13))
        self.assertTrue(is_repetition_loop(numbered))
        self.assertFalse(is_repetition_loop("".join(f"TEST(rx_case_{i}) {{\n}}\n" for i in range(1, 12))))
        self.assertTrue(is_repetition_loop("TEST(timeout_wrap_wrap_wrap_wrap) {\n}\n"))
        self.assertFalse(is_repetition_loop("TEST(timeout_wrap_wrap_wrap) {\n}\n"))
        chain = "".join(f"TEST({'_'.join(['send'] + [f'p{j}' for j in range(k)])}) {{\n}}\n" for k in range(5))
        self.assertTrue(is_repetition_loop(chain))
        self.assertFalse(is_repetition_loop(chain.split("TEST(send_p0_p1_p2_p3)")[0]))
        self.assertEqual(
            self.label("T2", 'no <file name="tests.c">', '<file name="tests.c">\n' + line * 30), "repetition_loop"
        )


class TestLoadSamples(MetricsFixture):
    def test_partial_last_line_is_skipped(self):
        path = self.run / "s1.samples.jsonl"
        path.write_text(path.read_text() + '{"seed": 1, "task_id": "a/')
        self.assertEqual(len(load_samples(self.run)), len(SAMPLES))

    def test_malformed_middle_line_raises(self):
        path = self.run / "s0.samples.jsonl"
        path.write_text("not json\n" + path.read_text())
        with self.assertRaises(json.JSONDecodeError):
            load_samples(self.run)

    def test_duplicate_and_ambiguous_raise(self):
        dup = self.root / "dup.samples.jsonl"
        _write_jsonl(dup, [SAMPLES[0], SAMPLES[0]])
        with self.assertRaises(ValueError):
            load_samples(dup)
        mixed = self.root / "mixed"
        mixed.mkdir()
        _write_jsonl(mixed / "a.samples.jsonl", SAMPLES[:1])
        _write_jsonl(mixed / "b.samples.jsonl", SAMPLES[1:2])
        with self.assertRaises(ValueError):
            load_samples(mixed)


if __name__ == "__main__":
    unittest.main()
