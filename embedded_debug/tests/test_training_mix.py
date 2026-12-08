"""build_training_mix: token shares, max_repeat, held-out item and prompt filtering, determinism, configs."""

import json
import os
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from gen.build_training_mix import CHARS_PER_TOKEN, build_mix, load_config, plan_copies

CONFIGS = Path(__file__).resolve().parents[1] / "experiments" / "configs"


def sft(task_id: str, kind: str, user: str, answer_chars: int, **extra) -> dict:
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": "a" * answer_chars}],
            "task_id": task_id, "type": kind, "family": "gpio", "vendor": "stm32", **extra}


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


class MixCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.test_tasks = [
            {"task_id": "testitem/fix0", "type": "T1", "item_id": "testitem", "prompt": "TEST PROMPT 1"},
            {"task_id": "fault/test0", "type": "T3", "item_id": "hardfault_cause", "prompt": "TEST PROMPT 2"},
        ]
        self.base_test = write_jsonl(self.dir / "test.jsonl", self.test_tasks)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def config(self, sources: list[dict], **extra) -> Path:
        cfg = {"seed": 0, "base_test": str(self.base_test), "out": str(self.dir / "out"), "sources": sources, **extra}
        path = self.dir / "mix.json"
        path.write_text(json.dumps(cfg))
        return path

    def build(self, path: Path) -> tuple[dict, list[dict]]:
        manifest = build_mix(load_config(path), self.dir / "out")
        rows = [json.loads(x) for x in (self.dir / "out" / "train.jsonl").read_text().splitlines()]
        return manifest, rows


class TestShares(MixCase):
    def test_anchor_used_whole_and_other_source_sampled_to_its_share(self) -> None:
        # Long user messages must not count: only assistant characters are supervised.
        a = write_jsonl(self.dir / "a.jsonl", [sft(f"ia{i}/fix0", "T1", "u" * 5000, 350) for i in range(100)])
        b = write_jsonl(self.dir / "b.jsonl", [sft(f"ib{i}/fix0", "T2", "u" * 5000, 70) for i in range(1000)])
        manifest, rows = self.build(self.config([{"name": "a", "path": str(a), "share": 0.75},
                                                 {"name": "b", "path": str(b), "share": 0.25}]))
        tokens = Counter()
        for r in rows:
            tokens[r["source"]] += len(r["messages"][1]["content"]) / CHARS_PER_TOKEN
        self.assertEqual(Counter(r["source"] for r in rows)["a"], 100)
        self.assertAlmostEqual(tokens["a"], 10_000)
        self.assertLessEqual(abs(tokens["b"] - 10_000 / 3), 10)  # one b row is 20 tokens
        self.assertEqual(manifest["sources"]["b"]["target_tokens"], round(10_000 / 3))
        self.assertAlmostEqual(manifest["sources"]["b"]["achieved_share"], tokens["b"] / sum(tokens.values()),
                               places=3)
        self.assertAlmostEqual(manifest["sources"]["a"]["achieved_share"], 0.75, places=2)
        self.assertEqual(manifest["sources"]["b"]["shortfall_tokens"], 0)

    def test_short_source_used_once_with_shortfall(self) -> None:
        a = write_jsonl(self.dir / "a.jsonl", [sft(f"ia{i}/fix0", "T1", "q", 350) for i in range(100)])
        b = write_jsonl(self.dir / "b.jsonl", [sft(f"ib{i}/fix0", "K", f"k{i}", 70) for i in range(10)])
        manifest, rows = self.build(self.config([{"name": "a", "path": str(a), "share": 0.5},
                                                 {"name": "b", "path": str(b), "share": 0.5}]))
        b_ids = [r["task_id"] for r in rows if r["source"] == "b"]
        self.assertEqual(sorted(b_ids), sorted(f"ib{i}/fix0" for i in range(10)))
        self.assertEqual(manifest["sources"]["b"]["shortfall_tokens"], 10_000 - 200)
        self.assertEqual(manifest["sources"]["b"]["max_copies"], 1)

    def test_max_repeat_caps_copies(self) -> None:
        a = write_jsonl(self.dir / "a.jsonl", [sft(f"ia{i}/fix0", "T1", "q", 350) for i in range(100)])
        b = write_jsonl(self.dir / "b.jsonl", [sft(f"ib{i}/fix0", "R", f"r{i}", 70) for i in range(10)])
        manifest, rows = self.build(self.config([{"name": "a", "path": str(a), "share": 0.5},
                                                 {"name": "b", "path": str(b), "share": 0.5, "max_repeat": 3}]))
        copies = Counter(r["task_id"] for r in rows if r["source"] == "b")
        self.assertEqual(set(copies.values()), {3})
        self.assertEqual(manifest["sources"]["b"]["max_copies"], 3)

    def test_plan_copies_partial_pass_stays_under_max_repeat(self) -> None:
        tokens = [float(t) for t in random.Random(1).choices(range(5, 50), k=40)]
        for target_passes in (0.3, 1.0, 1.7, 2.5, 9.0):
            target = target_passes * sum(tokens)
            picks = plan_copies(tokens, target, 2, random.Random(0))
            self.assertLessEqual(max(Counter(picks).values()), 2)
            got = sum(tokens[i] for i in picks)
            self.assertLessEqual(abs(got - min(target, 2 * sum(tokens))), max(tokens) / 2 + 1e-9)

    def test_total_tokens_overrides_anchor(self) -> None:
        a = write_jsonl(self.dir / "a.jsonl", [sft(f"ia{i}/fix0", "T1", "q", 350) for i in range(100)])
        manifest, rows = self.build(self.config([{"name": "a", "path": str(a), "share": 1.0}], total_tokens=5000))
        self.assertEqual(len(rows), 50)
        self.assertEqual(manifest["total_target_tokens"], 5000)


class TestFiltering(MixCase):
    def test_excluded_items_test_items_and_held_out_prompts_never_leak(self) -> None:
        dev_items = self.dir / "dev_items.json"
        dev_items.write_text(json.dumps(["devitem"]))
        dev = write_jsonl(self.dir / "dev.jsonl", [{"task_id": "reg/dev0", "type": "T4", "prompt": "DEV PROMPT"}])
        rows = [sft("devitem/fix0", "T1", "p1", 35), sft("devitem/tests_self_3", "T2", "p2", 35),
                sft("testitem/tests", "T2", "p3", 35), sft("other/fix0", "T1", "TEST PROMPT 1", 35),
                sft("reg/train7", "T4", "DEV PROMPT", 35), sft("fault/train1", "T3", "p4", 35),
                sft("keep/fix0", "T1", "p5", 35)]
        src = write_jsonl(self.dir / "s.jsonl", rows)
        manifest, out = self.build(self.config([{"name": "s", "path": str(src), "share": 1.0}],
                                               exclude_items=[str(dev_items)], exclude_prompts=[str(dev)]))
        self.assertEqual(sorted(r["task_id"] for r in out), ["fault/train1", "keep/fix0"])
        self.assertEqual(manifest["dropped"], {"excluded_item": 2, "test_item": 1, "test_prompt": 1,
                                               "held_out_prompt": 1})
        stats = json.loads((self.dir / "out" / "stats.json").read_text())
        self.assertEqual(stats["test_items"], ["testitem"])

    def test_types_filter_metadata_and_test_copy(self) -> None:
        rows = [sft("k/doc1", "K", "kq", 35, doc="uart.pdf"), sft("x/fix0", "T1", "q", 35)]
        src = write_jsonl(self.dir / "s.jsonl", rows)
        manifest, out = self.build(self.config([{"name": "know", "path": str(src), "share": 1.0, "types": ["K"]}]))
        self.assertEqual(out, [{**rows[0], "source": "know"}])
        self.assertEqual(manifest["dropped"], {"type_filtered": 1})
        self.assertEqual((self.dir / "out" / "test.jsonl").read_bytes(), self.base_test.read_bytes())

    def test_same_seed_same_bytes_other_seed_differs(self) -> None:
        a = write_jsonl(self.dir / "a.jsonl", [sft(f"ia{i}/fix0", "T1", f"q{i}", 350) for i in range(50)])
        b = write_jsonl(self.dir / "b.jsonl", [sft(f"ib{i}/fix0", "T2", f"b{i}", 70) for i in range(500)])
        sources = [{"name": "a", "path": str(a), "share": 0.6}, {"name": "b", "path": str(b), "share": 0.4}]
        train = self.dir / "out" / "train.jsonl"
        self.build(self.config(sources))
        first = train.read_bytes()
        self.build(self.config(sources))
        self.assertEqual(train.read_bytes(), first)
        self.build(self.config(sources, seed=1))
        self.assertNotEqual(train.read_bytes(), first)


class TestConfig(MixCase):
    def test_rejects_malformed_configs(self) -> None:
        a = str(write_jsonl(self.dir / "a.jsonl", [sft("i/fix0", "T1", "q", 35)]))
        bad = [
            [{"name": "a", "path": a, "share": 0.6}],
            [{"name": "a", "path": a, "share": 0.5}, {"name": "a", "path": a, "share": 0.5}],
            [{"name": "a", "path": a, "share": 1.0, "max_repeat": 0}],
            [{"name": "a", "path": a, "share": 1.0, "weight": 2}],
            [{"name": "a", "path": "${FIRMFIX_UNSET_FOR_TEST}/x.jsonl", "share": 1.0}],
        ]
        for sources in bad:
            with self.subTest(sources=sources), self.assertRaises(SystemExit):
                load_config(self.config(sources))
        with self.assertRaises(SystemExit):
            load_config(self.config([{"name": "a", "path": a, "share": 1.0}], typo_key=1))
        with self.assertRaises(SystemExit):
            self.build(self.config([{"name": "a", "path": str(self.dir / "missing.jsonl"), "share": 1.0}]))
        items = self.dir / "items.json"
        items.write_text(json.dumps({"items": ["x"]}))
        with self.assertRaises(SystemExit):
            self.build(self.config([{"name": "a", "path": a, "share": 1.0}], exclude_items=[str(items)]))

    def test_env_var_and_relative_paths_resolve(self) -> None:
        os.environ["FIRMFIX_DATA"] = str(self.dir)
        self.addCleanup(os.environ.pop, "FIRMFIX_DATA")
        cfg = load_config(self.config([{"name": "a", "path": "${FIRMFIX_DATA}/a.jsonl", "share": 0.5},
                                       {"name": "b", "path": "b.jsonl", "share": 0.5}]))
        self.assertEqual([s["path"] for s in cfg["sources"]], [self.dir / "a.jsonl", (self.dir / "b.jsonl").resolve()])


class TestExperimentConfigs(unittest.TestCase):
    def test_experiments_are_complete_and_mixes_load(self) -> None:
        ids = [f"E{i:02d}" for i in range(13)]
        exps = {i: json.loads((CONFIGS / f"{i}.json").read_text()) for i in ids}
        required = {"id", "title", "base_model", "dataset", "recipe_overrides", "depends_on", "priority", "status",
                    "notes"}
        for i, e in exps.items():
            self.assertLessEqual(required, set(e), i)
            self.assertEqual(e["id"], i)
            self.assertEqual(e["status"], "done" if i in ("E00", "E01", "E02") else "planned", i)
            self.assertTrue(all(d in exps and d < i for d in e["depends_on"]), i)
        self.assertEqual(exps["E08"]["recipe_overrides"]["learning_rate"], 5e-5)
        self.assertEqual(exps["E08"]["recipe_overrides"]["gradient_accumulation_steps"],
                         exps["E02"]["recipe_overrides"]["gradient_accumulation_steps"])
        self.assertEqual(exps["E10"]["base_model"], "Qwen/Qwen3.5-4B")
        os.environ["FIRMFIX_DATA"] = "/nonexistent-firmfix-data"
        self.addCleanup(os.environ.pop, "FIRMFIX_DATA")
        shares = {}
        for mix in ("E03", "E04"):
            self.assertEqual(exps[mix]["dataset"], f"embedded_debug/experiments/configs/mixes/{mix}.json")
            cfg = load_config(CONFIGS / "mixes" / f"{mix}.json")
            shares[mix] = {s["name"]: s["share"] for s in cfg["sources"]}
        self.assertEqual(shares["E03"], {"executable": 0.8, "knowledge": 0.2})
        self.assertEqual(shares["E04"], {"executable": 0.55, "knowledge": 0.2, "real_bugs": 0.15, "c_replay": 0.1})


if __name__ == "__main__":
    unittest.main()
