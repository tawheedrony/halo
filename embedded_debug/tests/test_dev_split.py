"""build_dev_split: item selection, T3/T4 prompt hold-out, and an end-to-end split on the repository's seed items."""

import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from gen.build_dev_split import build_generated_tasks, main, select_items
from gen.regs import GENERATORS
from gen.tasks import build_reg_task

SEEDS = Path(__file__).resolve().parents[1] / "seeds"


def metas(spec: dict[str, list[str]]) -> dict[str, dict]:
    """{vendor: [family, ...]} -> {item id: meta}."""
    return {f"{fam}_{v}_{k}": {"vendor": v, "family": fam} for v, fams in spec.items() for k, fam in enumerate(fams)}


class TestSelectItems(unittest.TestCase):
    def test_vendor_quotas_are_proportional(self) -> None:
        pool = metas({"esp32": ["uart"] * 8, "nrf52": ["uart"] * 4})
        picked = select_items(pool, {}, 3, random.Random(0))
        self.assertEqual(Counter(pool[i]["vendor"] for i in picked), {"esp32": 2, "nrf52": 1})

    def test_families_spread_before_repeating(self) -> None:
        pool = metas({"stm32": ["adc"] * 5 + ["spi"] * 5 + ["crc"]})
        picked = select_items(pool, {}, 3, random.Random(0))
        self.assertEqual(Counter(pool[i]["family"] for i in picked), {"adc": 1, "spi": 1, "crc": 1})

    def test_t5_items_win_ties(self) -> None:
        pool = metas({"rp2040": ["gpio"] * 6})
        t5 = {"gpio_rp2040_4": 1, "gpio_rp2040_2": 3}
        for seed in range(5):
            self.assertEqual(select_items(pool, t5, 2, random.Random(seed)), ["gpio_rp2040_2", "gpio_rp2040_4"])

    def test_deterministic_per_seed_and_size_checked(self) -> None:
        pool = metas({"esp32": ["uart", "spi", "adc"] * 4, "stm32": ["uart", "gpio"] * 3})
        self.assertEqual(select_items(pool, {}, 7, random.Random(3)), select_items(pool, {}, 7, random.Random(3)))
        self.assertGreater(len({tuple(select_items(pool, {}, 7, random.Random(s))) for s in range(6)}), 1)
        self.assertEqual(len(set(select_items(pool, {}, 18, random.Random(0)))), 18)
        with self.assertRaises(SystemExit):
            select_items(pool, {}, 19, random.Random(0))


class TestGeneratedTasks(unittest.TestCase):
    def test_held_out_and_repeated_prompts_are_skipped(self) -> None:
        names = list(GENERATORS)
        rng = random.Random(500)
        first = [build_reg_task(names[i % len(names)], rng, "x")["prompt"] for i in range(3)]
        tasks, skipped = build_generated_tasks(6, 4, 500, set(first))
        prompts = [t["prompt"] for t in tasks]
        self.assertEqual(Counter(t["type"] for t in tasks), {"T4": 6, "T3": 4})
        self.assertFalse(set(prompts) & set(first))
        self.assertEqual(len(set(prompts)), len(prompts))
        self.assertGreaterEqual(skipped["T4"]["train_or_test_prompt"], 3)
        self.assertEqual([t["task_id"] for t in tasks if t["type"] == "T4"], [f"reg/dev{i}" for i in range(6)])


class TestEndToEnd(unittest.TestCase):
    """Runs the real mutant harness on the two hand-written seed items (gcc required)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.ds = self.dir / "ds"
        self.ds.mkdir()
        names = list(GENERATORS)
        rng = random.Random(40_000)
        draws = [build_reg_task(names[i % len(names)], rng, f"reg/test{i}") for i in range(4)]
        self.train_prompts = [d["prompt"] for d in draws[:2]]
        self.test_prompts = [d["prompt"] for d in draws[2:]]
        (self.ds / "train.jsonl").write_text("".join(
            json.dumps({"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": "x"}],
                        "task_id": f"reg/train{i}", "type": "T4", "family": "f", "vendor": "v"}) + "\n"
            for i, p in enumerate(self.train_prompts)))
        (self.ds / "test.jsonl").write_text("".join(
            json.dumps({"task_id": f"reg/test{i}", "type": "T4", "item_id": "g", "prompt": p}) + "\n"
            for i, p in enumerate(self.test_prompts)))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def stats(self, train: list[str], test: list[str]) -> None:
        (self.ds / "stats.json").write_text(json.dumps({"train_items": train, "test_items": test}))

    def run_split(self, n_items: int) -> Path:
        out = self.dir / "dev"
        main(["--dataset", str(self.ds), "--items", str(SEEDS), "--out", str(out), "--n-items", str(n_items),
              "--n-reg", "4", "--n-fault", "2", "--t34-seed", "40000", "--workers", "4"])
        return out

    def test_split_holds_out_test_items_and_prompts(self) -> None:
        self.stats(["rp2040_gpio_shared"], ["stm32_usart_ring"])
        out = self.run_split(1)
        dev = [json.loads(x) for x in (out / "dev.jsonl").read_text().splitlines()]
        manifest = json.loads((out / "dev_manifest.json").read_text())
        self.assertEqual(json.loads((out / "dev_items.json").read_text()), ["rp2040_gpio_shared"])
        item_tasks = [t for t in dev if t["type"] in ("T1", "T2", "T5")]
        self.assertTrue(item_tasks)
        self.assertEqual({t["item_id"] for t in item_tasks}, {"rp2040_gpio_shared"})
        prompts = {t["prompt"] for t in dev}
        self.assertFalse(prompts & set(self.train_prompts + self.test_prompts))
        self.assertGreaterEqual(manifest["t34_skipped"]["T4"]["train_or_test_prompt"], 4)
        self.assertEqual(manifest["tasks_by_type"], dict(Counter(t["type"] for t in dev)))
        self.assertEqual(manifest["t5"]["tasks"], sum(t["type"] == "T5" for t in dev))
        self.assertIsInstance(dev[0]["grading"], str)  # the test.jsonl schema run_eval.load_tasks decodes

    def test_test_item_listed_as_train_is_never_a_candidate(self) -> None:
        self.stats(["rp2040_gpio_shared", "stm32_usart_ring"], ["stm32_usart_ring"])
        with self.assertRaises(SystemExit):
            self.run_split(2)


if __name__ == "__main__":
    unittest.main()
