"""Tests for eval.run_eval.grade_any: each task type reaches its own grader."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run_eval import grade_any  # noqa: E402
from gen.knowledge.register_semantics import build_eval_tasks  # noqa: E402


class GradeAnyTest(unittest.TestCase):
    def test_knowledge_tasks_use_register_semantics(self):
        task = build_eval_tasks(1, seed=3)[0]
        task = {**task, **{k: json.loads(task[k]) for k in ("reference", "grading") if isinstance(task[k], str)}}
        self.assertEqual(task["type"], "K")
        right = grade_any(task, f"<answer>{json.dumps(task['grading']['answer'])}</answer>")
        self.assertTrue(right["pass"])
        self.assertFalse(grade_any(task, "<answer>{}</answer>")["pass"])

    def test_other_types_use_gen_tasks(self):
        task = {"type": "T3", "grading": {"answer": {"cause": "x"}}}
        self.assertEqual(grade_any(task, "nothing")["reason"], "no parsable <answer>")


if __name__ == "__main__":
    unittest.main()
