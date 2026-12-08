"""Tests for gen.knowledge: register_semantics answers, the taxonomy and source registry, verify tiers and
de-duplication, and generate_sft with a mocked teacher."""

import json
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gen.knowledge import generate_sft, verify  # noqa: E402
from gen.knowledge import register_semantics as rs
from gen.knowledge.register_semantics import Field, RegisterModel, nvic_decision  # noqa: E402
from gen.tasks import extract_answer  # noqa: E402

PASSING_PROGRAM = """#include <assert.h>
#include <stdint.h>

static volatile uint32_t SR;

static void clear_flag(uint32_t mask) { SR = mask; }

int main(void)
{
    clear_flag(1u << 3);
    assert(SR == 8u);
    return 0;
}
"""


def _row(question: str, answer: str, **extra) -> dict:
    base = {"id": extra.pop("id", "r0"), "task_type": "A", "source": "teacher_knowledge", "source_excerpt": None,
            "generator": None, "reference_answer": None, "concept": "mmio.w1c"}
    return {**base, **extra, "messages": [{"role": "user", "content": question},
                                          {"role": "assistant", "content": answer}]}


def _file(name: str, body: str) -> str:
    return f'<file name="{name}">\n{body}</file>'


class RegisterModelTest(unittest.TestCase):
    def test_access_types_step_by_step(self):
        fields = [Field("A", 0, 1, "W0C"), Field("B", 1, 1, "RC"), Field("C", 2, 1, "SC"), Field("M", 4, 2, "RW"),
                  Field("W", 6, 1, "WO")]
        m = RegisterModel(fields, 0x10)
        m.hw_set("A")
        self.assertEqual(m.value, 0x11)
        m.write(0x64)  # A written 0 -> cleared; C written 1 -> set; M = 2; WO W stores nothing
        self.assertEqual(m.value, 0x24)
        m.hw_set("B")
        self.assertEqual(m.read(), 0x26)
        self.assertEqual(m.value, 0x24)  # the read cleared RC B
        m.hw_clear("C")
        m.write(0x01)  # A written 1 has no effect; C written 0 has no effect; M = 0
        self.assertEqual(m.value, 0x00)

    def test_w1c_rmw_and_aliases(self):
        fields = [Field("EN", 0, 1, "RW"), Field("OVR", 1, 1, "W1C"), Field("RDY", 2, 1, "W1C")]
        m = RegisterModel(fields, 0)
        m.hw_set("OVR")
        m.hw_set("RDY")
        m.set_alias(0x7)  # only RW bits are affected by the alias
        self.assertEqual(m.value, 0x7)
        m.write(m.read() | 0x1)  # REG |= EN clears every pending W1C flag
        self.assertEqual(m.value, 0x1)
        m.clr_alias(0x1)
        self.assertEqual(m.value, 0x0)

    def test_w1c_clear_value(self):
        fields = [Field("RXNE", 0, 1, "W1C"), Field("ORE", 3, 1, "W1C"), Field("MODE", 4, 2, "RW"),
                  Field("EN", 8, 1, "RW"), Field("BUSY", 9, 1, "RO"), Field("FE", 10, 1, "W1C")]
        value, clears = rs.w1c_clear_value(fields, 0x339, "ORE")
        self.assertEqual(value, 0x138)  # EN and MODE kept, ORE written 1, RXNE/BUSY/FE written 0
        self.assertEqual(clears, ["ORE", "RXNE"])


class NvicDecisionTest(unittest.TestCase):
    def test_equal_group_does_not_preempt(self):
        # 3 bits (0xE0), PRIGROUP 5: group is bits [7:6]; levels 2 (0x40) and 3 (0x60) share group 0x40.
        d = nvic_decision(3, 5, 2 << 5, True, 3 << 5, 0, 0)
        self.assertEqual(d, {"pending_priority": 0x40, "group_priority": 0x40, "execution_priority": 0x40,
                             "preempts": False, "blocked_by": ["active_priority"]})

    def test_higher_group_preempts(self):
        d = nvic_decision(4, 3, 1 << 4, True, 5 << 4, 0, 0)
        self.assertTrue(d["preempts"])
        self.assertEqual(d["execution_priority"], 0x50)

    def test_basepri_masks_equal_and_lower_urgency(self):
        d = nvic_decision(4, 0, 5 << 4, True, None, 0x50, 0)
        self.assertEqual((d["execution_priority"], d["preempts"], d["blocked_by"]), (0x50, False, ["basepri"]))
        self.assertTrue(nvic_decision(4, 0, 4 << 4, True, None, 0x50, 0)["preempts"])

    def test_basepri_in_unimplemented_bits_masks_nothing(self):
        d = nvic_decision(3, 4, 7 << 5, True, None, 0x05, 0)
        self.assertEqual((d["pending_priority"], d["execution_priority"], d["preempts"]), (0xE0, 256, True))

    def test_raw_priority_byte_drops_unimplemented_bits(self):
        self.assertEqual(nvic_decision(3, 4, 0x5A, True, None, 0, 0)["pending_priority"], 0x40)

    def test_primask_and_disabled(self):
        d = nvic_decision(4, 3, 0x00, False, None, 0, 1)
        self.assertEqual((d["execution_priority"], d["preempts"], d["blocked_by"]), (0, False,
                                                                                     ["disabled", "primask"]))


class ProblemKindsTest(unittest.TestCase):
    def test_every_target_grades_as_correct_and_is_deterministic(self):
        for kind in rs.KINDS:
            for seed in range(150):
                task = rs.build_task(kind, random.Random(seed), f"t{seed}")
                self.assertTrue(rs.grade_task(task, task["reference"]["text"])["pass"], (kind, seed))
                again = rs.build_task(kind, random.Random(seed), f"t{seed}")
                self.assertEqual(task["prompt"], again["prompt"])

    def test_field_update_matches_an_independent_computation(self):
        seen = set()
        for seed in range(200):
            task = rs.build_task("field_update", random.Random(seed), "t")
            p = task["prompt"]
            m = re.search(r"occupies bits? (\d+)(?::(\d+))?", p)
            hi, lo = int(m.group(1)), int(m.group(2) or m.group(1))
            cur = int(re.search(r"currently reads (0x[0-9A-F]{8})", p).group(1), 16)
            mask = ((1 << (hi - lo + 1)) - 1) << lo
            ans = task["grading"]["answer"]
            variant = task["item_id"].split("/")[1]
            seen.add(variant)
            if variant == "update":
                v = int(re.search(r"Set \w+ to (\d+)", p).group(1))
                self.assertEqual(int(ans["result"], 16), (cur & ~mask) | (v << lo))
                self.assertEqual(int(ans["mask"], 16), mask)
            elif variant == "extract":
                self.assertEqual(ans["field"], (cur & mask) >> lo)
            else:
                v = int(re.search(r"\|= \((\d+)u <<", p).group(1))
                self.assertEqual(int(ans["result"], 16), cur | (v << lo))
                self.assertEqual(ans["correct"], ((cur | (v << lo)) & mask) >> lo == v)
        self.assertEqual(seen, {"update", "extract", "unmasked_or"})

    def test_primask_unconditional_enable_after_nested_section(self):
        # Seed 7: stats_update (save/restore) calls ring_put (save/restore) then led_set (disable ... enable),
        # entered with PRIMASK = 1; led_set's __enable_irq leaves CP2 unprotected inside stats_update's section.
        task = rs.build_task("primask_nesting", random.Random(7), "t")
        self.assertIn("void stats_update(void)", task["prompt"])
        self.assertEqual(task["grading"]["answer"],
                         {"checkpoints": {"CP1": 1, "CP2": 0, "CP3": 1}, "final_primask": 1, "bug": True})

    def test_rmw_bug_answer_names_the_bad_line(self):
        for seed in range(60):
            task = rs.build_task("rmw_bug", random.Random(seed), "t")
            ans = task["grading"]["answer"]
            line = re.search(rf"^{ans['line']}: (.*)$", task["prompt"], re.M).group(1)
            expect = {"rmw_clears_w1c_flags": ("|=",), "w1c_cleared_with_and_not": ("&= ~",),
                      "rmw_retriggers_self_clearing": ("|=", "& ~"), "store_clobbers_fields": (" = ",),
                      "clear_alias_with_inverted_mask": ("_CLR = ~",)}[ans["bug"]]
            self.assertTrue(any(e in line for e in expect), (seed, ans, line))

    def test_grade_normalization(self):
        ans = {"value": "0x0000000E", "rmw_clears": ["ADDR", "ARLO"], "ok": True}
        self.assertTrue(rs.grade(ans, {"value": 14, "rmw_clears": ["ARLO", "ADDR"], "ok": True}))
        self.assertTrue(rs.grade(ans, {"value": "0xe", "rmw_clears": ["ADDR", "ARLO"], "ok": True, "extra": 1}))
        self.assertFalse(rs.grade(ans, {"value": "0xF", "rmw_clears": ["ADDR", "ARLO"], "ok": True}))
        self.assertFalse(rs.grade(ans, {"value": 14, "rmw_clears": ["ADDR", "ARLO"], "ok": 1}))
        self.assertFalse(rs.grade(ans, {"value": 14, "rmw_clears": ["ADDR"], "ok": True}))
        self.assertFalse(rs.grade({"reads": ["0x1", "0x2"]}, {"reads": ["0x2", "0x1"]}))  # read order matters

    def test_eval_tasks(self):
        tasks = rs.build_eval_tasks(12, seed=3)
        self.assertEqual(len({t["task_id"] for t in tasks}), 12)
        self.assertEqual({t["grading"]["kind"] for t in tasks}, set(rs.KINDS))
        self.assertTrue(all(t["type"] == "K" for t in tasks))


class RegistryTest(unittest.TestCase):
    def test_taxonomy(self):
        concepts = generate_sft.load_taxonomy()  # also checks each generator's type is among the concept's types
        self.assertEqual(len({c["id"] for c in concepts}), len(concepts))
        self.assertEqual({c["domain"] for c in concepts}, {"mmio", "irq", "conc", "fault", "periph", "c"})
        for c in concepts:
            self.assertTrue(set(c["example_types"]) <= set("ABCDEFG"), c["id"])
            self.assertEqual(c["deterministic"], bool(c["deterministic_generators"]), c["id"])
        used = {g.split(":")[1] for c in concepts for g in c["deterministic_generators"]
                if g.startswith("register_semantics:")}
        self.assertEqual(used, set(rs.KINDS))

    def test_sources_licenses_are_unverified(self):
        for s in generate_sft.load_sources().values():
            if s["source_type"] not in ("generator", "model"):
                self.assertEqual((s["license"], s["redistribution_notes"]), ("unverified", "check before use"))

    def test_unknown_generator_fails_loud(self):
        with self.assertRaises(ValueError):
            generate_sft.resolve_generator("register_semantics:nope")


class VerifyTest(unittest.TestCase):
    sources = generate_sft.load_sources()

    def verdict(self, row: dict) -> verify.Verdict:
        return verify.verify_row(row, self.sources)

    def test_compile_error_rejected(self):
        v = self.verdict(_row("Fix it.", _file("fix.c", "int f(void) { return undeclared_symbol; }\n")))
        self.assertEqual(v.tier, "")
        self.assertTrue(v.reason.startswith("compile_error"), v.reason)

    def test_passing_program_is_tier_a(self):
        v = self.verdict(_row("Write tests.", _file("test.c", PASSING_PROGRAM), task_type="D"))
        self.assertEqual(v.tier, "A", v.reason)

    def test_failing_assert_rejected(self):
        v = self.verdict(_row("Write tests.", _file("test.c", PASSING_PROGRAM.replace("SR == 8u", "SR == 9u"))))
        self.assertTrue(v.reason.startswith("run_failed"), v.reason)

    def test_repair_without_runnable_program_rejected(self):
        body = "#include <stdint.h>\nvoid f(volatile uint32_t *r) { *r = 1u; }\n"
        v = self.verdict(_row("Repair.", _file("fix.c", body), task_type="C"))
        self.assertEqual(v.reason, "missing_runnable_program")

    def test_policy_and_fence_rejected(self):
        evil = PASSING_PROGRAM.replace("return 0;", 'system("true"); return 0;')
        self.assertTrue(self.verdict(_row("q", _file("t.c", evil))).reason.startswith("policy"))
        self.assertTrue(self.verdict(_row("q", "```c\nint x;\n```")).reason.startswith("unchecked_code_fence"))

    def test_deterministic_answer_checked(self):
        task = rs.build_task("w1c_clear", random.Random(1), "t")
        answer = task["grading"]["answer"]
        good = _row(task["prompt"], task["reference"]["text"], generator="register_semantics:w1c_clear",
                    reference_answer=answer, task_type="E")
        self.assertEqual(self.verdict(good).tier, "B")
        wrong = dict(answer, value="0x00000000")
        bad = _row(task["prompt"], f"<answer>{json.dumps(wrong)}</answer>", generator="register_semantics:w1c_clear",
                   reference_answer=answer, task_type="E")
        self.assertEqual(self.verdict(bad).reason, "answer_mismatch")

    def test_grounded_and_unverified(self):
        excerpt = "Writing 1 to a bit of the clear alias clears that bit."
        grounded = _row(f"Documentation excerpt (RP2040 datasheet, 2.1):\n{excerpt}\n\nWhy use the alias?",
                        "It avoids a read-modify-write.", source="rp2040_datasheet", source_excerpt=excerpt)
        self.assertEqual(self.verdict(grounded).tier, "C")
        unquoted = dict(grounded, messages=[{"role": "user", "content": "Why use the alias?"},
                                            grounded["messages"][1]])
        self.assertEqual(self.verdict(unquoted).tier, "D")

    def test_duplicates_removed(self):
        q = ("Explain why clearing a write-one-to-clear interrupt flag with a read-modify-write sequence can lose "
             "other pending events on a status register that holds several independent flags.")
        rows = [_row(q, "a", id="x1"), _row(q + " Be brief.", "b", id="x2"),
                _row("An unrelated question about the watchdog refresh window and early kicks in a main loop.", "c",
                     id="x3")]
        template = rs.build_task("nvic_preempt", random.Random(2), "t")
        det = {"generator": "register_semantics:nvic_preempt", "reference_answer": template["grading"]["answer"]}
        rows += [_row(template["prompt"], template["reference"]["text"], id="d1", **det),
                 _row(template["prompt"], template["reference"]["text"], id="d2", **det)]
        test_prompt = "Summarize how the ADC overrun flag is cleared on this simulated chip, then fix the driver code."
        rows.append(_row(test_prompt + " Thanks.", "d", id="x4"))
        kept, rejected, _ = verify.verify_rows(rows, self.sources, [test_prompt], 0.5, workers=2)
        self.assertEqual(sorted(r["id"] for r in kept), ["d1", "x1", "x3"])
        reasons = {r["id"]: r["reject_reason"].split(":")[0] for r in rejected}
        self.assertEqual(reasons, {"x2": "near_duplicate", "d2": "duplicate", "x4": "near_duplicate_test"})


class FakeTeacher:
    model = "fake-teacher"

    def __init__(self, respond):
        self.respond = respond
        self.calls = 0

    def chat(self, messages: list[dict], tag: str = "", temperature: float | None = None) -> str:
        self.calls += 1
        return self.respond(messages[-1]["content"])


class GenerateSftTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.sources = generate_sft.load_sources()

    def tearDown(self):
        self.tmp.cleanup()

    def test_deterministic_jobs_keep_only_matching_answers(self):
        concepts = [c for c in generate_sft.load_taxonomy() if c["id"] == "irq.basepri"]
        jobs = generate_sft.plan_jobs(concepts, 2, seed=5, types="G", excerpts={}, template_only=False)
        tasks = {}
        for j in jobs:
            t = generate_sft.resolve_generator(j.generator).build(random.Random(j.seed), j.id)
            tasks[t["prompt"]] = t
        good_prompt = next(iter(tasks))

        def respond(prompt: str) -> str:
            t = tasks[prompt]
            if prompt == good_prompt:
                return "<think>scratch</think>" + t["reference"]["text"]
            wrong = dict(t["grading"]["answer"], preempts=not t["grading"]["answer"]["preempts"])
            return f"<reasoning>guess</reasoning>\n<answer>{json.dumps(wrong)}</answer>"

        teacher = FakeTeacher(respond)
        out, rej = self.dir / "k.jsonl", self.dir / "k.rejected.jsonl"
        counts = generate_sft.generate(jobs, teacher, self.sources, out, rej, workers=2, attempts=2)
        self.assertEqual((counts["accepted"], counts["rejected:answer_mismatch"]), (1, 1))
        self.assertEqual(teacher.calls, 3)  # one call for the good job, two attempts for the bad one
        (row,) = [json.loads(x) for x in out.read_text().splitlines()]
        self.assertEqual(row["messages"][0]["content"], good_prompt)
        self.assertNotIn("<think>", row["messages"][1]["content"])
        for key in ("id", "source", "source_revision", "concept", "sub_concept", "device_family", "architecture",
                    "task_type", "difficulty", "verification_tier", "verification_result", "generator_model",
                    "generation_timestamp", "messages"):
            self.assertIn(key, row)
        self.assertEqual((row["type"], row["concept"], row["verification_tier"], row["source"]),
                         ("K", "irq.basepri", "B", "firmfix_register_semantics"))
        (bad,) = [json.loads(x) for x in rej.read_text().splitlines()]
        self.assertEqual(bad["reject_reason"], "answer_mismatch")
        again = generate_sft.generate(jobs, teacher, self.sources, out, rej, workers=2)
        self.assertEqual((again["skipped"], teacher.calls), (2, 3))
        self.assertEqual(verify.verify_row(row, self.sources).tier, "B")

    def test_free_form_job_with_excerpt(self):
        concepts = [c for c in generate_sft.load_taxonomy() if c["id"] == "conc.ring_buffers"]
        excerpt = {"source_id": "freertos_kernel", "revision": "abc123", "locator": "stream_buffer.c",
                   "concepts": ["conc.ring_buffers"], "excerpt": "The buffer is empty when head equals tail."}
        jobs = generate_sft.plan_jobs(concepts, 1, seed=0, types="D", excerpts={"conc.ring_buffers": [excerpt]},
                                      template_only=False)
        program = _file("test.c", PASSING_PROGRAM)
        teacher = FakeTeacher(lambda p: f"<facet>empty_detection</facet>\n<question>Write tests for f.</question>\n"
                                        f"<response>{program}</response>")
        row, reason = generate_sft.run_job(jobs[0], teacher, self.sources)
        self.assertEqual(reason, "")
        self.assertEqual((row["source"], row["source_revision"], row["sub_concept"]),
                         ("freertos_kernel", "abc123", "empty_detection"))
        self.assertTrue(row["messages"][0]["content"].startswith("Documentation excerpt"))
        self.assertEqual(verify.verify_row(row, self.sources).tier, "A")

    def test_free_form_without_file_block_rejected(self):
        concepts = [c for c in generate_sft.load_taxonomy() if c["id"] == "c.endianness"]
        jobs = generate_sft.plan_jobs(concepts, 1, seed=0, types="C", excerpts={}, template_only=False)
        teacher = FakeTeacher(lambda p: "<facet>x</facet><question>q</question><response>just prose</response>")
        self.assertEqual(generate_sft.run_job(jobs[0], teacher, self.sources)[1], "missing_file_block")

    def test_template_only_plan_and_answers(self):
        jobs = generate_sft.plan_jobs(generate_sft.load_taxonomy(), 40, seed=1, types="ABCDEFG", excerpts={},
                                      template_only=True)
        self.assertTrue(all(j.generator.startswith("register_semantics:") for j in jobs))
        for j in jobs[:10]:
            row, reason = generate_sft.run_job(j, None, self.sources)
            self.assertEqual(reason, "")
            self.assertTrue(rs.grade(row["reference_answer"], extract_answer(row["messages"][1]["content"])))


if __name__ == "__main__":
    unittest.main()
