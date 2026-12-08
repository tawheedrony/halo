"""Real bug-fix miner and example builder on a tiny local git repository with known keep/drop commits."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gen.real_bugs import build_examples, mine_commits  # noqa: E402

MINER = Path(mine_commits.__file__)
GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

HEAD = """#include <stdint.h>
#include "uart.h"

#define UART_TX_OFFSET 0x04
#define RING_SIZE 64

struct uart_ring {
    uint8_t buf[RING_SIZE];
    volatile uint32_t head;
    volatile uint32_t tail;
};

static struct uart_ring tx_ring;

void uart_init(void)
{
    tx_ring.head = 0;
    tx_ring.tail = 0;
}

"""
SEND_BUGGY = """int uart_send(const uint8_t *data, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++) {
        uint32_t next = (tx_ring.head + 1) % RING_SIZE;
        if (next == tx_ring.tail) {
            return -1;
        }
        tx_ring.buf[tx_ring.head] = data[i];
        tx_ring.head = next;
    }
    sys_write32(1, UART_TX_OFFSET);
    return 0;
}
"""
SEND_FIXED = """int uart_send(const uint8_t *data, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++) {
        unsigned int key = irq_lock();
        uint32_t next = (tx_ring.head + 1) % RING_SIZE;
        if (next == tx_ring.tail) {
            irq_unlock(key);
            return -1;
        }
        tx_ring.buf[tx_ring.head] = data[i];
        tx_ring.head = next;
        irq_unlock(key);
    }
    sys_write32(1, UART_TX_OFFSET);
    return 0;
}
"""
BIG = "\nint uart_table(int i)\n{\n    switch (i) {\n" + "".join(
    f"    case {k}: return {k * 3};\n" for k in range(30)) + "    }\n    return 0;\n}\n"
FIX_SUBJECT = "uart: fix race between uart_send and the TX interrupt"
FIX_BODY = "The ring head was updated with the TX IRQ unmasked, so the ISR could read a torn index."


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, env=GIT_ENV)


def _commit(repo: Path, files: dict[str, str], message: str) -> None:
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)


def build_repo(root: Path) -> Path:
    repo = root / "upstream"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "uploadpack.allowFilter", "true")
    _commit(repo, {"src/uart.c": HEAD + SEND_BUGGY + BIG, "README.md": "uart driver\n",
                   "LICENSE": "Permission is hereby granted, free of charge, to any person\n"}, "Initial import")
    _commit(repo, {"src/uart.c": HEAD + SEND_FIXED + BIG}, f"{FIX_SUBJECT}\n\n{FIX_BODY}\n\nSigned-off-by: t <t@x>")
    reindented = (HEAD + SEND_FIXED + BIG).replace("    tx_ring.head = 0;", "\ttx_ring.head = 0;")
    _commit(repo, {"src/uart.c": reindented}, "uart: fix uart_init sequence")
    _commit(repo, {"README.md": "uart driver; the race is fixed\n", "docs/race.txt": "x\n"},
            "docs: fix race description")
    large = reindented.replace(": return ", ": return 1 + ")
    _commit(repo, {"src/uart.c": large}, "uart: fix overflow in uart_table")
    _commit(repo, {"src/uart.c": large.replace("0x04", "0x08")}, "uart: fix wrong TX register offset")
    return repo


class MinerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        repo = build_repo(root)
        sources = {"default_exclude": ["docs/**", "**/*.md"], "sources": [
            {"name": "toy", "vendor": "toy", "url": f"file://{repo}", "branch": "main",
             "path_filters": {"include": ["src/**"], "exclude": []}, "license_spdx": "detect", "notes": ""}]}
        (root / "sources.json").write_text(json.dumps(sources))
        out = root / "candidates.jsonl"
        subprocess.run([sys.executable, str(MINER), "--sources", str(root / "sources.json"), "--cache",
                        str(root / "cache"), "--out", str(out)], check=True, capture_output=True, env=GIT_ENV)
        cls.cands = [json.loads(x) for x in out.read_text().splitlines()]
        cls.stats = json.loads(out.with_suffix(".stats.json").read_text())["sources"]["toy"]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_keeps_only_the_bug_fix(self) -> None:
        self.assertEqual([c["subject"] for c in self.cands], [FIX_SUBJECT])
        self.assertEqual(self.stats["scanned"], 5)
        self.assertEqual(self.stats["dropped_by_reason"], {
            "formatting_only": 1, "no_c_change_in_scope": 1, "too_many_lines": 1, "hunk_outside_function": 1})

    def test_extracts_before_and_after_function(self) -> None:
        cand = self.cands[0]
        (f,) = cand["files"]
        (fn,) = f["functions"]
        self.assertEqual(f["path"], "src/uart.c")
        self.assertEqual((fn["name"], fn["before"], fn["after"]), ("uart_send", SEND_BUGGY, SEND_FIXED))
        self.assertEqual(fn["before_start_line"], HEAD.count("\n") + 1)
        self.assertIn("static struct uart_ring tx_ring;", f["context"])
        self.assertIn("struct uart_ring {", f["context"])
        self.assertIn("#define RING_SIZE 64", f["context"])
        self.assertNotIn("uart_init", f["context"])
        self.assertEqual(cand["bug_category_guess"], "concurrency")
        self.assertEqual(cand["body"].split("\n")[0], FIX_BODY)
        self.assertEqual(cand["license"]["files"][0]["path"], "LICENSE")
        self.assertEqual(cand["license"]["spdx_guess"], "MIT")
        self.assertTrue(cand["license"]["spdx_is_guess"])

    def test_prompt_hides_message_and_fix(self) -> None:
        cand = self.cands[0]
        for variant in ("fix", "diff"):
            prompt = build_examples.build_prompt(cand, variant)
            self.assertIn(SEND_BUGGY.strip(), prompt)
            for leak in (FIX_SUBJECT, FIX_BODY, "irq_lock", "Signed-off-by", SEND_FIXED.strip()):
                self.assertNotIn(leak, prompt)
            self.assertFalse(build_examples.leaks(cand, prompt))
        self.assertIn(f'<file name="uart.c">\n{SEND_FIXED}</file>', build_examples.build_target(cand, "fix"))
        diff = build_examples.build_target(cand, "diff")
        self.assertIn("+        unsigned int key = irq_lock();\n", diff)
        self.assertNotIn("Signed-off-by", diff)

    def test_teacher_diagnosis_replaces_commit_message(self) -> None:
        class StubTeacher:
            def __init__(self, reply: str) -> None:
                self.reply, self.prompts = reply, []

            def chat(self, messages: list[dict], tag: str = "") -> str:
                self.prompts.append(messages[0]["content"])
                return self.reply

        cand = dict(self.cands[0])
        good = ("The send path updates the shared ring head while the UART interrupt can also touch it, so a byte "
                "queued between the read and the write of head is lost. The fix takes irq_lock() around the head "
                "update and releases it afterwards, making the update atomic with respect to the interrupt handler.")
        teacher = StubTeacher(f"<diagnosis>\n{good}\n</diagnosis>")
        text = build_examples.teacher_diagnosis(cand, teacher)
        self.assertEqual(text, good)
        self.assertIn("+        unsigned int key = irq_lock();", teacher.prompts[0])
        self.assertIn(FIX_SUBJECT, teacher.prompts[0])
        cand["teacher_diagnosis"], cand["diagnosis_source"] = text, "teacher:stub"
        (row, _) = build_examples.build_records(cand, heldout=False)
        self.assertIn(good, row["messages"][1]["content"])
        self.assertNotIn(FIX_SUBJECT, row["messages"][1]["content"])
        self.assertEqual(row["diagnosis_source"], "teacher:stub")
        for reply in ("no tags at all", "<diagnosis>too short</diagnosis>"):
            self.assertIsNone(build_examples.teacher_diagnosis(cand, StubTeacher(reply)))

    def _select(self, cands: list[dict], test_rows: list[dict], ext_files: dict[str, str]) -> tuple:
        with tempfile.TemporaryDirectory() as d:
            test_path = Path(d) / "test.jsonl"
            test_path.write_text("".join(json.dumps(r) + "\n" for r in test_rows))
            ext = Path(d) / "bench" / "repo"
            ext.mkdir(parents=True)
            for name, text in ext_files.items():
                (ext / name).write_text(text)
            return build_examples.select(cands, build_examples.load_test_index(test_path),
                                         build_examples.load_external_index([ext]))

    def test_decontam_drops_test_and_external_duplicates(self) -> None:
        cand = self.cands[0]
        test_row = {"task_id": "t/1", "prompt": f'<file name="driver.c">\n{SEND_BUGGY}</file>'}
        kept, dropped = self._select([cand], [test_row], {})
        self.assertEqual((kept, dropped[0]["reason"]), ([], "decontam_test"))
        kept, dropped = self._select([cand], [], {"x.c": SEND_FIXED.replace("key", "k")})
        self.assertEqual((kept, dropped[0]["reason"]), ([], "decontam_external"))
        kept, dropped = self._select([cand], [{"task_id": "t/2", "prompt": "<file name=\"driver.c\">\n" +
                                               BIG * 2 + "</file>"}], {"y.c": BIG})
        self.assertEqual((len(kept), dropped), (1, []))

    def test_near_duplicates_across_repos_and_holdout_keeps_variants_together(self) -> None:
        cand = self.cands[0]
        twin = {**cand, "repo": "fork", "commit": "f" * 40}
        kept, dropped = self._select([cand, twin], [], {})
        self.assertEqual([c["repo"] for c in kept], ["toy"])
        self.assertEqual([d["reason"] for d in dropped], ["near_duplicate"])
        held = build_examples.build_records(cand, heldout=True)
        self.assertEqual([r["variant"] for r in held], ["fix", "diff"])
        self.assertTrue(all("messages" not in r and r["provenance"]["commit"] == cand["commit"] for r in held))
        rows = build_examples.build_records(cand, heldout=False)
        self.assertTrue(all(r["type"] == "R" and r["verification_tier"] == "C"
                            and r["verification_result"] == "not_executed" for r in rows))

    def test_second_fix_of_same_function_is_kept_in_the_same_split_group(self) -> None:
        cand = self.cands[0]
        fn = cand["files"][0]["functions"][0]
        later_fn = {**fn, "before": SEND_FIXED, "after": SEND_FIXED.replace("% RING_SIZE", "& (RING_SIZE - 1u)")}
        later = {**cand, "commit": "e" * 40, "files": [{**cand["files"][0], "functions": [later_fn]}]}
        unrelated = {**cand, "commit": "d" * 40, "files": [{**cand["files"][0], "path": "src/other.c"}]}
        kept, dropped = self._select([cand, later], [], {})
        self.assertEqual((len(kept), dropped), (2, []))
        groups = build_examples.holdout_groups([cand, later, unrelated])
        self.assertEqual(groups[cand["commit"]], groups[later["commit"]])
        self.assertNotEqual(groups[cand["commit"]], groups[unrelated["commit"]])


class ParseCTest(unittest.TestCase):
    def test_conditional_braces_and_extern_c(self) -> None:
        src = ('#ifdef __cplusplus\nextern "C" {\n#endif\nstatic int f(char c)\n{\n#if A\n    if (c == \'{\') {\n'
               "#else\n    if (c == '}') {\n#endif\n        return 1;\n    }\n    return 0; /* } */\n}\n"
               'void g(void) { const char *s = "}"; }\n#ifdef __cplusplus\n}\n#endif\n')
        funcs, _ = mine_commits.parse_c(src)
        self.assertEqual([(f.name, f.start, f.end) for f in funcs], [("f", 4, 14), ("g", 15, 15)])


if __name__ == "__main__":
    unittest.main()
