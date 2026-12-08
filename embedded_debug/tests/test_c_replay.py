"""Tests for gen.c_replay: prompt-list parsing, the compile filter and prompt dedupe/decontamination."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gen.build_dataset import _shingles  # noqa: E402
from gen.c_replay import check_answer, dedupe_prompts, parse_prompt_list  # noqa: E402
from gen.real_bugs.build_examples import ShingleIndex  # noqa: E402

GOOD = "Here it is:\n```c\n#include <stdint.h>\nuint32_t set_bits(uint32_t r, uint32_t m) { return r | m; }\n```\n"
LONG = ("Write a C function uint16_t crc16_ccitt(const uint8_t *buf, size_t len) that computes the CRC-16/CCITT-FALSE "
        "checksum of a buffer bit by bit, without a lookup table, starting from 0xFFFF.")


class CReplayTest(unittest.TestCase):
    def test_parse_prompt_list(self):
        reply = 'Sure:\n["Write a function that clears bit n of a 32-bit register value safely.", "too short", 3]'
        self.assertEqual(parse_prompt_list(reply), ["Write a function that clears bit n of a 32-bit register value safely."])
        self.assertEqual(parse_prompt_list("no list here"), [])
        self.assertEqual(parse_prompt_list("[not json"), [])

    def test_check_answer(self):
        self.assertIsNone(check_answer(GOOD))
        self.assertEqual(check_answer("Just prose, no code."), "no_code_block")
        self.assertEqual(check_answer("```c\nint f(void) { return undeclared_name; }\n```"), "does_not_compile")
        self.assertEqual(check_answer("```c\n#include \"stm32f4xx_hal.h\"\nint f(void);\n```"), "does_not_compile")
        self.assertEqual(check_answer(GOOD + "```c\nint g(void) {"), "unclosed_block")

    def test_dedupe_prompts(self):
        test_index, ext_index = ShingleIndex(), ShingleIndex()
        test_index.add("test:0", _shingles(LONG))
        other = ("Implement a lock-free single-producer single-consumer queue of uint8_t with a power-of-two capacity, "
                 "safe to use between one interrupt handler and the main loop.")
        prompts = [{"task_id": "a", "prompt": LONG}, {"task_id": "b", "prompt": other},
                   {"task_id": "c", "prompt": other + " "}]
        kept, dropped = dedupe_prompts(prompts, test_index, ext_index)
        self.assertEqual([p["task_id"] for p in kept], ["b"])
        self.assertEqual(dict(dropped), {"decontam_test": 1, "near_duplicate": 1})


if __name__ == "__main__":
    unittest.main()
