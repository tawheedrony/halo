---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- embedded
- firmware
- c
- debugging
- benchmark
- white-circle-halo-competition
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: test
    path: test.jsonl
---

# FirmFix eval

The frozen test set of FirmFix, made for the **White Circle Halo Competition** (track `ft-hf`): 418 executable tasks from 100 embedded C drivers that never appear in [the training data](https://huggingface.co/datasets/taw21/firmfix-sft).

| Type | n | Task | Graded by |
|---|---|---|---|
| T1 | 199 | fix an injected bug in `driver.c` from a failure symptom | build under ASan/UBSan, all hidden tests pass |
| T2 | 98 | write `tests.c` | passes on the correct driver with ≥ 5 tests and catches ≥ 60% of 10 bugged drivers |
| T3 | 60 | classify a Cortex-M fault | exact match of the `<answer>` JSON |
| T4 | 60 | give register values for a configuration | exact match of the `<answer>` JSON |
| T5 | 1 | fix a missing critical section | as T1 |

Each row holds `task_id`, `type`, `item_id`, `family`, `vendor`, `prompt`, `reference` and `grading`. The last two are JSON strings: the reference answer, and what the grader needs (driver sources, hidden tests, bugged drivers).

The CAN, DMA and watchdog families appear only here. The split, the decontamination and the grading rules are documented in `competition/firmfix/EVALUATION.md`.

## Score a model

From a checkout of the `work` branch of [tawheedrony/halo](https://github.com/tawheedrony/halo), in the Halo image:

```bash
python embedded_debug/eval/run_eval.py --model <hub id> [--adapter <hub id>] --data taw21/firmfix-eval \
    --seeds 0 1 2 --out /tmp/firmfix_eval
```

Grading compiles and runs model-written C. Run it in a container with no network access.

| Model | Overall | T1–T4 macro |
|---|---|---|
| Qwen3.5-4B (thinking off) | 9.35 ± 0.15 | 11.68 |
| Qwen3.5-4B + [FirmFix LoRA](https://huggingface.co/taw21/firmfix-qwen3.5-4b-lora) | 54.50 ± 1.23 | 68.12 |
