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
- unit-testing
- white-circle-halo-competition
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
---

# FirmFix SFT data

The full training set of [taw21/firmfix-qwen3.5-4b-lora](https://huggingface.co/taw21/firmfix-qwen3.5-4b-lora), made for the **White Circle Halo Competition** (track `ft-hf`). It is called `ds_v1_t2s4` in the code.

Each row is a chat: `{messages, task_id, type, family, vendor}`. The user turn holds a small embedded C driver that runs against a simulated peripheral, and the assistant turn holds the answer.

| Type | Rows | Task | Answer |
|---|---|---|---|
| T1 | 1764 | fix an injected bug from a failure symptom | diagnosis + correct `driver.c` |
| T2 | 2061 | write unit tests that catch bugged drivers | `tests.c` |
| T3 | 1500 | classify a Cortex-M fault | JSON in `<answer>` |
| T4 | 1486 | configure peripheral registers | JSON in `<answer>` |
| T5 | 12 | fix a missing critical section | diagnosis + correct `driver.c` |

Vendors: STM32, nRF52, RP2040, ESP32.

## How it was made

1. **Items.** DeepSeek-V4-Pro wrote 323 drivers with their register maps, simulators and tests. Calls went through Nebius Token Factory (`deepseek-ai/DeepSeek-V4-Pro-0813`) and OpenRouter (`deepseek/deepseek-v4-pro`). Two more items are handwritten. An item was kept only if it builds warning-free under ASan/UBSan, passes all its tests, and its hidden tests catch enough sampled bugs. 3 near duplicates were dropped, leaving 222 items for training and 100 for [the eval](https://huggingface.co/datasets/taw21/firmfix-eval).
2. **Bugs.** 16 mutation operators inject bugs (off-by-one, wrong mask, set/clear swap, missing critical section and others). Only bugs a hidden test catches become tasks.
3. **Targets.** For T1 and T5 the target code is the item's verified driver, not a new model answer. Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`, served locally) wrote the short diagnosis that comes before the code. T3, T4 and 758 per-function T2 rows come from deterministic generators with no LLM.
4. **T2 self-training.** 1081 T2 suites were sampled from Qwen3-4B-Instruct-2507 fine-tunes on training items only, over four rounds. Tests that fail on the correct driver were dropped, and a suite was kept only if it then passed the grader.

## Decontamination

Checked with `embedded_debug/eval/decontam.py` against the eval set:

- No prompt matches an eval prompt.
- The highest 5-token shingle Jaccard with an eval driver is 0.438, and with an eval reference test 0.329; the near-duplicate threshold is 0.5.
- The CAN, DMA and watchdog families appear only in the eval.

Against four public embedded benchmarks (embedeval, EmbedGym, LLM_4_HW-SW_Interface, EmbedAgent), the highest Jaccard is 0.124 and no canary string appears.

Code: `embedded_debug/gen/` on the `work` branch of [tawheedrony/halo](https://github.com/tawheedrony/halo).
