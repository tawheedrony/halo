# FirmFix

Team lead: @tawheedrony

FirmFix fine-tunes Qwen3.5-4B with Halo to debug and test small embedded C drivers. On 418 held-out executable tasks, pass@1 rises from 9.35 to 54.50 (macro over five task types, 3 seeds). Every task is graded by compiling the model's code and running hidden tests, or by exact match.

## Why

Firmware bugs are hard for general models. The code talks to hardware registers, and a wrong mask, a swapped set/clear or a missing interrupt lock gives no error, only wrong behaviour. Such answers are also cheap to check automatically when the hardware is simulated. That makes the task a good target for a small model trained on verified data.

## What the model does

Each task gives a driver for an STM32, nRF52, RP2040 or ESP32 peripheral. The driver runs against a register-level simulator, with hardware reached only through `sys_read32`/`sys_write32`.

| Type | Task |
|---|---|
| T1 | fix an injected bug, given the symptom of a failing test |
| T2 | write a unit-test file that passes on the correct driver and catches bugged copies of it |
| T3 | classify a Cortex-M fault from a register dump and disassembly |
| T4 | give register values for a peripheral configuration |
| T5 | fix a missing critical section (an interrupt race) |

## Method

1. **Verified items.** DeepSeek-V4-Pro writes a peripheral's register map, simulator, driver, visible tests and hidden tests. An item is kept only if it builds under ASan/UBSan with `-Werror`, passes all its tests, and its hidden tests catch enough injected bugs. 325 items passed (two of them handwritten); 3 near duplicates were dropped.
2. **Split by item.** 100 items go to test, including every item of three families (CAN, DMA, watchdog) that training never sees. Train drivers with a shingle Jaccard ≥ 0.5 to any test driver are dropped.
3. **Tasks from mutation.** 16 mutation operators inject bugs; only bugs a hidden test catches become T1/T5 tasks. T2 asks for tests and grades them by how many of 10 bugged drivers they catch. T3 and T4 come from deterministic generators.
4. **Targets.** For T1 and T5 the answer is a short diagnosis, written by Inkling-2-Mini, followed by the item's verified driver. T2 targets are the item's own tests plus one row per driver function.
5. **T2 self-training.** T2 was the weakest type, at 0.34% after the first fine-tune. The fine-tuned model wrote test suites for training items. Tests that fail on the correct driver were dropped, and a suite was kept only if it then passed the grader. Four rounds added 1081 suites. Together with one T2 row per driver function, they raised T2 on Qwen3-4B from 0.34% to 15.31%; a fifth round did not help.
6. **Training.** Halo SFT with LoRA (r 64, α 128) on attention, MLP and Gated DeltaNet projections. 2 epochs on 6823 rows, learning rate 1e-4, packed 8192-token rows, one B200, 38 minutes. Halo 1.3.0 as shipped; the work adds a recipe and changes no Halo code.

The recipe was developed on Qwen3-4B-Instruct-2507 and then moved, unchanged, to Qwen3.5-4B. On the same data Qwen3.5 scored higher (T1–T4 macro 68.12 against 63.84, paired McNemar p ≈ 9e-5).

## Results

418 tasks, pass@1 in %, mean ± std over seeds 0 1 2, temperature 0.6, top_p 0.95, thinking off, transformers backend on one B200:

| Model | Overall | T1–T4 macro | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | 9.35 ± 0.15 | 11.68 | 42.71 | 0.68 | 1.11 | 2.22 | 0 |
| Qwen3.5-4B + FirmFix | **54.50 ± 1.23** | **68.12** | 80.90 | 17.69 | 95.56 | 78.33 | 0 |

- T5 has a single task, so the T1–T4 macro is given beside the overall score. Its 95% bootstrap CI after training is 62.95–72.33.
- As a reference, two larger untrained models scored on the same tasks through vLLM: Inkling-2-Mini (26B MoE) gets 37.24 overall and Qwen4-35B-A3B gets 33.05. Both beat the 4B model slightly on T1 and fail T3 mostly on answer format.

## Reproduce

All commands run from a checkout of the `work` branch of [tawheedrony/halo](https://github.com/tawheedrony/halo), inside the Halo image.

```bash
# score the base model and the fine-tune (one GPU)
python embedded_debug/eval/run_eval.py --model Qwen/Qwen3.5-4B --data taw21/firmfix-eval --no_thinking --seeds 0 1 2 --out /tmp/base
python embedded_debug/eval/run_eval.py --model Qwen/Qwen3.5-4B --adapter taw21/firmfix-qwen3.5-4b-lora \
    --data taw21/firmfix-eval --no_thinking --seeds 0 1 2 --out /tmp/firmfix
# train (one B200)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py \
    examples/sft/qwen3_5/qwen3.5-4b-firmfix-lora.yaml --report_to=none
```

Grading compiles and runs model-written C, so run it in a container without network access. The data pipeline and the eval rules are in `competition/firmfix/PIPELINE.md` and `EVALUATION.md`.

## Limits

- The drivers are small, single-file and simulated; nothing ran on hardware or a vendor HAL.
- T2 remains hard: fewer than one suite in five meets the mutation bar.
- Regression on general tasks was not measured.
- The data recipe was chosen on the test set, since there was no dev split.

## Third-party models and data

| What | Version | Used for |
|---|---|---|
| Qwen/Qwen3.5-4B | `851bf6e8` | base model |
| Qwen/Qwen3-4B-Instruct-2507 | `cdbee75f` | development base; its fine-tunes sampled T2 self-training suites |
| DeepSeek-V4-Pro | `deepseek-ai/DeepSeek-V4-Pro-0813` (Nebius), `deepseek/deepseek-v4-pro` (OpenRouter) | writing items |
| thinkingmachines/Inkling-2-Mini | `fcd43a42` | diagnosis text; reference score |
| Qwen/Qwen4-35B-A3B-FP8 | not recorded | reference score |
| embedeval, EmbedGym, LLM_4_HW-SW_Interface, EmbedAgent | pinned commits in `EVALUATION.md` | decontamination checks only |

Released: [taw21/firmfix-qwen3.5-4b-lora](https://huggingface.co/taw21/firmfix-qwen3.5-4b-lora), [taw21/firmfix-sft](https://huggingface.co/datasets/taw21/firmfix-sft), [taw21/firmfix-eval](https://huggingface.co/datasets/taw21/firmfix-eval).

## Platforms used

- **Modal:** every training and transformers-backend eval run, and T2 self-training sampling. From the run logs, at least 39.75 GPU-hours (lower bound: start-up and model loading are not counted).
  - H100, 36.53 h: 11 Qwen3 training runs, 25 eval containers, 24 self-training sampling containers.
  - B200, 3.23 h: 2 Qwen3.5 training runs, 6 eval containers.
- **Nebius Token Factory:** DeepSeek-V4-Pro wrote 289 of the 322 items used. 2458 calls, 43.5M prompt and 24.6M completion tokens.
- **OpenRouter:** DeepSeek-V4-Pro wrote 32 items in the first generation runs and pilots. 514 calls, 6.9M prompt and 5.3M completion tokens, $7.73.
- **Local (DGX Spark):** Inkling-2-Mini served with vLLM for diagnosis text and its reference score; Qwen4-35B-A3B for its reference score.
