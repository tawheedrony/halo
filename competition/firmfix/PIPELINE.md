# FirmFix pipeline

How the training data, the eval and the model are made, and where each step lives. Code is in `embedded_debug/`; data lives outside the repository and is published on Hugging Face (`taw21/firmfix-sft`, `taw21/firmfix-eval`).

```
 gen/llm.py      teacher client: OpenRouter, Nebius Token Factory or any local OpenAI-compatible server
      |
 gen/seeds.py    Stage A: peripheral spec -> item (periph.h, periph_model.{h,c}, driver.{h,c},
      |          tests_visible.c, tests_hidden.c). Kept only if it builds warning-free under ASan/UBSan,
      |          passes all its tests, and its hidden tests catch enough sampled bugs (harness/runner.py)
      v
 items ------->  gen/mutate.py  16 mutators -> Mutant(bug_class, description, line, source)
      |               |
      |               v
      |          gen/tasks.py   keep the mutants a hidden test catches; build T1 / T5 fix tasks and
      |                         T2 write-tests tasks; grade() scores any answer
      |          gen/regs.py    T4: 10 deterministic register-configuration generators (STM32, nRF52, RP2040, ESP32)
      |          gen/faults.py  T3: deterministic Cortex-M fault dumps (v7-M and v6-M)
      v
 gen/build_dataset.py   split by item, near-duplicate drop, teacher diagnosis text for T1/T5 targets,
      |                 SFT rows {messages, task_id, type, family, vendor}; test rows in eval format
      +--> gen/augment_t2.py       per-function T2 rows (one TEST per function of the driver)
      +--> gen/t2_selftrain.py     sample T2 suites from the fine-tuned model on train items, drop the
      |                            TESTs that fail on the correct driver, keep a suite if it then grades pass
      +--> gen/merge_selftrain.py  merge self-training rounds, newest first, at most 6 per item
      v
 examples/sft/qwen3_5/qwen3.5-4b-firmfix-lora.yaml   Halo SFT LoRA recipe (scripts/training/sft.py)
 modal_app.py    the same training and eval on Modal, in the public Halo image
 eval/run_eval.py, eval/metrics.py, eval/compare_models.py, eval/decontam.py   scoring ([EVALUATION.md](EVALUATION.md))
```

## Training data

`ds_v1_t2s4`, 6823 rows:

| Type | Rows | Target |
|---|---|---|
| T1 | 1764 | diagnosis text + the correct `driver.c` |
| T2 | 2061 | 222 reference test files, 758 per-function rows, 1081 self-training suites (195 items, rounds 1–4) |
| T3 | 1500 | the fault classification JSON |
| T4 | 1486 | the register-values JSON |
| T5 | 12 | diagnosis text + the correct `driver.c` |

- Items: 325 generated and verified, 3 dropped as near duplicates, 222 used in train and 100 in test.
  - 289 of the train and test items were written by DeepSeek-V4-Pro on Nebius Token Factory and 32 by DeepSeek-V4-Pro on OpenRouter. One train item is handwritten.
- Diagnosis text for T1 and T5 was written by Inkling-2-Mini served locally. Only the correct code is taken from the item, never from a model.
- T3, T4 and the per-function T2 rows are deterministic code with no LLM.
- The self-training T2 suites were sampled from Qwen3-4B-Instruct-2507 fine-tunes on train items only (rounds 2–4 on Modal H100) and kept only when the grader passed them.

## Training

`examples/sft/qwen3_5/qwen3.5-4b-firmfix-lora.yaml` on one B200, with Halo 1.3.0 as shipped (no change to Halo's code):

- LoRA r 64, α 128, dropout 0.05, on the attention, MLP and Gated DeltaNet projections.
- 2 epochs, learning rate 1e-4 cosine, batch 2 × gradient accumulation 2, 8192-token packed rows, seed 0.
- 1364 steps, 2266 s, final train loss 0.0866.
- Qwen3.5's native template writes an empty think block before every reply, the same block a prompt with thinking off ends with, so training and eval see one format.
- At `base_commit`, Qwen3.5 trains on Blackwell only: on Hopper the image's Triton miscompiles the gated delta rule backward. The `competition` branch fixed this later (Dec 2); this work did not merge that fix.

## Reproduce

```bash
# score a model (Halo image, one GPU, from the repository root)
python embedded_debug/eval/run_eval.py --model Qwen/Qwen3.5-4B --adapter taw21/firmfix-qwen3.5-4b-lora \
    --data taw21/firmfix-eval --no_thinking --seeds 0 1 2 --out /tmp/firmfix_eval
# train (Halo image, one B200)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py \
    examples/sft/qwen3_5/qwen3.5-4b-firmfix-lora.yaml --report_to=none
# regenerate items (needs a teacher endpoint and its key)
python embedded_debug/gen/seeds.py --out <dir> --n 10 --provider nebius --model deepseek-ai/DeepSeek-V4-Pro-0813
```

Drop `--adapter` to score the base model.
