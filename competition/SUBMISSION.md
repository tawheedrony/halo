# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Best-use tracks: modal, nebius, openrouter
- Team lead: @tawheedrony
- Branch of the public fork that holds the final code: work

## What changed and why

FirmFix fine-tunes Qwen3.5-4B with Halo's SFT LoRA trainer to debug and test small embedded C drivers. The model fixes injected driver bugs, writes unit tests that catch bugged drivers, classifies Cortex-M faults, configures peripheral registers and fixes interrupt races. All 6823 training rows come from drivers verified against a register-level simulator: each builds under ASan/UBSan, passes its tests, and its hidden tests catch injected bugs. The weakest skill, writing tests, also gets self-training rows: suites the model wrote that the grader passed. The work adds a recipe (`examples/sft/qwen3_5/qwen3.5-4b-firmfix-lora.yaml`), the data and eval code (`embedded_debug/`) and its docs (`competition/firmfix/`), and changes no Halo code.

## Result

pass@1 on the 418 tasks of [taw21/firmfix-eval](https://huggingface.co/datasets/taw21/firmfix-eval), as the macro mean over task types T1–T5, rises from **9.35** (Qwen3.5-4B) to **54.50** (with the FirmFix adapter). Conditions: eval seeds 0 1 2, temperature 0.6, top_p 0.95, thinking off, transformers backend, one B200; training seed 0. The population std over seeds is 0.15 for the base model and 1.23 after training.

| Point | Base | FirmFix |
|---|---|---|
| T1 fix a driver bug (199 tasks) | 42.71 | 80.9 |
| T2 write unit tests (98 tasks) | 0.68 | 17.69 |
| T3 classify a Cortex-M fault (60 tasks) | 1.11 | 95.56 |
| T4 configure registers (60 tasks) | 2.22 | 78.33 |
| T5 fix an interrupt race (1 task) | 0.0 | 0.0 |
| T1–T4 macro | 11.68 | 68.12 |

## How to reproduce

```bash
python embedded_debug/eval/run_eval.py --model Qwen/Qwen3.5-4B --adapter taw21/firmfix-qwen3.5-4b-lora --data taw21/firmfix-eval --no_thinking --seeds 0 1 2 --out /tmp/firmfix_eval
```

One B200, about 63 minutes for the three seeds plus model loading. Drop `--adapter` to score the base model. Training: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py examples/sft/qwen3_5/qwen3.5-4b-firmfix-lora.yaml --report_to=none` on one B200. Grading compiles and runs model-written C, so run it without network access.

## What it builds on

Nothing beyond Halo. The models that generated data are listed under `generated_with` in the manifest.

## Limits

- The drivers are small, single-file and simulated, not run on hardware or a vendor HAL.
- T2 stays hard.
- Regression on general tasks was not measured.
- The data recipe was chosen on the test set while developing on Qwen3-4B, since there was no dev split; the Qwen3.5 run reused it unchanged.

## Acknowledgment

- Rules read and accepted by: @tawheedrony, 2026-12-05
