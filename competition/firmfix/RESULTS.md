# FirmFix results

The final record of every evaluated run. Each number points to the file it came from. Result files live outside the repository, under `results/` of the data root. Runs that did not win stay in the record with their scores.

## Submitted model

**Qwen/Qwen3.5-4B + FirmFix LoRA** (`checkpoint-1364`), trained on `ds_v1_t2s4` with `examples/sft/qwen3_5/qwen3.5-4b-firmfix-lora.yaml` on one B200 on Modal in 2266 s.

Scored on the 418 tasks of the frozen test set `ds_v1/test.jsonl` with the HF backend, non-thinking mode, temperature 0.6, top_p 0.95, seeds 0 1 2, one B200 on Modal.

| Model | Overall | T1–T4 macro | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B base | 9.35 ± 0.15 | 11.68 ± 0.19 | 42.71 | 0.68 | 1.11 | 2.22 | 0 |
| Qwen3.5-4B + FirmFix LoRA | **54.50 ± 1.23** | **68.12 ± 1.53** | 80.90 | 17.69 | 95.56 | 78.33 | 0 |

- "Overall" is `run_eval.py`'s headline: the macro mean over the five task types, T5 included with its single task.
- The T1–T4 macro leaves T5 out. Its 95% cluster-bootstrap CI is 9.96–13.43 for the base model and 62.95–72.33 after training.
- ± is the population std over the three seeds. Per-seed overall: base 9.55, 9.18, 9.31; trained 55.29, 55.43, 52.77.
- Sources: `results/qwen3.5_base/metrics.json` and `results/ds_v1_t2s4_q35/metrics.json`. `eval/metrics.py` computed them from the `s{0,1,2}.samples.jsonl` files in the same folders.
- Regrading the saved seed-0 samples with the final code gives the same verdict on all 418 tasks and the same overall score, 55.29.

## Qwen3-4B-Instruct-2507 runs (one H100 on Modal, HF backend, seeds 0 1 2)

The pipeline was developed on Qwen3-4B first. These runs chose the data recipe (`ds_v1_t2s4`) that the submitted model was then trained on.

| Run | Overall | T1 | T2 | T3 | T4 | Source |
|---|---|---|---|---|---|---|
| base | 14.37 ± 0.44 | 56.45 | 3.74 | 10.0 | 1.67 | `results/ds_v1/base-ds_v1.regraded.report.json` |
| ds_v1 | 46.49 ± 0.88 | 76.55 | 0.34 | 93.33 | 62.22 | `results/ds_v1/ds_v1-ds_v1.regraded.report.json` |
| ds_v1_t2s3 | 49.72 ± 0.11 | 77.55 | 8.84 | 91.67 | 70.56 | `results/ds_v1_t2s3/ds_v1_t2s3.report.json` |
| ds_v1_t2s4 | 51.07 ± 0.02 | 75.04 | 15.31 | 93.33 | 71.67 | `results/ds_v1_t2s4/ds_v1_t2s4.report.json` |
| ds_v1_t2s5 | 50.94 ± 0.17 | 78.39 | 16.33 | 91.67 | 68.33 | `results/ds_v1_t2s5/ds_v1_t2s5.report.json` |

- `ds_v1` is the base dataset. Each `t2sN` set adds per-function T2 rows and N rounds of T2 self-training ([PIPELINE.md](PIPELINE.md)).
- A fifth self-training round (`t2s5`) did not beat `t2s4`, so `t2s4` is the recipe.
- The recipe was chosen on the test set, because no separate dev split existed then. The Qwen3.5 run reused it unchanged, with no further selection.

**Qwen3.5 against Qwen3 on the same data.**
- The T1–T4 macro is 68.12 for Qwen3.5 and 63.84 for Qwen3, whose CI is 58.51–68.33.
- Paired over task × seed, 136 samples pass only on Qwen3.5 and 78 only on Qwen3: McNemar p ≈ 9e-5.
- By type, T1 improves at p ≈ 0.001 and T4 at p ≈ 0.012. The T2 and T3 differences are not significant.
- Qwen3 was scored on an H100 and Qwen3.5 on a B200, with the same backend and seeds.

## Reference models on the same test set (not trained)

| Model | Overall | T1–T4 macro | T1 | T2 | T3 | T4 | T5 | Source |
|---|---|---|---|---|---|---|---|---|
| Inkling-2-Mini (26B MoE), 12288-token reasoning allowance | 37.24 ± 1.22 | 46.54 ± 1.53 | 83.75 | 10.20 | 11.11 | 81.11 | 0 | `results/inkling2mini_base/metrics.json` |
| Qwen4-35B-A3B-FP8, thinking off | 33.05 | 32.97 | 82.58 | 15.99 | 2.78 | 30.56 | 33.33 | `results/qwen4_35b_a3b_base/metrics.json` |

- Both ran on the OpenAI backend with vLLM on a DGX Spark. That backend seeds per request; the HF backend seeds per batch. Read them as a rough reference, not a paired comparison.
- Both fail T3 mostly on format. Inkling-2-Mini writes a parsable `<answer>` on 26.1% of T3 samples, Qwen4 on 41 of 180.
- The trained 4B model is ahead of both on T2 and T3. Both are slightly ahead on T1, and Inkling-2-Mini is ahead on T4.
