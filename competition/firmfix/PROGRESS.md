# FirmFix progress

The milestone log for the execution plan. Every number links to the file it came from. A run that failed or was dropped stays in the log with its reason. Results live under `$FIRMFIX_DATA/results/` (Sparks: `/home/tawheed/exp/halo/data/results/`) and in `embedded_debug/experiments/registry.jsonl`.

## Status on 2026-12-07

| Phase | State |
|---|---|
| 0 Repository audit | done: [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md) |
| 0.5 Evaluation audit | done: [EVAL_AUDIT.md](EVAL_AUDIT.md) |
| Freeze artifacts | done: data bundle `firmfix_data_v1.tgz` (sha256 `258be478…f669`) on the Modal volume `firmfix` |
| Dev split | done and frozen: `firmfix_dev_v1.tgz` (sha256 `5496ed3d…a15d`), 25 items, 135 tasks |
| Metrics, registry, manifests | code ready (`eval/metrics.py`, `eval/compare_models.py`, `eval/manifest.py`, `experiments/registry.py`) |
| Knowledge data (type K) | pipeline ready (`gen/knowledge/`); generation needs a teacher, runbook step 4; K eval tasks are graded by run_eval |
| Real firmware bugs (type R) | miner ready (`gen/real_bugs/`); runbook step 5 |
| General C replay (type C) | builder ready (`gen/c_replay.py`); runbook step 6 |
| E03, E04 | configs ready; train on the H100s |
| 4×H100 setup | [RUNBOOK_4xH100.md](RUNBOOK_4xH100.md), scripts in `embedded_debug/cluster/` |

## Results so far (frozen `ds_v1/test.jsonl`, HF backend on Modal H100, seeds 0 1 2)

"Overall" is the old macro over T1–T5 (T5 has n = 1 and always fails). See [EVAL_AUDIT.md](EVAL_AUDIT.md) for why the T1–T4 macro is reported from now on.

| Run | Overall | T1 | T2 | T3 | T4 | Source |
|---|---|---|---|---|---|---|
| E00 base Qwen3-4B-Instruct-2507 | 14.37 ± 0.44 | 56.45 | 3.74 | 10.0 | 1.67 | `results/ds_v1/base-ds_v1.regraded.report.json` |
| E01 ds_v1 | 46.49 ± 0.88 | 76.55 | 0.34 | 93.33 | 62.22 | `results/ds_v1/ds_v1-ds_v1.regraded.report.json` |
| ds_v1_t2s3 | 49.72 ± 0.11 | 77.55 | 8.84 | 91.67 | 70.56 | `results/ds_v1_t2s3/ds_v1_t2s3.report.json` |
| **E02 ds_v1_t2s4** | **51.07 ± 0.02** | 75.04 | 15.31 | 93.33 | 71.67 | `results/ds_v1_t2s4/ds_v1_t2s4.report.json` |
| ds_v1_t2s5 | 50.94 ± 0.17 | 78.39 | 16.33 | 91.67 | 68.33 | `results/ds_v1_t2s5/ds_v1_t2s5.report.json` |

The ds_v1_t2s5 run (a fifth self-training round) did not beat t2s4, so t2s4 stays the reference.

### Embedeval bugfix (648 cases, temperature 0, pass@1)

| Model | pass@1 |
|---|---|
| base Qwen3-4B | 48.3 |
| ds_v1 | 44.6 |
| ds_v1_t2s3 | 42.44 |
| ds_v1_t2s4 | 43.98 |
| Inkling-2-Mini (reference, 26B MoE) | 76.54 |
| Qwen4-35B-A3B-FP8 (reference, 35B MoE) | 86.27 |

Our fine-tunes lose about 4 points on embedeval: 64 cases only base solves vs 36 only t2s4 solves, McNemar p ≈ 0.007. E04 adds general-C replay and real bugs to address this; embedeval is checked for every P0 experiment.

### Reference models (not submission candidates)

- Inkling-2-Mini (26B MoE), base, OpenAI backend with a 12288-token reasoning allowance, local vLLM on this Spark, seeds 0 1 2:
  - T1 83.75 ± 0.95, T2 10.20 ± 0.83, T3 11.11 ± 2.83, T4 81.11 ± 3.42, T5 0.
  - Overall 37.24 ± 1.22 (CI 32.61–40.82); T1–T4 macro 46.54 ± 1.53 (CI 40.76–51.02).
  - T3 fails mostly on format: the `<answer>` parse rate is 26.1% (T4 98.9%).
  - Against our Qwen3.5 SFT (T1–T4 68.12) it is ahead on T1 (83.75 vs 80.90) and T4 (81.11 vs 78.33), and far behind on T2 (10.20 vs 17.69) and T3 (11.11 vs 95.56).
  - Source: `results/inkling2mini_base/metrics.json`.
- Qwen4-35B-A3B-FP8, base, thinking off, OpenAI backend (vLLM on the worker Spark), seeds 0 1 2:
  - T1 82.58 ± 0.63, T2 15.99 ± 1.27, T3 2.78 ± 0.79, T4 30.56 ± 3.93, T5 33.33 (the one task passed on seed 1).
  - Overall 33.05; T1–T4 macro 32.97.
  - T3 fails mostly on format: 139 of 180 samples give no parsable `<answer>`.
  - Embedeval bugfix 86.27, the best of any model run. This makes it the preferred teacher (runbook step 3).
  - Sources: `results/qwen4_35b_a3b_base/metrics.json` and `results/embedeval/bugfix_qwen4.results.json`.
- Qwen3.5-4B base, no thinking, HF backend on Modal B200, seeds 0 1 2:
  - T1 42.71 ± 0.71, T2 0.68, T3 1.11, T4 2.22, T5 0.
  - Overall 9.35 ± 0.15; T1–T4 macro 11.68.
  - That is below base Qwen3-4B (14.37) on every type except T4. Source: `results/qwen3.5_base/s{0,1,2}.report.json`.
- **Qwen3.5-4B trained on ds_v1_t2s4** (same data and recipe as E02; Modal B200; checkpoint-1364; HF backend; seeds 0 1 2):
  - T1 80.90 ± 1.88, T2 17.69 ± 3.15, T3 95.56 ± 0.79, T4 78.33 ± 1.36, T5 0.
  - Overall 54.50 ± 1.23; T1–T4 macro 68.12 (95% CI 62.95–72.33). E02 on Qwen3-4B has 63.84 (58.51–68.33).
  - Paired over task × seed against E02: 136 tasks pass only on Qwen3.5 and 78 only on Qwen3, McNemar p ≈ 9e-5. By type: T1 p ≈ 0.001, T4 p ≈ 0.012, T2 and T3 not significant.
  - Caveat: E02 was scored on an H100 and this run on a B200. Both used the same backend and seeds, but GPU kernels may differ.
  - Source: `results/ds_v1_t2s4_q35/s{0,1,2}.report.json`.
  - Embedeval for this adapter has not been run yet.
  - Qwen3.5 cannot train on Hopper with the current image, see [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md).

## Deviations from the plan

- Paths: code lives under `embedded_debug/` rather than the plan's layout; the mapping is in [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md).
- All checkpoint choices up to E02 were made on test, because no dev split existed. From E03 on, selection uses dev only.
- Grading on the Sparks and Modal ran without network isolation; the H100 scripts grade on an internal Docker network.

## Milestone log

Append one entry per milestone, newest last:

```
### <date> <milestone>
- What changed:
- Result (with source path):
- Decision:
- Failed or dropped runs and why:
```

### 2026-12-08 Setup for the 4×H100 run
- What changed:
  - Dev split built and frozen as a second bundle.
  - The metrics, registry, mix builder, and K/R/C data pipelines were added, along with 91 unit tests.
  - Eval grading runs in a container with no network.
  - The plan is in [RUNBOOK_4xH100.md](RUNBOOK_4xH100.md).
- Result:
  - `mixes/E02d.json` (t2s4 minus dev items) gives 6394 rows, about 4.17M estimated tokens.
  - 429 rows were dropped as dev items; none matched a test item or prompt.
- Decisions:
  - **T5 rows go to the dev split.** The dev split takes 8 of the 12 T5 training rows; only 13 train items have a T5 mutant that the hidden tests catch. The 12 dev T5 tasks give a usable T5 signal where test has one task, at the cost of 8 training rows out of 6823.
  - **The dev split ships frozen** rather than being rebuilt on the H100 host. Building it depends on mutant-detection runs under interrupt load, which can vary between machines.
  - **E03 onward compare with E02d on dev.** E02 trained on the dev items, so its dev score is not held out.
- Not done yet:
  - Real-bug diagnoses default to the cleaned commit message, which is thin. The runbook has the teacher rewrite them (`--teacher-model`).
  - Knowledge `sources.json` lists external documentation with licenses marked "unverified". No excerpts from them are used until each license is checked.
