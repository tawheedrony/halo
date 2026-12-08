# FirmFix evaluation audit (Phase 0.5)

What the scores in `PROGRESS.md` measure, read from the code on 2026-12-07. Each item points to its source.

## Frozen test set

- File: `ds_v1/test.jsonl` from the data bundle (`firmfix_data_v1.tgz`, sha256 `258be478…f669`). It has 418 tasks:

  | Type | n |
  |---|---|
  | T1 | 199 |
  | T2 | 98 |
  | T3 | 60 |
  | T4 | 60 |
  | T5 | 1 |

  Every later dataset (`ds_v1_t2*`) shares this file; it is never regenerated.
- Split (`gen/build_dataset.py:split_items`):
  - Every non-handwritten item of the `can`, `dma` and `watchdog` families goes to test. These are `EVAL_ONLY_FAMILIES` (`gen/seeds.py`).
  - 15% of the other items go to test at random. Handwritten seeds always stay in train.
  - Train items whose `driver.c` has a shingle Jaccard ≥ 0.5 with any test driver are dropped.
- Decontamination (`results/decontam_ds_v1_t2.json`):
  - No identical prompts.
  - Train–test max Jaccard on `driver.c` is 0.438.
  - T2 targets vs test references: max 0.329.
  - Shared scaffolding files score higher (`periph_model.h` 0.928, `periph.h` 0.794), as expected: they are the simulator, not the answer.
  - External benchmarks (embedeval cases, EmbedGym, LLM_4_HW-SW) all score ≤ 0.124 against our training data. No canaries were found.

## Grading (`gen/tasks.py:grade`)

| Type | Pass rule | Score |
|---|---|---|
| T1, T5 (fix the driver) | `driver.c` extracted, passes the policy check, builds, and passes **all** hidden tests | fraction of hidden tests passed |
| T2 (write tests) | `tests.c` uses no banned constructs, builds, passes all on the correct driver with ≥ 5 tests, and kills ≥ 60% of 10 mutants | mutation kill rate; the per-mutant `kill_vector` is recorded |
| T3 (classify fault) | the last `<answer>{json}</answer>` parses and `faults.grade` accepts it | 0/1 |
| T4 (register semantics) | the same, with `regs.grade` | 0/1 |

Extraction (`extract_file`):
1. Take the `<file name=…>` block with the asked-for name.
2. Otherwise, if exactly one `<file>` block exists, take that block.
3. Otherwise, if there are no `<file>` tags at all, take the longest fenced block.

So an untagged but correct answer still scores, and the metric measures code rather than format.

A truncated answer usually has no closing tag or fence. It then fails as "no <file>" or "no parsable <answer>". `run_eval` now records `output_tokens` and `finish_reason` per sample, so truncation can be counted separately from wrong answers.

## Sandbox (`harness/runner.py`)

- Each build and run is a subprocess with these limits:
  - `RLIMIT_CPU` 120 s
  - `RLIMIT_FSIZE` 64 MiB
  - `RLIMIT_NPROC` 4096
  - a 120 s wall timeout per `build_and_test` call
- Network isolation is not enforced by the runner. The runner's docstring expects a container started with `--network none` for that.
  - On a bare host, generated C runs with the host's network.
  - On the H100 box, run grading inside a `--network none` container (`cluster/eval.sh` does this), since it executes model output.

## Aggregation (`eval/run_eval.py`)

1. Per seed, pass@1 is computed for each type.
2. Overall = **macro mean over the types present**, so it includes T5 with n = 1. That one task has always failed, so every reported overall is pulled down by 1/5 of the gap.
   - Example: ds_v1_t2s4 reports 51.07 overall; its T1–T4 macro is about 63.8.
   - The new `eval/metrics.py` reports both: the old definition for continuity and a T1–T4 macro plus a micro (per-task) average.
3. Across seeds: mean and `statistics.pstdev` (population std, percentage points). Three seeds at temperature 0.6, top_p 0.95.
4. Token budget: 4096 new tokens (T3/T4: 1536). `--reasoning_tokens` adds an allowance for models that always reason (Inkling-2-Mini: +12288). Comparisons across models with different allowances state that allowance.

## Backends are not interchangeable

- The HF backend (`--backend hf`, used for all Modal results so far) seeds once per batch.
- The OpenAI backend (vLLM, used on the Sparks and planned for the H100s) seeds once per request.

Same model, same seeds, different samples. A model must be compared to baselines run on the same backend. Plan: re-run the base Qwen3-4B and ds_v1_t2s4 on vLLM first on the H100s (experiment E02 in `RUNBOOK_4xH100.md`), then compare everything new against those numbers.

## External benchmark: embedeval

- Source: `Ecro/embedeval` at commit `b67d20d8`, Apache-2.0.
- Scenario: bugfix, 648 cases, temperature 0, one sample, pass@1.
- Our patch (`cluster/embedeval_patch.py`) changes only plumbing:
  - cost 0
  - configurable `max_tokens`
  - 1800 s timeout
  - parallel prefetch
- It does not touch cases or graders.
- `cluster/embedeval.sh` runs it with host networking, because the container pip-installs embedeval at start. Unlike our own grading, it is not network-isolated.
- Significance: McNemar on paired cases. ds_v1_t2s4 vs base gave p ≈ 0.007 (64 base-only passes vs 36 fine-tune-only), i.e. a real regression.

## Known weaknesses to fix or report

1. T5 has n = 1: it adds noise and no signal. Either grow T5 in the next frozen set or report the T1–T4 macro as the headline (decision for the writeup; both numbers are kept).
2. The T3 and T4 test sets have only 60 tasks each: one task is 1.7 pp. Differences under about 5 pp between single runs are not meaningful; use the paired comparison in `eval/compare_models.py`.
3. T1 pass requires all hidden tests. Partial credit is in `score` but not in the headline.
4. There is no dev split yet. Every checkpoint choice so far was made on test. `gen/build_dev_split.py` carves a dev set from the train items (not from test), and from now on checkpoint and mix selection use dev only; test is read once per finished experiment.
