# FirmFix evaluation

What the scores in [RESULTS.md](RESULTS.md) measure and how they are computed. Each item points to its source in `embedded_debug/`.

## Tasks

Every task gives the model a small firmware driver that runs against a simulated chip. Hardware is reached only through `sys_read32`/`sys_write32`, time through `hal_millis`/`hal_delay_us`, and interrupts are Zephyr-style.

| Type | The model is asked to | n (test) |
|---|---|---|
| T1 | find and fix one injected bug in `driver.c`, given the symptom of a failing test | 199 |
| T2 | write a unit-test file that passes on the correct driver and catches bugged copies of it | 98 |
| T3 | classify a Cortex-M fault from a register dump and disassembly, as JSON | 60 |
| T4 | give the register values for a peripheral configuration, as JSON | 60 |
| T5 | fix a missing critical section (an interrupt race) | 1 |

## Frozen test set

- File: `ds_v1/test.jsonl`, 418 tasks from 100 items, published as the eval dataset. Every training set (`ds_v1_t2*`) shares this file; it was never regenerated.
- Split by item (`gen/build_dataset.py:split_items`):
  - Every generated item of the `can`, `dma` and `watchdog` families goes to test (`EVAL_ONLY_FAMILIES` in `gen/seeds.py`), so three peripheral families are never seen in training.
  - 15% of the other items go to test at random. Handwritten seeds stay in train.
  - A train item whose `driver.c` has a 5-token shingle Jaccard ≥ 0.5 with any test driver is dropped.
- T3 and T4 tasks come from deterministic generators (`gen/faults.py`, `gen/regs.py`) with their own seeds.

## Decontamination of the training set

`eval/decontam.py` on the submitted training set `ds_v1_t2s4/train.jsonl` (6823 rows), output `results/decontam_ds_v1_t2s4.json`:

- No training prompt is identical to a test prompt.
- Highest train–test shingle Jaccard: `driver.c` 0.438, `tests_visible.c` 0.484, T2 targets against test reference tests 0.329. All are below the 0.5 near-duplicate threshold.
- Shared simulator files score higher (`periph_model.h` 0.928, `periph.h` 0.794), as expected: they describe the register map, not the answer.
- Four public embedded benchmarks score at most 0.124 against the training code, and none of their canary strings appears:

  | Benchmark | Commit |
  |---|---|
  | Ecro/embedeval | `b67d20d8` |
  | functions-lab/EmbedGym | `8776427c` |
  | NOKHAB-Lab/LLM_4_HW-SW_Interface | `7d14683a` |
  | icip-cas/EmbedAgent | `877bae65` |

## Grading (`gen/tasks.py:grade`)

| Type | Pass rule | Score |
|---|---|---|
| T1, T5 | `driver.c` extracted, passes the banned-API check, builds with `-Werror` under ASan/UBSan, and passes **all** hidden tests | fraction of hidden tests passed |
| T2 | `tests.c` uses no banned constructs, builds, passes all its tests on the correct driver with at least 5 tests, and catches at least 60% of 10 bugged drivers | share of bugged drivers caught |
| T3 | the last `<answer>{json}</answer>` parses and `faults.grade` accepts it | 0 or 1 |
| T4 | the same, with `regs.grade` | 0 or 1 |

Extraction (`extract_file`):
1. Take the `<file name=…>` block with the asked-for name.
2. Otherwise, if exactly one `<file>` block exists, take it.
3. Otherwise, if there are no `<file>` tags at all, take the longest fenced code block.

So an untagged but correct answer still scores: the metric measures code, not format. A truncated answer usually has no closing tag and fails. Each sample records `output_tokens` and `finish_reason`, so truncation can be told apart from wrong answers.

## Sandbox (`harness/runner.py`)

Each build and run is a subprocess with `RLIMIT_CPU` 120 s, `RLIMIT_FSIZE` 64 MiB, `RLIMIT_NPROC` 4096 and a 120 s wall timeout. The runner does not cut network access. Run the eval in a container started with `--network none` after the model is downloaded, since grading executes model-written C.

## Aggregation (`eval/run_eval.py`, `eval/metrics.py`)

1. Per seed, pass@1 is computed for each task type.
2. Overall is the **macro mean over the types present**, T5 included. T5 has one task, which both Qwen3.5 rows fail, so `eval/metrics.py` also reports the T1–T4 macro, a per-task micro average and cluster-bootstrap 95% CIs over items.
3. Across seeds: mean and population std (`statistics.pstdev`), three seeds at temperature 0.6, top_p 0.95.
4. Token budget: 4096 new tokens (T3 and T4: 1536). `--reasoning_tokens` adds an allowance for models that always reason. `--no_thinking` turns Qwen3.5's thinking off, which is how both Qwen3.5 rows were scored.
5. `eval/compare_models.py` runs paired McNemar tests over task × seed between two models.

## Backends are not interchangeable

- The HF backend (`--backend hf`, transformers in the Halo image) seeds once per batch. Every trained-model result used it.
- The OpenAI backend (any OpenAI-compatible server such as vLLM) seeds once per request.

The same model and seeds give different samples on the two backends, so a model is compared only with baselines run on the same backend.

## Known weaknesses

1. T5 has one task: it adds noise and no signal. The T1–T4 macro is reported beside the overall score for that reason.
2. T3 and T4 have 60 tasks each, so one task is 1.7 points. Differences under about 5 points between single runs are not meaningful; use the paired test.
3. T1 passes only when every hidden test passes. Partial credit is in `score` but not in the headline.
4. The data recipe was selected on the test set, because there was no dev split (see [RESULTS.md](RESULTS.md)). The three eval-only families and the deterministic T3/T4 generators limit how much that selection can fit the test items.
