# FirmFix repository audit

State of the FirmFix code on branch `work` on December 8, 2026 (Phase 0.1 of the development plan). FirmFix code lives in `embedded_debug/`; data lives outside the repository (see [Data](#data)).

## Deviations from the plan's paths

The plan proposes `docs/`, `PROGRESS.md`, `MODEL_CARD.md` and `DATASET_CARD.md` at the root and new top-level folders (`verification/`, `retrieval/`, `agent/`, `benchmarks/`). This repository allows markdown only in `agent-docs/`, `human-docs/`, `skills/` and `competition/`, and keeps project code in one package. So:

| Plan path | Where it lives |
|---|---|
| `docs/repository_audit.md`, `PROGRESS.md`, eval audit, runbook | `competition/firmfix/*.md` |
| `MODEL_CARD.md`, `DATASET_CARD.md` | the Hugging Face model and dataset cards at release, drafted in `competition/firmfix/` |
| `gen/...`, `eval/...`, `experiments/...` | `embedded_debug/gen/...`, `embedded_debug/eval/...`, `embedded_debug/experiments/...` |
| `verification/`, `retrieval/`, `agent/` | not created yet (P1/P2); they go under `embedded_debug/` when started |
| `data/taxonomy/firmware_concepts.yaml` | `embedded_debug/gen/knowledge/firmware_concepts.json` (no PyYAML on the hosts) |

## Components

```
                 teacher model (gen/llm.py: openrouter | nebius | local vLLM)
                                      |
 gen/seeds.py  Stage A: spec -> item (periph.h, periph_model.{h,c}, driver.{h,c}, tests_visible.c, tests_hidden.c)
      |           kept only if it builds warning-free under ASan/UBSan, passes all tests, and its hidden tests
      |           kill enough sampled mutants (harness/runner.py)
      v
 items dirs ----> gen/mutate.py  16 mutators -> Mutant(bug_class, description, line, source)
      |                |
      |                v
      |          gen/tasks.py  classify_mutants (keep those a hidden test catches)
      |                        T1 fix / T5 missing_critical_section fix / T2 write-tests tasks, per-function T2 rows
      |                        grade(): T1/T5 build + hidden tests; T2 runs on correct driver then on mutants;
      |                                 T3/T4 exact match of an <answer> JSON
      |          gen/regs.py   T4: 10 deterministic register-configuration generators (STM32, nRF, RP2040, ESP32)
      |          gen/faults.py T3: deterministic Cortex-M fault dumps (v7-M and v6-M), exact-match grading
      v
 gen/build_dataset.py  split by item (eval-only families can/dma/watchdog + 15% of others -> test),
                       near-duplicate drop (5-token shingle Jaccard >= 0.5), teacher diagnosis text for T1/T5
                       targets, SFT rows {messages, task_id, type, family, vendor}; test rows in eval format
      |
      +--> gen/t2_selftrain.py   sample T2 suites on train items, prune failing TESTs, keep graded passes
      +--> gen/merge_selftrain.py  merge self-training rounds, newest first, cap per item
      +--> gen/augment_t2.py       per-function T2 rows
      v
 modal_app.py  (Modal: H100 + halo:hopper-1.3.0 for Qwen3; B200 + halo:blackwell-1.3.0 for Qwen3.5)
      |          train_sft: examples/sft/qwen3/qwen3-4b-firmfix-lora.yaml with the dataset line rewritten
      |          run_eval:  eval/run_eval.py --backend hf
      v
 eval/run_eval.py  pass@1 per type over seeds, macro average; backends hf (transformers) and openai (vLLM etc.)
 eval/decontam.py  training data vs external benchmarks (embedeval, EmbedGym, LLM_4_HW-SW) and vs the test split
 cluster/*.sh      the same train/serve/eval/embedeval steps on a local multi-GPU Hopper host (added Dec 8)
```

## Reusable pieces and what they already give the plan

| Plan item | Existing code | Gap |
|---|---|---|
| Register model, MMIO side effects | `periph_model.{h,c}` per item, `harness/core/hal_model.h` | per item, teacher-written; no shared W1C/FIFO library (Phase 5) |
| Interrupt injection | `hal_inject_irq_after(n, irq)`: fires after the n-th register access | RAM-only races are invisible to it (Phase 7) |
| Mutation operators | `gen/mutate.py`: relational boundary, off-by-one, shift, mask, wrong macro, set/clear swap, W1C, logic inversion, missing critical section, timer wraparound, narrowing, swapped write args, dropped statement, swapped statements, dropped guard, wrong return | no clock-enable, DMA, error-recovery operators (Phase 5.3) |
| Fault diagnosis data | `gen/faults.py` deterministic generator and grader | no unaligned / div-by-zero / EXC_RETURN / MPU / imprecise variants beyond what it has (Phase 4.2) |
| Register configuration data | `gen/regs.py`, 10 generators | as is |
| Sandboxing | `harness/runner.py`: CPU 120 s, file size 64 MiB, process limit, build timeout 60 s, banned-API policy for model code and model tests | no network namespace; relies on the host |
| Teacher interface | `gen/llm.py` `Teacher` with a `local` provider for any OpenAI-compatible server | hosted credit (OpenRouter, Nebius) is exhausted |
| T2 self-training | `t2_selftrain.py`, `merge_selftrain.py` | recency-based selection; kill vectors now recorded by `grade()` (Phase 6) |
| Eval | `run_eval.py` (now records output tokens and finish reason), `decontam.py` | metrics, CIs and failure taxonomy added in `eval/metrics.py` |

## Data

Outside the repository, in `/home/tawheed/exp/halo/data` on spark-c0ad, and bundled for other hosts as `firmfix_data_v1.tgz` (Modal volume `firmfix`, path `bundle/`; sha256 in `embedded_debug/cluster/env.sh`):

| Path | Content |
|---|---|
| `stageA_v1/items`, `stageA_v1b/items`, `pilot2_p2/items`, `handseeds` | the 325 verified items ds_v1 was built from (3 dropped as near duplicates, 322 used) |
| `ink_pilot{1..4}/items` | 39 extra items from the Inkling pilots, not in any dataset yet |
| `ds_v1/` | train (SFT rows) + test (418 frozen eval tasks) + stats.json (train/test item lists) |
| `ds_v1_t2`, `ds_v1_t2s4`, `ds_v1_t2s5` | ds_v1 plus per-function T2 rows, plus self-trained T2 suites (rounds 1-4 / 1-5) |
| `t2self_v1.jsonl`, `t2self_r{2..5}/` | self-training rows per round, and the 203 train-side T2 tasks |
| `results/` | 3-seed samples and reports for every evaluated run, embedeval results |
| `adapters/ds_v1`, `adapters/ds_v1_t2s4` | LoRA adapters (ds_v1_t2s4 = checkpoint-1234, the current best) |

Checkpoints of every run are also on the Modal volume `firmfix` under `checkpoints/<run>/`.

## Environment

- Training: Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (H100) or `blackwell-1.3.0` (B200); Halo 1.3.0 as shipped, no Halo code changes.
- Grading: host Python >= 3.10 with only the standard library, and gcc (ASan/UBSan). No pytest; tests use `unittest`.
- Serving for eval: any vLLM image (OpenAI API, LoRA enabled).
- Qwen3.5-4B trains only on Blackwell with the 1.3.0 image: on Hopper its Triton miscompiles the gated delta rule backward and fla refuses to run it.
