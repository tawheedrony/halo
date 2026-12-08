# FirmFix on 4×H100: runbook

How to run the P0 experiments (E02d, E03, E04) and then the P1 ones on one 4×H100 host. Run every command from the repository root, branch `work`. Background is in [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md) and [EVAL_AUDIT.md](EVAL_AUDIT.md). Log each result in [PROGRESS.md](PROGRESS.md) and the registry (step 9).

Rules that hold throughout:
- Choose checkpoints and mixes on **dev** (`dev_v1/dev.jsonl`). Score **test** (`ds_v1/test.jsonl`) only for a finished pick, and record it either way.
- Never edit anything under `ds_v1/` or `dev_v1/`: they are frozen and checked by sha256 at setup.
- A failed or abandoned run stays in the registry with `status` set to say so.
- Qwen3.5-4B cannot train on Hopper with the Halo 1.3.0 image. Its runs go to Modal B200 (step 10), in parallel with the H100 work.

## 0. Host setup (about 30 min)

```bash
git clone -b work https://github.com/tawheedrony/halo-private.git && cd halo-private
cp .env.example .env            # add HF_TOKEN; MODAL_TOKEN_ID / MODAL_TOKEN_SECRET for --from-modal
export FIRMFIX_DATA=/<largest local volume>/firmfix   # needs about 150 GB (bundles, HF cache, checkpoints)
pip install modal               # only to fetch the bundles from the Modal volume
set -a && . ./.env && set +a
embedded_debug/cluster/setup.sh --from-modal
```

- Without Modal: `--from-rsync <user@spark>:/home/tawheed/exp/halo/bundle`, or copy both `.tgz` files into one directory and use `--from-dir <dir>`.
- setup.sh checks the GPUs, disk, RAM, gcc and python. It pulls the Halo Hopper and vLLM images, then checks the sha256 of both bundles (`firmfix_data_v1.tgz`, `firmfix_dev_v1.tgz`) and extracts them. It clones the four external benchmarks at pinned commits (embedeval is scored; all four are decontamination references) and runs the unit tests.
- The host needs docker with the NVIDIA runtime, git, gcc and python ≥ 3.10.

Every script reads `embedded_debug/cluster/env.sh`. Override `HALO_IMAGE`, `VLLM_IMAGE`, `BASE_MODEL` or `RECIPE` there or in the environment.

## GPU plan

| GPU | Day 1 morning | Day 1 afternoon onward |
|---|---|---|
| 0 | eval server: base + adapters, port 8100 | same; restart with each new set of adapters |
| 1 | teacher, port 8200 (steps 3–5) | training |
| 2 | train E02d | train E04, then P1 runs |
| 3 | train E03 once K data exists (or E08 on E02d data while waiting) | P1 runs |

A run on the t2s4 data takes about 52 min on one H100 (Modal H100 log: 3106 s for 1234 steps).

## 1. Eval server and the vLLM re-baseline (GPU 0)

The old numbers came from the HF backend. vLLM samples differently (EVAL_AUDIT.md, "Backends"), so the base model and E02 are re-scored on vLLM first. Every later number is compared with these.

```bash
C=embedded_debug/cluster
$C/serve.sh 0 8100 t2s4=$FIRMFIX_DATA/adapters/ds_v1_t2s4
$C/eval.sh 8100 base $FIRMFIX_DATA/dev_v1/dev.jsonl  $FIRMFIX_DATA/evals/E00-dev
$C/eval.sh 8100 t2s4 $FIRMFIX_DATA/dev_v1/dev.jsonl  $FIRMFIX_DATA/evals/E02-dev   # not held out: E02 trained on dev items
$C/eval.sh 8100 base $FIRMFIX_DATA/ds_v1/test.jsonl  $FIRMFIX_DATA/evals/E00-test
$C/eval.sh 8100 t2s4 $FIRMFIX_DATA/ds_v1/test.jsonl  $FIRMFIX_DATA/evals/E02-test
```

eval.sh does generation and grading in the Halo image, on an internal Docker network with no internet access (it compiles and runs model output). It writes `metrics.json` with the old 5-type macro, the T1–T4 macro, bootstrap CIs and failure labels.

## 2. Dev-holdout baseline E02d (GPU 2)

E02 trained on the 25 dev items, so its dev score is not held out. E02d is the same data with those items removed (6394 rows). E03 onward are compared with it.

```bash
python3 embedded_debug/gen/build_training_mix.py --config embedded_debug/experiments/configs/mixes/E02d.json
$C/train.sh E02d 2 $FIRMFIX_DATA/mix_E02d
```

## 3. Teacher (GPU 1)

Pick the teacher by the reference scores in PROGRESS.md. Both are Apache-2.0.

```bash
# Qwen4-35B-A3B (FP8): needs a vLLM nightly from 2026-12-07 or later. Hopper has no nvfp4 KV cache, so use fp8.
TEACHER_IMAGE=vllm/vllm-openai:nightly $C/teacher.sh 1 8200 Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code \
  --reasoning-parser qwen4 --kv-cache-dtype fp8 --default-chat-template-kwargs '{"reasoning_effort":"off"}'
# or Qwen3-Coder-30B-A3B-Instruct in bf16 on the default image
$C/teacher.sh 1 8200 Qwen/Qwen3-Coder-30B-A3B-Instruct
```

The Qwen4 command was tested on a DGX Spark (Blackwell) only; the Hopper variant above is untested. If it fails, use the Qwen3-Coder line.

Steps 4–6 run at the same time against the teacher (8200) and the base model (8100). They need CPU and network, not GPUs.

## 4. Knowledge data (type K)

```bash
K=$FIRMFIX_DATA/knowledge_v1; mkdir -p $K
python3 embedded_debug/gen/knowledge/generate_sft.py --out $K/k_raw.jsonl --n 6000 \
  --provider local --base-url http://localhost:8200/v1 --model teacher --workers 32
python3 embedded_debug/gen/knowledge/verify.py --rows $K/k_raw.jsonl --out $K --test $FIRMFIX_DATA/ds_v1/test.jsonl
```

- Check `$K/report.json` before training: rejection rate per example type and how many rows were deterministically verified (tier A/B).
- The mixes give K 20% of supervised tokens: about 1.0M tokens for E03 and 1.5M for E04. A template row is about 130 tokens and a free-form row more.
- If `mix_manifest.json` shows a K shortfall, rerun `generate_sft.py` with a larger `--n`; it skips ids already written.
- `register_semantics.py --out $K/k_eval.jsonl --n 60 --seed 7` writes held-out K eval tasks. Score them with `eval.sh` like any task file: run_eval grades type K with `register_semantics.grade_task`.

## 5. Real firmware bugs (type R)

```bash
R=$FIRMFIX_DATA/real_bugs_v1; mkdir -p $R
python3 embedded_debug/gen/real_bugs/mine_commits.py --sources embedded_debug/gen/real_bugs/sources.json \
  --cache $FIRMFIX_DATA/ext/clones --out $R/candidates.jsonl --limit 2000
python3 embedded_debug/gen/real_bugs/build_examples.py --candidates $R/candidates.jsonl \
  --test $FIRMFIX_DATA/ds_v1/test.jsonl --external "${EXTERNAL_DIRS[@]}" --out $R --holdout-fraction 0.1 \
  --teacher-model teacher --teacher-url http://localhost:8200/v1
```

- Run `source embedded_debug/cluster/env.sh` first so `EXTERNAL_DIRS` is set.
- Cloning zephyr, esp-idf, nuttx and the rest takes a while and several GB under `ext/clones`.
- The smoke run kept about 13% of scanned commits, about 500 tokens per row. E04 wants about 1.1M tokens of R, so expect a shortfall: the mix uses R whole and reports the gap rather than repeating rows. Read `composition.json` and a dozen rows before using it.
- `diagnosis_source` says whether each explanation came from the teacher or the commit message.

## 6. General C replay (type C)

The teacher writes prompts and the untuned base model answers them. Rows whose C does not compile are dropped.

```bash
python3 embedded_debug/gen/c_replay.py --prompt-url http://localhost:8200/v1 --prompt-model teacher \
  --answer-url http://localhost:8100/v1 --answer-model base --test $FIRMFIX_DATA/ds_v1/test.jsonl \
  --external "${EXTERNAL_DIRS[@]}" --out $FIRMFIX_DATA/c_replay_v1 --per-topic 120
```

## 7. Mixes and training of E03 and E04

```bash
for m in E03 E04; do python3 embedded_debug/gen/build_training_mix.py --config embedded_debug/experiments/configs/mixes/$m.json; done
$C/train.sh E03 3 $FIRMFIX_DATA/mix_E03
$C/train.sh E04 2 $FIRMFIX_DATA/mix_E04     # once E02d is done on GPU 2
```

- Read each `mix_manifest.json`. It lists rows dropped as dev or test items or prompts (they should be few), each source's realised share, and any shortfall.
- A source short of its share is used whole, never duplicated.
- If K or R data is late, run E08 (E02d data at `--learning_rate=5e-5`) on the free GPU: `$C/train.sh E08 3 $FIRMFIX_DATA/mix_E02d --learning_rate=5e-5`.

## 8. Dev evaluation and embedeval

Serve all finished adapters on one server; a restart is needed when the set changes.

```bash
$C/serve.sh 0 8100 e02d=$FIRMFIX_DATA/runs/E02d e03=$FIRMFIX_DATA/runs/E03 e04=$FIRMFIX_DATA/runs/E04
for e in e02d e03 e04; do $C/eval.sh 8100 $e $FIRMFIX_DATA/dev_v1/dev.jsonl $FIRMFIX_DATA/evals/${e^^}-dev; done
for e in base e02d e03 e04; do $C/embedeval.sh $e 8100 bugfix_$e --scenario bugfix; done
python3 embedded_debug/eval/compare_models.py --tasks $FIRMFIX_DATA/dev_v1/dev.jsonl \
  --model E02d=$FIRMFIX_DATA/evals/E02D-dev --model E03=$FIRMFIX_DATA/evals/E03-dev \
  --model E04=$FIRMFIX_DATA/evals/E04-dev --paired E02d E04 --out $FIRMFIX_DATA/evals/compare_dev.json \
  --table $FIRMFIX_DATA/evals/compare_dev.txt
```

Dev has only 135 tasks, so one T3/T4 task is 3.3 pp. Use the paired McNemar test and the CIs, not single-number gaps.

Embedeval is the guard against narrowing. Every fine-tune so far scores below base on it (44 vs 48.3), and a mix that closes that gap without losing dev score is the one to keep.

## 9. Registry

Record every finished run, dev and test separately:

```bash
python3 embedded_debug/experiments/registry.py record --experiment-id E03-dev --run $FIRMFIX_DATA/runs/E03 \
  --eval $FIRMFIX_DATA/evals/E03-dev --split dev
python3 embedded_debug/experiments/registry.py record --experiment-id E00-dev --eval $FIRMFIX_DATA/evals/E00-dev --split dev
```

`record` refuses a run whose training exited non-zero. Register such a run with `registry.py add --experiment-id ... --status failed --notes "<why>"` so it stays on record. Commit `registry.jsonl` and `results.csv` after each milestone.

## 10. Qwen3.5-4B track on Modal B200 (in parallel, from Day 1)

Trained on the same data (ds_v1_t2s4), Qwen3.5-4B beats Qwen3-4B: T1–T4 macro 68.12 vs 63.84, paired p ≈ 9e-5 (PROGRESS.md). It is the likely submission base. It cannot train on Hopper, so:
- Mixes are explored on Qwen3 on the H100s.
- Each mix that wins on dev is retrained on Qwen3.5 on Modal B200, at about one B200-hour per run.

```bash
M="modal run embedded_debug/modal_app.py"
$M::upload --local-file $FIRMFIX_DATA/dev_v1/dev.jsonl --name dev_v1 --filename test.jsonl   # once
$M::upload --local-file $FIRMFIX_DATA/mix_E04/train.jsonl --name mix_E04                     # each mix
FIRMFIX_BASE=qwen3.5 $M::train --name mix_E04 --extra "--num_train_epochs=2 --gradient_accumulation_steps=2"
for s in 0 1 2; do FIRMFIX_BASE=qwen3.5 $M::evaluate --data-name dev_v1 --adapter-run mix_E04 --seeds $s & done; wait
```

- Modal evals use the HF backend. Compare them only with other Modal Qwen3.5 runs: the existing base and ds_v1_t2s4_q35 scores, plus a Qwen3.5 E02d trained the same way.
- One seed per call lets the three seeds run in separate containers.

Embedeval and a vLLM score of a Qwen3.5 adapter on the H100s go through a merged model. Inference on Hopper works; only training is affected. vLLM LoRA on Qwen3.5's linear-attention layers is untested.

```bash
modal volume get firmfix checkpoints/ds_v1_t2s4_q35 $FIRMFIX_DATA/runs/q35_t2s4/checkpoints
$C/merge.sh $FIRMFIX_DATA/runs/q35_t2s4 $FIRMFIX_DATA/merged/q35_t2s4
BASE_MODEL=$FIRMFIX_DATA/merged/q35_t2s4 SERVE_ARGS='--default-chat-template-kwargs {"enable_thinking":false}' \
  $C/serve.sh 1 8300     # once the teacher on GPU 1 is stopped, or on any GPU between training runs
$C/eval.sh 8300 base $FIRMFIX_DATA/dev_v1/dev.jsonl $FIRMFIX_DATA/evals/q35_t2s4-dev --no_thinking
$C/embedeval.sh base 8300 bugfix_q35_t2s4 --scenario bugfix
```

Thinking stays off in both, as in the reported Qwen3.5 runs. The server flag covers embedeval, which sends no template kwargs.

## 11. P1 order (Day 2)

Each run starts from the best P0 mix on dev:
1. E08, learning rate 5e-5.
2. E05, reasoning traces.
3. E06, verified teacher distillation, using the teacher from step 3 on train items. Only answers that pass the grader are kept.
4. E07, improved T2 self-training. `gen/t2_selftrain.py` with `merge_selftrain.py`.
5. E09, sequential: K first, then tasks.

The configs are in `embedded_debug/experiments/configs/`. E05–E07 still need their mix files, made by copying E04's and adding the new source.

## 12. Final pick (Day 3, by noon EST)

1. Choose on dev and embedeval.
2. Score the pick once on test with `eval.sh` (vLLM).
3. Register it with `--split test`, and enter the result, the comparison table and any deviations in PROGRESS.md.

Publishing to the HF Hub and updating `competition/SUBMISSION.md` and `competition/submission.yaml` wait for the participant's go-ahead.

Copy results back so they survive the host:

```bash
modal volume put firmfix $FIRMFIX_DATA/evals evals_h100 --force
```

Also save `runs/<best>/checkpoints/<last>` with the same command.
