---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
datasets:
- taw21/firmfix-sft
tags:
- lora
- embedded
- firmware
- c
- debugging
- halo
- white-circle-halo-competition
---

# FirmFix Qwen3.5-4B LoRA

A LoRA adapter for [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), revision `851bf6e8`, that debugs and tests small embedded C drivers. It was trained with [Halo](https://github.com/whitecircle/halo) for the **White Circle Halo Competition**, track `ft-hf`.

Given a driver that runs against a simulated microcontroller peripheral, the model:

- fixes an injected bug from a failure symptom (T1),
- writes a unit-test file that catches bugged copies of the driver (T2),
- classifies a Cortex-M fault from a register dump (T3),
- gives register values for a peripheral configuration (T4),
- fixes a missing critical section that lets an interrupt race (T5).

## Results

[taw21/firmfix-eval](https://huggingface.co/datasets/taw21/firmfix-eval) has 418 tasks from 100 held-out drivers. They include the CAN, DMA and watchdog families, which training never sees. Every answer is graded by compiling it under ASan/UBSan and running hidden tests, or by exact match for T3 and T4. pass@1 in %, mean ± std over seeds 0 1 2, temperature 0.6, top_p 0.95, thinking off, transformers backend on one B200:

| Model | Overall | T1–T4 macro | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | 9.35 ± 0.15 | 11.68 | 42.71 | 0.68 | 1.11 | 2.22 | 0 |
| **+ FirmFix LoRA** | **54.50 ± 1.23** | **68.12** | 80.90 | 17.69 | 95.56 | 78.33 | 0 |

Overall is the macro mean over the five types. T5 has one task, so the T1–T4 macro is given too; its 95% bootstrap CI is 62.95–72.33 after training.

## Use

Thinking must be off (`enable_thinking=False`); the model was trained and scored that way.

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
# Qwen3.5-4B is a vision-language checkpoint; the adapter was trained on this class.
model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(model, "taw21/firmfix-qwen3.5-4b-lora")
prompt = tok.apply_chat_template([{"role": "user", "content": task_prompt}], tokenize=False,
                                 add_generation_prompt=True, enable_thinking=False)
```

Answers come back in `<diagnosis>` and `<file name="...">` blocks for T1, T2 and T5, or in an `<answer>{json}</answer>` block for T3 and T4, as the prompts ask.

Score it, from a checkout of the code in the Halo image:

```bash
python embedded_debug/eval/run_eval.py --model Qwen/Qwen3.5-4B --adapter taw21/firmfix-qwen3.5-4b-lora \
    --data taw21/firmfix-eval --no_thinking --seeds 0 1 2 --out /tmp/firmfix_eval
```

## Training

- Data: [taw21/firmfix-sft](https://huggingface.co/datasets/taw21/firmfix-sft), 6823 rows.
- Recipe: `examples/sft/qwen3_5/qwen3.5-4b-firmfix-lora.yaml`, run with Halo 1.3.0 (`scripts/training/sft.py`) on one B200.
- LoRA r 64, α 128, dropout 0.05, on the attention, MLP and Gated DeltaNet projections.
- 2 epochs, learning rate 1e-4 cosine, batch 2 × gradient accumulation 2, packed 8192-token rows, seed 0. 1364 steps in 38 minutes.

## Limits

- The drivers are small, single-file, and run on a register-level simulator, not on hardware or a real HAL. Skills may not transfer to large codebases.
- T2 stays hard: 17.69% of suites pass the mutation bar.
- Regression on general tasks was not measured.
- The data recipe was chosen on the test set, since no dev split existed during development.

Code: the `work` branch of [tawheedrony/halo](https://github.com/tawheedrony/halo), under `embedded_debug/` and `competition/firmfix/`.
