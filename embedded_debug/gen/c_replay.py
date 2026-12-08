"""General embedded-C replay rows (type "C"): a teacher writes self-contained C prompts per topic, an answer model
(the untuned base model, for replay) answers them, and answers whose C does not compile are dropped.

    python embedded_debug/gen/c_replay.py --prompt-url <teacher /v1> --prompt-model <name> \
        --answer-url <base /v1> --answer-model base --test <ds>/test.jsonl --external <bench dir> ... --out <dir>

Writes <out>/prompts.jsonl, <out>/rows.jsonl and <out>/composition.json. Compiling uses gcc -fsyntax-only: nothing runs.
"""

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gen.build_dataset import NEAR_DUP_JACCARD, _shingles  # noqa: E402
from gen.llm import Teacher  # noqa: E402
from gen.real_bugs.build_examples import ShingleIndex, load_external_index, load_test_index  # noqa: E402

TOPICS = (
    "bit manipulation of memory-mapped register fields (set, clear, read-modify-write, masks and shifts)",
    "ring buffers shared between an interrupt handler and the main loop",
    "volatile, memory barriers and what the compiler may reorder",
    "fixed-point arithmetic and integer overflow on 16- and 32-bit targets",
    "CRC-8, CRC-16 and CRC-32 computation, table-driven and bitwise",
    "finite state machines for protocol parsing (UART frames, AT commands)",
    "endianness, packed structs and serializing sensor data",
    "debouncing inputs and software timers driven by a tick counter",
    "static memory pools and allocation without malloc",
    "SPI and I2C transaction sequencing with timeouts and error codes",
    "watchdog feeding strategies and fault recovery",
    "critical sections, atomic flags and lock-free single-producer queues",
    "string formatting and parsing without the standard library heap",
    "power-of-two alignment, pointer arithmetic and buffer bounds checks",
    "lookup tables, interpolation and calibration of ADC readings",
    "PWM duty-cycle and timer prescaler calculations",
    "DMA descriptor setup and cache-coherency pitfalls described in code comments",
    "error handling patterns: return codes, errno-style enums and cleanup paths",
    "unit-testable driver design with a hardware abstraction layer",
    "debugging a given buggy C snippet: find the defect and fix it",
)
PROMPT_REQUEST = """Write {n} distinct programming requests a firmware engineer might ask an assistant, on this topic:
{topic}

Each request must be answerable with one self-contained C11 file that uses only the standard library (no vendor \
headers, no main() unless asked), and must state the exact function signature or behaviour wanted. Mix request kinds: \
write a function, review or fix a short snippet you include, explain and then implement. Do not reference any \
benchmark or dataset. Reply with a JSON list of strings and nothing else."""
CODE_BLOCK = re.compile(r"```(?:c|C|h)?\n(.*?)```", re.S)
GCC = ["gcc", "-std=c11", "-fsyntax-only", "-Wall", "-x", "c", "-"]


def parse_prompt_list(reply: str) -> list[str]:
    """The JSON list of strings in a teacher reply, or [] when there is none."""
    start, end = reply.find("["), reply.rfind("]")
    try:
        items = json.loads(reply[start:end + 1]) if 0 <= start < end else []
    except json.JSONDecodeError:
        return []
    return [s.strip() for s in items if isinstance(s, str) and len(s.split()) >= 8]


def compiles(code: str) -> bool:
    """True when gcc accepts the code as a C11 translation unit (syntax and types only; nothing is executed)."""
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(GCC, input=code, text=True, capture_output=True, cwd=d, timeout=60)
    return r.returncode == 0


def check_answer(answer: str) -> str | None:
    """The drop reason of an answer, or None when it holds C and every C block compiles."""
    blocks = CODE_BLOCK.findall(answer)
    if not blocks:
        return "no_code_block"
    if answer.count("```") % 2:
        return "unclosed_block"
    return None if all(compiles(b) for b in blocks) else "does_not_compile"


def dedupe_prompts(prompts: list[dict], test_index: ShingleIndex, ext_index: ShingleIndex) -> tuple[list, Counter]:
    """Prompts left after dropping near-duplicates of each other, of the test set and of external benchmarks."""
    kept, seen, dropped = [], ShingleIndex(), Counter()
    for p in prompts:
        sh = _shingles(p["prompt"])
        if test_index.near(sh, NEAR_DUP_JACCARD):
            dropped["decontam_test"] += 1
        elif ext_index.near(sh, NEAR_DUP_JACCARD):
            dropped["decontam_external"] += 1
        elif seen.near(sh, NEAR_DUP_JACCARD):
            dropped["near_duplicate"] += 1
        else:
            seen.add(p["task_id"], sh)
            kept.append(p)
    return kept, dropped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prompt-url", required=True, help="OpenAI-compatible base URL of the prompt-writing teacher")
    ap.add_argument("--prompt-model", required=True)
    ap.add_argument("--answer-url", required=True, help="OpenAI-compatible base URL of the answering model")
    ap.add_argument("--answer-model", required=True, help="served name; the untuned base model makes this replay")
    ap.add_argument("--test", type=Path, required=True, help="frozen FirmFix test.jsonl")
    ap.add_argument("--external", type=Path, nargs="+", required=True, help="external benchmark directories")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-topic", type=int, default=80, help="prompts requested per topic (in batches of 10)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ledger = args.out / "ledger.jsonl"
    writer = Teacher(args.prompt_model, ledger, temperature=1.0, max_tokens=4096, provider="local",
                     base_url=args.prompt_url)
    answerer = Teacher(args.answer_model, ledger, temperature=0.6, max_tokens=4096, provider="local",
                       base_url=args.answer_url)

    jobs = [(t, b) for t in range(len(TOPICS)) for b in range(max(1, args.per_topic // 10))]
    with ThreadPoolExecutor(args.workers) as ex:
        replies = list(ex.map(lambda j: writer.chat([{"role": "user", "content": PROMPT_REQUEST.format(
            n=10, topic=TOPICS[j[0]])}], tag=f"c_replay_prompts:{j[0]}"), jobs))
    prompts = [{"task_id": f"c_replay/{t:02d}/{b:03d}{k:02d}", "topic": TOPICS[t], "prompt": p}
               for (t, b), reply in zip(jobs, replies) for k, p in enumerate(parse_prompt_list(reply))]
    random.Random(args.seed).shuffle(prompts)
    prompts, dropped = dedupe_prompts(prompts, load_test_index(args.test), load_external_index(args.external))
    with (args.out / "prompts.jsonl").open("w") as f:
        f.writelines(json.dumps(p) + "\n" for p in prompts)
    print(f"{len(prompts)} prompts after dedupe ({dict(dropped)})", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        answers = list(ex.map(lambda p: answerer.chat([{"role": "user", "content": p["prompt"]}],
                                                      tag="c_replay_answer"), prompts))
        reasons = list(ex.map(check_answer, answers))
    rows = []
    for p, a, why in zip(prompts, answers, reasons):
        if why:
            dropped[why] += 1
            continue
        rows.append({"task_id": p["task_id"], "type": "C", "topic": p["topic"],
                     "prompt_model": args.prompt_model, "answer_model": args.answer_model,
                     "verification_tier": "B", "verification_result": "compiles",
                     "messages": [{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": a}]})
    with (args.out / "rows.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    report = {"prompts": len(prompts), "rows": len(rows), "dropped": dict(dropped),
              "by_topic": dict(Counter(r["topic"] for r in rows)), "prompt_model": args.prompt_model,
              "answer_model": args.answer_model}
    (args.out / "composition.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
