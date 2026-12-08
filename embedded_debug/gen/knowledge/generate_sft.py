"""Teacher-written K rows (firmware knowledge, example types A-G) planned from firmware_concepts.json.

Usage: generate_sft.py --out k_raw.jsonl --n 2000 --provider local --base-url http://host:8000/v1 --model <name>.
A pair with a deterministic generator keeps the teacher's answer only if it matches the computed one; --no-teacher
writes register_semantics problems with template targets. Re-running skips ids already written.
"""

import argparse
import dataclasses
import hashlib
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gen import faults, regs  # noqa: E402
from gen.knowledge import register_semantics  # noqa: E402
from gen.llm import Teacher  # noqa: E402
from gen.tasks import FILE_OUT, build_fault_task, build_reg_task, extract_answer  # noqa: E402

KNOWLEDGE_DIR = Path(__file__).resolve().parent
TAXONOMY = KNOWLEDGE_DIR / "firmware_concepts.json"
SOURCES = KNOWLEDGE_DIR / "sources.json"
DIFFICULTIES = ("easy", "medium", "hard")
# (device family, architecture, vendor) a free-form row is set on; rotated so rows spread over targets.
DEVICES = (
    ("STM32F4 (Cortex-M4F)", "armv7e-m", "stm32"),
    ("nRF52840 (Cortex-M4F)", "armv7e-m", "nrf"),
    ("RP2040 (Cortex-M0+)", "armv6-m", "rp2040"),
    ("ESP32 (Xtensa LX6)", "xtensa-lx6", "esp32"),
    ("generic Cortex-M3", "armv7-m", "generic"),
)
THINK = re.compile(r"^.*?</think>\s*", re.S)  # reasoning models served by vLLM may prepend their thinking
TAGGED = {tag: re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.S) for tag in ("facet", "question", "response")}

DETERMINISTIC_SYSTEM = """You are a senior firmware engineer. Solve the problem using only the facts and rules it
gives. Be concise and evidence-grounded: cite the bits, register values, lines or addresses you rely on, in at most
150 words of working. Show the working in <reasoning>...</reasoning>, then exactly one <answer>{...}</answer> with
the JSON the problem asks for."""

SYNTH_SYSTEM = """You write one training example for a firmware debugging assistant: a question a firmware engineer
would ask and the answer an expert would give. Rules:
- The question is self-contained. Any register map, timing or device fact the answer needs is stated in the question
  as given; never rely on unstated facts about a real part, and never invent part numbers or erratum IDs.
- The answer is concise (at most 200 words of prose), correct and grounded in the evidence in the question: cite the
  line, register, bit or value each claim rests on.
- All C code, in the question or the answer, goes in <file name="name.c"> ... </file> blocks, never in markdown fences.
  Each file compiles as C11 with gcc on a PC: model hardware registers as plain volatile variables or structs, use
  no vendor headers and no inline assembly, include only standard headers, and report failure through assert()
  rather than exit() or abort().
Output exactly:
<facet>a short snake_case name for the specific aspect covered</facet>
<question>...</question>
<response>...</response>"""

TYPE_BRIEFS = {
    "A": "Concept explanation: the question asks how or why something behaves; the response explains it with one "
         "short concrete example.",
    "B": "Fault diagnosis: the question gives a short C file and the evidence of a failure (a log, trace, assert "
         "message or register dump); the response gives symptom -> hypothesis -> evidence -> fix and the corrected "
         "file.",
    "C": "Repair: the question gives a buggy C file and its symptom; the response diagnoses the bug in at most 120 "
         "words and gives the complete corrected file. The corrected file must be a whole program: it models the "
         "hardware, defines main(), and checks the fixed behaviour with assert() so it exits 0.",
    "D": "Test generation: the question gives a small C function and its contract; the response is one complete "
         "program that contains the function and a main() with assert() checks of normal cases, edge cases and "
         "error paths, exiting 0 when they pass.",
    "E": "Register configuration: the question gives a register map and a requirement; the response computes each "
         "register value step by step and ends with <answer>{\"REG\": \"0x........\"}</answer>.",
    "F": "Review: the question shows a proposed solution that is subtly wrong and asks for a review; the response "
         "names the flaw, the evidence, its consequence and the corrected code.",
    "G": "Evidence interpretation: the question gives a register dump, log excerpt or trace and asks what it shows; "
         "the response decodes it field by field and states the conclusion.",
}

_write_lock = threading.Lock()


@dataclasses.dataclass(frozen=True)
class DeterministicSpec:
    name: str
    task_type: str
    source: str  # sources.json id
    module_file: Path
    build: Callable[[random.Random, str], dict]  # (rng, task_id) -> eval-format task
    grade: Callable[[dict, dict], bool]


@dataclasses.dataclass(frozen=True)
class Job:
    id: str
    concept: dict
    task_type: str
    difficulty: str
    seed: str
    generator: str | None
    device: tuple[str, str, str]
    excerpt: dict | None


def _fault_task(rng: random.Random, task_id: str, cause: str) -> dict:
    for _ in range(2000):
        task = build_fault_task(rng, task_id)
        if not cause or task["grading"]["answer"]["cause"] == cause:
            return task
    raise RuntimeError(f"gen.faults produced no {cause!r} item in 2000 draws")


def resolve_generator(name: str) -> DeterministicSpec:
    """The deterministic generator a taxonomy entry names: register_semantics:<kind>, gen.regs:<generator> or
    gen.faults[:<cause>]. Raises ValueError for an unknown name."""
    module, _, arg = name.partition(":")
    if module == "register_semantics" and arg in register_semantics.KINDS:
        return DeterministicSpec(name, register_semantics.KINDS[arg].task_type, "firmfix_register_semantics",
                                 Path(register_semantics.__file__),
                                 lambda rng, tid: register_semantics.build_task(arg, rng, tid),
                                 register_semantics.grade)
    if module == "gen.regs" and arg in regs.GENERATORS:
        return DeterministicSpec(name, "E", "firmfix_regs", Path(regs.__file__),
                                 lambda rng, tid: build_reg_task(arg, rng, tid), regs.grade)
    if module == "gen.faults" and (not arg or arg in faults.CAUSES):
        return DeterministicSpec(name, "B", "firmfix_faults", Path(faults.__file__),
                                 lambda rng, tid: _fault_task(rng, tid, arg), faults.grade)
    raise ValueError(f"unknown deterministic generator {name!r}: expected register_semantics:<kind>, "
                     "gen.regs:<generator> or gen.faults[:<cause>]")


def load_taxonomy(path: Path = TAXONOMY) -> list[dict]:
    concepts = json.loads(path.read_text())["concepts"]
    for c in concepts:
        for g in c["deterministic_generators"]:
            if resolve_generator(g).task_type not in c["example_types"]:
                raise ValueError(f"{c['id']}: generator {g} makes type {resolve_generator(g).task_type}, which is "
                                 "not among the concept's example_types")
    return concepts


def load_sources(path: Path = SOURCES) -> dict[str, dict]:
    return {s["id"]: s for s in json.loads(path.read_text())["sources"]}


def load_excerpts(path: Path, sources: dict[str, dict], concept_ids: set[str]) -> dict[str, list[dict]]:
    """Excerpt JSONL rows {"source_id", "revision", "locator", "concepts": [...], "excerpt"}, indexed by concept."""
    by_concept: dict[str, list[dict]] = {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        ex = json.loads(line)
        missing = {"source_id", "revision", "locator", "concepts", "excerpt"} - ex.keys()
        if missing:
            raise ValueError(f"{path}:{n}: excerpt lacks {sorted(missing)}")
        if ex["source_id"] not in sources:
            raise ValueError(f"{path}:{n}: source_id {ex['source_id']!r} is not in sources.json; register it first")
        for cid in ex["concepts"]:
            if cid not in concept_ids:
                raise ValueError(f"{path}:{n}: unknown concept {cid!r}")
            by_concept.setdefault(cid, []).append(ex)
    return by_concept


def plan_jobs(concepts: list[dict], n: int, seed: int, types: str, excerpts: dict[str, list[dict]],
              template_only: bool) -> list[Job]:
    """n jobs cycling over shuffled (concept, type) pairs. Job i depends only on (seed, i), so a larger n extends a
    plan without changing its prefix. template_only keeps only pairs a register_semantics generator serves."""
    pairs = []
    for c in concepts:
        for t in c["example_types"]:
            if t not in types:
                continue
            gens = [g for g in c["deterministic_generators"] if resolve_generator(g).task_type == t]
            if template_only:
                gens = [g for g in gens if g.startswith("register_semantics:")]
                if not gens:
                    continue
            pairs.append((c, t, gens))
    if not pairs:
        raise ValueError(f"no (concept, type) pair matches types {types!r}" +
                         (" with a register_semantics generator" if template_only else ""))
    random.Random(seed).shuffle(pairs)
    jobs = []
    for i in range(n):
        c, t, gens = pairs[i % len(pairs)]
        rng = random.Random(f"{seed}-{i}")
        gen = rng.choice(gens) if gens else None
        pool = excerpts.get(c["id"], [])
        jobs.append(Job(f"K-{seed}-{i:06d}-{c['id']}-{t}", c, t, rng.choice(DIFFICULTIES), f"{seed}-{i}-task", gen,
                        rng.choice(DEVICES), rng.choice(pool) if pool and not gen else None))
    return jobs


def clean_response(text: str) -> str:
    return THINK.sub("", text, count=1).strip() if "</think>" in text else text.strip()


def _revision(path: Path) -> str:
    return "sha1:" + hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def _deterministic_row(job: Job, teacher: Teacher | None, attempts: int, hint_answer: bool) -> tuple[dict, str]:
    spec = resolve_generator(job.generator)
    task = spec.build(random.Random(job.seed), job.id)
    answer = task["grading"]["answer"]
    if teacher is None:
        response, reason = task["reference"]["text"], ""
    else:
        user = task["prompt"]
        if hint_answer:
            user += (f"\n\n(For you only: the verified answer is {json.dumps(answer)}. Derive it from the facts "
                     "above and never mention that you were given it.)")
        for _ in range(attempts):
            response = clean_response(teacher.chat([{"role": "system", "content": DETERMINISTIC_SYSTEM},
                                                    {"role": "user", "content": user}], tag=f"K:{job.id}"))
            pred = extract_answer(response)
            reason = "no_answer" if pred is None else "" if spec.grade(answer, pred) else "answer_mismatch"
            if not reason:
                break
    if "architecture" in task:
        device_family, arch = task["device_family"], task["architecture"]
    elif task["type"] == "T3":
        device_family, arch = task["vendor"], "armv6-m" if "M0+" in task["vendor"] else "armv7e-m"
    else:
        device_family, arch = task["vendor"], "xtensa-lx6" if task["vendor"].startswith("ESP32") else "cortex-m"
    row = {
        "messages": [{"role": "user", "content": task["prompt"]}, {"role": "assistant", "content": response}],
        "source": spec.source, "source_revision": _revision(spec.module_file), "source_excerpt": None,
        "sub_concept": task["item_id"], "device_family": device_family, "architecture": arch,
        "difficulty": task.get("difficulty", job.difficulty), "family": task["family"], "vendor": task["vendor"],
        "generator": spec.name, "reference_answer": answer,
        "verification_tier": "" if reason else "B",
        "verification_result": reason or f"answer matches {spec.name}",
    }
    return row, reason


def synth_prompt(job: Job, source_name: str | None) -> str:
    c = job.concept
    parts = [f"Concept: {c['name']} ({c['id']}): {c['description']}",
             f"Example type {job.task_type}. {TYPE_BRIEFS[job.task_type]}",
             f"Difficulty: {job.difficulty}. Target: {job.device[0]}."]
    if job.excerpt:
        parts.append(f"The question will be shown right after this documentation excerpt ({source_name}, "
                     f"{job.excerpt['locator']}); write the question so it relies on the excerpt, and ground the "
                     f"answer in it, quoting the phrase you rely on:\n\"\"\"\n{job.excerpt['excerpt']}\n\"\"\"")
    return "\n\n".join(parts)


def _synth_row(job: Job, teacher: Teacher, sources: dict[str, dict]) -> tuple[dict, str]:
    src = sources[job.excerpt["source_id"]] if job.excerpt else None
    raw = clean_response(teacher.chat([{"role": "system", "content": SYNTH_SYSTEM},
                                       {"role": "user", "content": synth_prompt(job, src and src["name"])}],
                                      tag=f"K:{job.id}"))
    found = {tag: rx.search(raw) for tag, rx in TAGGED.items()}
    question = found["question"].group(1) if found["question"] else ""
    response = found["response"].group(1) if found["response"] else ""
    reason = "" if question and response else "unparsable"
    if not reason and job.task_type in ("B", "C", "D") and not FILE_OUT.search(response):
        reason = "missing_file_block"
    if job.excerpt:
        question = f"Documentation excerpt ({src['name']}, {job.excerpt['locator']}):\n{job.excerpt['excerpt']}\n\n" \
                   f"{question}"
    row = {
        "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": response or raw}],
        "source": job.excerpt["source_id"] if job.excerpt else "teacher_knowledge",
        "source_revision": job.excerpt["revision"] if job.excerpt else teacher.model,
        "source_excerpt": job.excerpt["excerpt"] if job.excerpt else None,
        "sub_concept": found["facet"].group(1) if found["facet"] else None,
        "device_family": job.device[0], "architecture": job.device[1], "difficulty": job.difficulty,
        "family": job.concept["domain"], "vendor": job.device[2], "generator": None, "reference_answer": None,
        "verification_tier": "", "verification_result": reason or "pending verify.py",
    }
    return row, reason


def run_job(job: Job, teacher: Teacher | None, sources: dict[str, dict], attempts: int = 2,
            hint_answer: bool = False) -> tuple[dict, str]:
    """One K row and its rejection reason ("" when accepted). Teacher errors propagate, so the job is retried on
    the next run instead of being recorded as rejected."""
    if job.generator:
        row, reason = _deterministic_row(job, teacher, attempts, hint_answer)
    elif teacher is None:
        raise ValueError(f"job {job.id} needs a teacher: it has no deterministic generator")
    else:
        row, reason = _synth_row(job, teacher, sources)
    head = {"id": job.id, "task_id": job.id, "type": "K", "concept": job.concept["id"], "task_type": job.task_type,
            "generator_model": teacher.model if teacher else "template",
            "generation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return {**head, **row}, reason


def _done_ids(*paths: Path) -> set[str]:
    ids = set()
    for p in paths:
        if p.exists():
            ids |= {json.loads(line)["id"] for line in p.read_text().splitlines() if line.strip()}
    return ids


def generate(jobs: list[Job], teacher: Teacher | None, sources: dict[str, dict], out: Path, rejected: Path,
             workers: int, attempts: int = 2, hint_answer: bool = False) -> Counter:
    """Run the jobs not yet in `out` or `rejected`, appending each row as it finishes. Returns outcome counts."""
    done = _done_ids(out, rejected)
    todo = [j for j in jobs if j.id not in done]
    counts: Counter = Counter(skipped=len(jobs) - len(todo))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fo, rejected.open("a") as fr, ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(run_job, j, teacher, sources, attempts, hint_answer): j for j in todo}
        for fut in as_completed(futures):
            try:
                row, reason = fut.result()
            except RuntimeError as e:
                counts["teacher_error"] += 1
                print(f"{futures[fut].id}: {e}", file=sys.stderr, flush=True)
                continue
            with _write_lock:
                f = fr if reason else fo
                f.write(json.dumps({**row, "reject_reason": reason} if reason else row) + "\n")
                f.flush()
            counts[f"rejected:{reason}" if reason else "accepted"] += 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="accepted rows (JSONL, appended)")
    ap.add_argument("--rejected", type=Path, default=None, help="rejected rows; default <out>.rejected.jsonl")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--types", default="ABCDEFG", help="example types to plan, e.g. AEG")
    ap.add_argument("--concepts", nargs="*", default=None, help="concept id prefixes to keep, e.g. irq. mmio.w1c")
    ap.add_argument("--excerpts", type=Path, default=None, help="documentation excerpts JSONL for grounded rows")
    ap.add_argument("--no-teacher", action="store_true",
                    help="register_semantics problems only, with template targets")
    ap.add_argument("--model", default=None)
    ap.add_argument("--provider", choices=("openrouter", "nebius", "local"), default="local")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible server for --provider local")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--attempts", type=int, default=2, help="teacher samples per deterministic problem")
    ap.add_argument("--hint-answer", action="store_true",
                    help="show the teacher the computed answer (its <answer> is still checked)")
    args = ap.parse_args()
    if not args.no_teacher and not args.model:
        ap.error("--model is required unless --no-teacher")
    if args.attempts < 1:
        ap.error("--attempts must be at least 1")
    concepts = load_taxonomy()
    if args.concepts:
        concepts = [c for c in concepts if c["id"].startswith(tuple(args.concepts))]
    sources = load_sources()
    excerpts = load_excerpts(args.excerpts, sources, {c["id"] for c in concepts}) if args.excerpts else {}
    jobs = plan_jobs(concepts, args.n, args.seed, args.types, excerpts, args.no_teacher)
    teacher = None if args.no_teacher else Teacher(
        args.model, args.out.parent / "usage.jsonl", temperature=args.temperature, max_tokens=args.max_tokens,
        timeout=args.timeout, reasoning_effort=args.reasoning_effort, provider=args.provider, base_url=args.base_url)
    rejected = args.rejected or args.out.with_suffix(".rejected.jsonl")
    counts = generate(jobs, teacher, sources, args.out, rejected, args.workers, args.attempts, args.hint_answer)
    print(json.dumps(dict(counts), indent=1))


if __name__ == "__main__":
    main()
