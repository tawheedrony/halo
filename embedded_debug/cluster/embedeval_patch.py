"""Patch an embedeval checkout for a local server: no cost lookup, a set answer budget, longer timeout, parallel answers.

EMBEDEVAL_MAX_TOKENS (default 4096) sets max_tokens; EMBEDEVAL_WORKERS (default 1) fetches the bugfix
answers with that many parallel requests before grading, which stays sequential and unchanged.
"""
import os

p = "src/embedeval/llm_client.py"
s = open(p).read()
s = s.replace("cost = litellm.completion_cost(completion_response=response)", "cost = 0.0")
old = ('            response = litellm.completion(\n                model=model,\n'
       '                messages=[{"role": "user", "content": prompt}],\n                timeout=timeout,\n')
assert old in s, "litellm call site changed"
s = s.replace(old, old + f"                max_tokens={int(os.environ.get('EMBEDEVAL_MAX_TOKENS', '4096'))},\n")
assert "timeout: float = 300.0" in s
s = s.replace("timeout: float = 300.0", "timeout: float = 1800.0")
open(p, "w").write(s)

workers = int(os.environ.get("EMBEDEVAL_WORKERS", "1"))
if workers > 1:
    p = "src/embedeval/bugfix.py"
    s = open(p).read()
    loop = "        for bc in bugfix_cases:\n"
    call = "            response = call_model(model=model, prompt=prompt)\n"
    assert s.count(loop) == 1 and s.count(call) == 1, "bugfix loop changed"
    s = s.replace(loop, (
        "        from concurrent.futures import ThreadPoolExecutor\n"
        f"        with ThreadPoolExecutor({workers}) as _ex:\n"
        "            _responses = list(_ex.map(lambda b: call_model(model=model, prompt=generate_bugfix_prompt(b)), bugfix_cases))\n"
        "        for bc, _response in zip(bugfix_cases, _responses):\n"))
    s = s.replace(call, "            response = _response\n")
    open(p, "w").write(s)
print("patched", os.environ.get("EMBEDEVAL_MAX_TOKENS", "4096"), "tokens,", workers, "workers")
