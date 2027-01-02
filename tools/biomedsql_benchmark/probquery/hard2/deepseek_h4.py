"""PROTOCOL_HARD2_V4.md: the DeepSeek runs: the model, its one host, its settings and the spending cap, in one place.

    python hard2/ds_run.py S1|S2 [run.py's options]     # hard2/h3_run.py (the per-query limit) with apply() first

apply() changes only the client of arms.openrouter_client (the frozen files are not edited):
- the model id, the OpenRouter endpoint and the key variable come from ENV (set by lucha/h4l_cell.py);
- every request is pinned to one host, HOST, with fallbacks off; reasoning is fixed (REASONING); a seed (SEED);
- the client's name header is the generic CLIENT_NAME (no name of a person, project or place);
- the spending cap: before each call the ledger (LEDGER, one JSON line per call: cost as the API returns it, else the
  tokens at LIST_PRICE) is summed; at or past CAP_USD the process ends at once with exit code 4 and writes no record
  (lucha/h4l_cell.py then starts no more questions). After each call its cost is appended under a file lock.
"""
import fcntl
import json
import os
import time
from pathlib import Path

MODEL = "deepseek/deepseek-v4.1-flash-1214"
ENV = {"PQ_MODEL": MODEL, "PQ_BASE_URL": "https://openrouter.ai/api/v1", "PQ_API_KEY_ENV": "OPENROUTER_API_KEY"}
HOST = {"order": ["deepinfra/fp8"], "allow_fallbacks": False}   # DeepInfra, fp8, states its precision, takes a seed
REASONING = {"effort": "medium"}                                  # OpenRouter's reasoning setting, fixed
SEED = 0
CLIENT_NAME = "benchmark-client"
CAP_USD = 10.0                                                    # development and scored runs together
LIST_PRICE = {"input": 0.15, "output": 0.60}                      # USD per million tokens, OpenRouter's list price
LEDGER = Path(os.environ.get("PQ_DS_LEDGER", "/private/tmp/nl_hard2_m9939/deepseek_ledger.jsonl"))
TAG = "deepseek41f-or-h2set"                                      # results/<TAG>-<arm>[/dev]/


def spent(ledger=None):
    ledger = Path(ledger or LEDGER)
    if not ledger.exists():
        return 0.0
    return sum(json.loads(l)["usd"] for l in open(ledger) if l.strip())


def record(entry, ledger=None):
    ledger = Path(ledger or LEDGER)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(entry) + "\n")
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def cost_of(call):
    if call.get("cost") is not None:
        return float(call["cost"]), "api"
    return (call.get("input", 0) * LIST_PRICE["input"] + call.get("output", 0) * LIST_PRICE["output"]) / 1e6, "list"


def guard(client, tag=""):
    """Wrap client.complete: refuse at the cap, log each call's cost in the ledger."""
    complete = client.complete

    def capped(*args, **kwargs):
        total = spent()
        if total >= CAP_USD:
            print(f"DeepSeek spending cap reached: {total:.4f} of {CAP_USD} USD; no more calls", flush=True)
            os._exit(4)
        n = len(client.calls)
        try:
            return complete(*args, **kwargs)
        finally:
            for c in client.calls[n:]:
                usd, source = cost_of(c)
                record({"time": time.strftime("%FT%T"), "tag": tag, "usd": usd, "source": source,
                        "input": c.get("input"), "output": c.get("output"), "host": c.get("host"),
                        "finish": c.get("finish")})

    client.complete = capped
    return client


def apply():
    import arms
    assert arms.MODEL == MODEL and arms.OPENROUTER, "the DeepSeek environment is not set (lucha/h4l_cell.py)"
    make = arms.openrouter_client

    def openrouter_client():
        provider, client = make()
        payload = client._payload

        def pinned(messages, tools, temperature):
            p = payload(messages, tools, temperature)
            p["provider"] = HOST
            p["reasoning"] = REASONING
            p["seed"] = SEED
            return p

        client._payload = pinned
        client._http.headers["X-Title"] = CLIENT_NAME
        client._http.headers.pop("HTTP-Referer", None)
        return provider, guard(client, os.environ.get("PQ_RESULTS_TAG", ""))

    arms.openrouter_client = openrouter_client
