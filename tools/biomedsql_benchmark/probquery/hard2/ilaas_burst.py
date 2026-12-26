"""PROTOCOL_HARD2.md: the headroom of the ILAAS endpoint (the model of every arm), from bursts of N tiny requests in
parallel; after a17_ratelimits.py. Prints status codes, rate-limit headers and times only, never the key (read from
ILAAS_API_KEY in the environment).

    python hard2/ilaas_burst.py N [ROUNDS]
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY = os.environ["ILAAS_API_KEY"]
URL = "https://devllm.ilaas.fr/v1/chat/completions"
BODY = json.dumps({"model": "qwen-3.8-27b", "max_tokens": 8, "temperature": 0,
                   "messages": [{"role": "user", "content": "Reply OK."}]}).encode()


def call(_):
    req = urllib.request.Request(URL, BODY, {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t = time.time()
    try:
        r = urllib.request.urlopen(req, timeout=300)
        code, h = r.status, r.headers
    except urllib.error.HTTPError as e:
        code, h = e.code, e.headers
    except Exception as e:  # noqa: BLE001
        return type(e).__name__, {}, time.time() - t
    return code, {k: v for k, v in h.items() if "ratelimit" in k.lower() or k.lower() == "retry-after"}, time.time() - t


n, rounds = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1
for r in range(rounds):
    t = time.time()
    with ThreadPoolExecutor(n) as ex:
        out = list(ex.map(call, range(n)))
    print(f"round {r}: n={n} statuses {sorted(str(c) for c, _, _ in out)} in {time.time() - t:.1f}s; "
          f"slowest request {max(s for _, _, s in out):.1f}s", flush=True)
    last = max((h for _, h, _ in out), key=len)
    for k in sorted(last):
        print(f"  {k}: {last[k]}")
    time.sleep(5)
