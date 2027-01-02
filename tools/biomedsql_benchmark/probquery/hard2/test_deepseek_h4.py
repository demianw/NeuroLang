"""Tests of hard2/deepseek_h4.py and of the cap in lucha/h4l_cell.py, with no paid call (a mock transport).

    python hard2/test_deepseek_h4.py      # prints PASS or FAIL per case; no key needed (a dummy one is used)

1. request: the request the client sends has the pinned model, host (fallbacks off), reasoning, seed, temperature 0,
   max_tokens 8000, the usage field, and the generic client name header;
2. ledger: each call's cost (as the mock API returns it, or the tokens at the list price when it returns none) is
   appended to the ledger; at the cap the next call ends the process with exit code 4 before any request;
3. cell: lucha/h4l_cell.py starts no question when the ledger is at the cap (exit 4, no record).
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "hard2")]


def child(case, ledger):
    """Runs in a fresh process: the DeepSeek client on a mock transport."""
    import httpx
    import deepseek_h4 as DS
    os.environ.update(DS.ENV)
    import arms
    DS.apply()
    sent = []
    costs = iter([4.0, None, 6.0, 4.0, 4.0])

    def handler(request):
        sent.append({"body": json.loads(request.content), "headers": dict(request.headers)})
        cost = next(costs)
        usage = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000, **({"cost": cost} if cost is not None else {})}
        return httpx.Response(200, json={"provider": "DeepInfra", "choices": [
            {"message": {"content": "ANSWER 0.5"}, "finish_reason": "stop"}], "usage": usage})

    provider, client = arms.openrouter_client()
    client._http = httpx.Client(base_url=provider.base_url, headers=dict(client._http.headers),
                                transport=httpx.MockTransport(handler))
    n = 1 if case == "request" else 5
    for i in range(n):
        client.complete([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}])
        print(json.dumps({"call": i + 1, "spent": DS.spent(), "request": sent[-1]}), flush=True)


def check_request(lines):
    import deepseek_h4 as DS
    r = json.loads(lines[-1])["request"]
    b, h = r["body"], r["headers"]
    return (b["model"] == DS.MODEL and b["provider"] == DS.HOST and b["provider"]["allow_fallbacks"] is False
            and b["reasoning"] == DS.REASONING and b["seed"] == DS.SEED and b["temperature"] == 0.0
            and b["max_tokens"] == 8000 and b["usage"] == {"include": True}
            and h.get("x-title") == DS.CLIENT_NAME and "http-referer" not in h and h.get("authorization"))


def main():
    import deepseek_h4 as DS
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "OPENROUTER_API_KEY": "dummy-not-a-key", "PQ_DS_LEDGER": f"{tmp}/ledger.jsonl"}
        p = subprocess.run([sys.executable, "-W", "ignore", __file__, "request"], env=env, capture_output=True, text=True)
        good = p.returncode == 0 and check_request(p.stdout.strip().splitlines())
        print("PASS" if good else "FAIL", "request: pinned model, host, reasoning, seed, generic client name",
              "" if good else (p.stdout + p.stderr)[-800:])
        ok = ok and bool(good)

        env["PQ_DS_LEDGER"] = f"{tmp}/ledger2.jsonl"
        p = subprocess.run([sys.executable, "-W", "ignore", __file__, "ledger"], env=env, capture_output=True, text=True)
        led = [json.loads(l) for l in open(f"{tmp}/ledger2.jsonl")]
        calls = [l for l in p.stdout.splitlines() if l.startswith("{")]
        list_cost = DS.LIST_PRICE["input"] + DS.LIST_PRICE["output"]      # 1M tokens each way
        good = (p.returncode == 4 and len(calls) == 3 and [e["usd"] for e in led] == [4.0, list_cost, 6.0]
                and [e["source"] for e in led] == ["api", "list", "api"] and "spending cap reached" in p.stdout)
        print("PASS" if good else "FAIL", f"ledger: 3 calls logged ({sum(e['usd'] for e in led):.2f} USD), "
              f"the 4th refused with exit {p.returncode}", "" if good else (p.stdout + p.stderr)[-800:])
        ok = ok and bool(good)

        ledger3 = Path(f"{tmp}/ledger3.jsonl")
        ledger3.write_text(json.dumps({"usd": DS.CAP_USD}) + "\n")
        env["PQ_DS_LEDGER"] = str(ledger3)
        res = PQ / "results" / f"{DS.TAG}-n" / "dev" / "S2.jsonl"
        before = res.exists() and res.read_text()
        p = subprocess.run([sys.executable, "-W", "ignore", str(PQ / "lucha" / "h4l_cell.py"), "deepseek", "n", "1",
                            "--dev"], env=env, capture_output=True, text=True, cwd=PQ)
        after = res.exists() and res.read_text()
        good = p.returncode == 4 and before == after and "spending cap is reached" in p.stdout
        print("PASS" if good else "FAIL", f"cell: no question started at the cap (exit {p.returncode})",
              "" if good else (p.stdout + p.stderr)[-800:])
        ok = ok and bool(good)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(sys.argv[1], os.environ.get("PQ_DS_LEDGER"))
    else:
        main()
