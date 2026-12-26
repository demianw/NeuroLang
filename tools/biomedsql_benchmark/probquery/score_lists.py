"""Amendment 21 (draft): scoring. A number is right iff |a-g| <= min(max(0.05 g, 1e-4), 0.01). A list is right iff its
keys are exactly the gold keys and every number is right. python score_lists.py SET results/TAG/[dev/]ARM.jsonl ..."""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent

def close(a, g):
    return a is not None and abs(a - g) <= min(max(0.05 * g, 1e-4), 0.01)

def key(k):
    k = str(k).lower().strip(" '\".,")
    for p in ("region ", "parcel ", "the "):
        k = k.removeprefix(p)
    return k[:-2] if k.endswith(".0") else k

def score(answer, gold):
    """(keys right, all right)"""
    if "rows" not in gold:
        ok = isinstance(answer, (int, float)) and close(answer, gold["gold"])
        return ok, ok
    if not isinstance(answer, list):
        return False, False
    g = {key(k): v for k, v in gold["rows"]}
    a = {key(k): v for k, v in answer}
    keys = len(answer) == len(g) and set(a) == set(g)
    return keys, keys and all(close(a[k], g[k]) for k in g)

if __name__ == "__main__":
    gold = json.load(open(H / f"gold_{sys.argv[1]}.json"))
    for f in sys.argv[2:]:
        rs = [json.loads(l) for l in open(f)]
        sc = [score(r.get("answer"), gold[r["id"]]) for r in rs]
        print(f"{f}: answered {sum(r.get('answer') is not None for r in rs)}/{len(rs)}, keys right {sum(k for k, _ in sc)}, right {sum(a for _, a in sc)}")
        for r, (k, a) in zip(rs, sc):
            print(f"  {r['id']:16s} keys {int(k)} right {int(a)} steps {r['steps']} {str(r.get('error', ''))[:60]}")
