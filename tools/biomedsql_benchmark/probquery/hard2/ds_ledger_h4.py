"""The DeepSeek spending ledger of PROTOCOL_HARD2_V4.md, as it stands (not frozen): every call, all counted under the
$10 cap (deepseek_h4.spent sums every line). Calls of a development cell (results/<tag>/dev/) are development spend.

    python hard2/ds_ledger_h4.py OUT.txt        # also copies the ledger next to OUT (OUT stem + .jsonl)
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deepseek_h4 as DS  # noqa: E402


def main():
    out = Path(sys.argv[1])
    rows = [json.loads(l) for l in open(DS.LEDGER) if l.strip()]
    shutil.copyfile(DS.LEDGER, out.with_suffix(".jsonl"))
    L = [f"# Written by hard2/ds_ledger_h4.py from {DS.LEDGER}",
         f"calls: {len(rows)}; total {DS.spent():.6f} USD of the {DS.CAP_USD} USD cap; "
         f"first {rows[0]['time'] if rows else '-'}, last {rows[-1]['time'] if rows else '-'}",
         f"tags: {sorted({r['tag'] for r in rows})}; hosts: {sorted({r.get('host') for r in rows})}; "
         f"cost source: {sorted({r.get('source') for r in rows})}",
         "kind: development spend (the OpenRouter gate of 2027-01-02, development questions H21-6 and H21-7 of the "
         "SQL arm, results/deepseek41f-or-h2set-s/dev/S1.jsonl); no scored call",
         f"remaining under the cap: {DS.CAP_USD - DS.spent():.6f} USD"]
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
