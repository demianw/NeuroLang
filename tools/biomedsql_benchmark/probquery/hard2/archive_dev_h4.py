"""Keeps the development records of V4 apart, marked with their engine (not frozen): copies every development record
file of the preliminary runs (Qwen on ILAAS: arms n nl s; DeepSeek V4 Flash on Albert: n s) into
results/hard2/v4/dev_<engine>/<tag>/dev/, with ENGINE (the engine commit, from hard2/ENGINE_V4) and SHA256SUMS. These
records are never pooled with records of another engine.

    python hard2/archive_dev_h4.py
"""
import hashlib
import shutil
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PQ / "hard2"))
import albert_h4 as AL  # noqa: E402
import cell as C  # noqa: E402

engine = (PQ / "hard2" / "ENGINE_V4").read_text().split()[0]
out = PQ / "results" / "hard2" / "v4" / f"dev_{engine[:9]}"
sums = []
for tag in [C.tag(a, 1) for a in ("n", "nl", "s")] + [f"{AL.TAG}-{a}" for a in ("n", "s")]:
    for f in sorted((PQ / "results" / tag / "dev").glob("*.jsonl")):
        d = out / tag / "dev"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, d / f.name)
        sums.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {tag}/dev/{f.name}")
(out / "ENGINE").write_text(engine + "\n")
(out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
print(out, len(sums), "files; engine", engine)
