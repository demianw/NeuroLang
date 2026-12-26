"""The system prompt of each arm of PROTOCOL_HARD2.md, as the model sees it (no model call), in results/hard2/prompts/.

    PQ_SET=hard2 PQ_MESH=E python hard2/prompts_h2.py      # on the build of hard2/ENGINE, PQ_* of the arms unset

N and NL (the same prompt: they differ by the solvers only): written as prompts_a18.py writes them (the engine's predicates
replaced by a mark), and in two more files, its two parts: N_reference.txt, the language reference shipped with the
engine, and N_guidance.txt, the guidance of the first set rewritten to the new syntax (hard2/h2_run.py); N_guidance_v3.txt
is that guidance before the rewriting. S (S1E) and P (S3): checked byte for byte against the prompts of the first set,
results/prompts/a18/s1e_E_system_prompt.txt and s3_E_system_prompt.txt.
"""
import os
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PQ))
OUT = PQ / "results" / "hard2" / "prompts"
assert os.environ.get("PQ_MESH") == "E"
for k in ("PQ_GUIDANCE", "PQ_INSPECT", "PQ_SQL_RULES", "PQ_H2_GIVEN"):
    assert k not in os.environ, k
OUT.mkdir(parents=True, exist_ok=True)
lines = []

os.environ.update(PQ_GUIDANCE="v3", PQ_INSPECT="1")
import datalog_agent  # noqa: E402
from neurolang_apps.utils.llm import prompts  # noqa: E402

from h2_run import given_guidance  # noqa: E402

v3 = datalog_agent.GUIDANCE
guidance = given_guidance(v3)
reference = prompts.reference("datalog")
system = prompts.system_prompt("datalog", "<the engine's predicates, as in both arms>", [], "react", False,
                               datalog_agent.schema(datalog=True), guidance)
for name, text in (("N_guidance_v3", v3), ("N_guidance", guidance), ("N_reference", reference),
                   ("N_system_prompt", system)):
    (OUT / f"{name}.txt").write_text(text + "\n")
    lines.append(f"{name}: {len(text)} characters")
lines.append(f"guidance changed by the rewriting: {v3 != guidance}")

os.environ["PQ_SQL_RULES"] = "explicit"
import sql_agent  # noqa: E402
import provsql_agent  # noqa: E402

for name, text, old in (("S_system_prompt", sql_agent.system_prompt(), "s1e"),
                        ("P_system_prompt", provsql_agent.system_prompt(), "s3")):
    (OUT / f"{name}.txt").write_text(text + "\n")
    first = (PQ / "results" / "prompts" / "a18" / f"{old}_E_system_prompt.txt").read_text()
    lines.append(f"{name}: {len(text)} characters; identical to the first set's {old}: {first == text + chr(10)}")
(OUT / "README.txt").write_text("Written by hard2/prompts_h2.py\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
