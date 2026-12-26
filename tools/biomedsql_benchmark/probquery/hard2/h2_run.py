"""The second set of harder templates (PROTOCOL_HARD2.md): the frozen run.py, with the guidance of the NeuroLang arms in the
syntax of the pinned engine.

    PQ_SET=hard2 PQ_MESH=E ... python hard2/h2_run.py S1|S2|S3 [run.py's options]

PQ_H2_GIVEN=1 (arms N and NL): the guidance of the first set (PQ_GUIDANCE=v3 PQ_INSPECT=1: the biomedsql language notes,
the uncertainty paragraph, the form of the answer, the rules of amendments 5 to 7) rewritten mechanically, as in
a26_run.py: ``|`` written ``//`` (amend23_replay.translate), then the forms where ``//`` always means "given"
(n5/given_syntax.py). The language reference of the system prompt is the one shipped with the engine, unchanged. The arms
N and NL differ only by PQ_SOLVERS (engine.py). S1 and S3 run as run.py, with nothing changed.
"""
import os
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "n5")]


def given_guidance(text):
    from amend23_replay import translate
    from given_syntax import given
    return given(translate(text))


if os.environ.get("PQ_H2_GIVEN") == "1":
    import datalog_agent
    datalog_agent.GUIDANCE = given_guidance(datalog_agent.GUIDANCE)

import run  # noqa: E402

if __name__ == "__main__":
    run.main()
