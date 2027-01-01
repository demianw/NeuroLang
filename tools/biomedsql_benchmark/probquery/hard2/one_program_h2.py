"""One program, as the arms evaluate a final query (datalog_agent.DatalogArm.evaluate), on the build of this Python.

    PYTHONHASHSEED=S PQ_SOLVERS=default|'' PQ_MESH=E python hard2/one_program_h2.py PROGRAM.txt

Prints the imported packages, the hash seed, the solver setting, the answer or error and the seconds.
"""
import os
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from forms_h2 import imports_line  # noqa: E402
from datalog_agent import DatalogArm  # noqa: E402

text = open(sys.argv[1]).read()
arm = DatalogArm()
t0 = time.time()
r = arm.evaluate(text)
print(imports_line(), f"| seed {os.environ.get('PYTHONHASHSEED')} | solvers {os.environ.get('PQ_SOLVERS') or 'lifted'} |",
      f"answer {r.get('answer')} | error {r.get('error', '')[:160]} | {time.time() - t0:.1f} s", flush=True)
