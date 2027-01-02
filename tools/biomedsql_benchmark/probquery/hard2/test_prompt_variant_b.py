"""Check of hard2/prompt_variant_b.py (no model call, no engine build): after apply(), the system message each arm
sends ends with the sentence, once, and variant A (no apply) has none of it.

    PQ_MESH=E PQ_SQL_RULES=explicit python hard2/test_prompt_variant_b.py OUT.txt

- NeuroLang (N, NL): the agent's own method (neurolang_apps.utils.llm.agent.Agent.system_prompt, the one the ReAct loop
  puts in the system message) called on a stand-in agent, so the path agent -> prompts.system_prompt is the one run;
- SQL and ProvSQL: sql_agent.system_prompt / provsql_agent.system_prompt, the module globals their run loops call
  when they build the system message (sql_agent.py, provsql_agent.py).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "hard2")]

import provsql_agent  # noqa: E402
import sql_agent  # noqa: E402
from neurolang_apps.utils.llm import agent as nl_agent  # noqa: E402

import prompt_variant_b as B  # noqa: E402


def nl_prompt():
    stub = SimpleNamespace(examples=[], language="datalog", config=SimpleNamespace(few_shot_k=0), exclude_question=None,
                           context=SimpleNamespace(schema_summary=lambda: "<predicates>"), strategy="react",
                           description="<description>", guidance="<guidance>",
                           _engine_text=lambda given, key: given)
    cls = next(c for c in vars(nl_agent).values() if isinstance(c, type) and "system_prompt" in vars(c)
               and "_engine_text" in vars(c))
    return cls.system_prompt(stub, "a question")


def prompts():
    return {"NeuroLang": nl_prompt(), "SQL": sql_agent.system_prompt(), "ProvSQL": provsql_agent.system_prompt()}


def main():
    out = sys.argv[1]
    a = prompts()
    B.apply()
    B.apply()                       # twice: the sentence must still appear once
    b = prompts()
    lines = ["# Written by hard2/test_prompt_variant_b.py", f"sentence: {B.SENTENCE}",
             "arm | A holds the sentence | B ends with it | times in B | B = A + blank line + sentence"]
    ok = True
    for arm in a:
        row = (B.SENTENCE in a[arm], b[arm].endswith(B.SENTENCE), b[arm].count(B.SENTENCE),
               b[arm] == a[arm] + "\n\n" + B.SENTENCE)
        ok &= row == (False, True, 1, True)
        lines.append(f"{arm} | " + " | ".join(map(str, row)))
    lines.append(f"ALL PASS: {ok}")
    Path(out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
