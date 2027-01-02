"""Prompt variant B of DRAFT_RIGHT_ON_EVERY_COPY.md (not frozen): one sentence, the same in every arm, added as the
last paragraph of the system prompt of arms N and NL (NeuroLang), S (SQL) and P (ProvSQL). Variant A is the prompts
unchanged.

    import prompt_variant_b; prompt_variant_b.apply()     # before the arms build their first prompt

    python hard2/prompt_variant_b.py prompts      # writes results/hard2/prompts_b/ (as hard2/prompts_h2.py writes A)
    python hard2/prompt_variant_b.py leaks        # leak check of B, as hard2/leaks_h2.py: results/hard2/leaks_b.txt
    python hard2/prompt_variant_b.py compare      # B against A (results/hard2/prompts_v4/), sha256 of both sets:
                                                  # results/hard2/prompts_b_vs_a.txt

Both commands run the frozen scripts' own code with the sentence added and their output paths changed; the frozen
files are not edited.
"""
import os
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
SENTENCE = ("Your program must also give the right answer on other tables with the same schema: "
            "do not write rows or values read from the tables into it.")


def _add(f):
    def wrapped(*a, **k):
        return f(*a, **k) + "\n\n" + SENTENCE
    wrapped.variant_b = True
    return wrapped


def wrap(*modules):
    for mod in modules:
        if not getattr(mod.system_prompt, "variant_b", False):
            mod.system_prompt = _add(mod.system_prompt)


def apply():
    """Wrap the three prompt builders (NeuroLang's prompts.system_prompt, sql_agent's, provsql_agent's); call it
    where the arms are imported, with the arms' PQ_* settings already in the environment."""
    sys.path.insert(0, str(PQ))
    from neurolang_apps.utils.llm import prompts
    import provsql_agent
    import sql_agent
    wrap(prompts, sql_agent, provsql_agent)


def _run(script, replacements):
    """Run a frozen script's own source with REPLACEMENTS (each old text found exactly once)."""
    src = (PQ / "hard2" / script).read_text()
    for old, new in replacements:
        assert src.count(old) == 1, (script, old)
        src = src.replace(old, new)
    sys.path.insert(0, str(PQ / "hard2"))
    exec(compile(src, f"{script} (variant B)", "exec"), {"__name__": "__main__", "__file__": str(PQ / "hard2" / script)})


W = "import prompt_variant_b as _b; _b.wrap({})\n"


def main():
    if sys.argv[1] == "prompts":
        _run("prompts_h2.py", [
            ('OUT = PQ / "results" / "hard2" / "prompts"\n', 'OUT = PQ / "results" / "hard2" / "prompts_b"\n'),
            ("from neurolang_apps.utils.llm import prompts  # noqa: E402\n",
             "from neurolang_apps.utils.llm import prompts  # noqa: E402\n" + W.format("prompts")),
            ("import provsql_agent  # noqa: E402\n",
             "import provsql_agent  # noqa: E402\n" + W.format("sql_agent, provsql_agent")),
            ('"Written by hard2/prompts_h2.py\\n"',
             '"Written by hard2/prompt_variant_b.py prompts (hard2/prompts_h2.py with the sentence of variant B)\\n"')])
    elif sys.argv[1] == "leaks":
        _run("leaks_h2.py", [
            ('P = PQ / "results" / "hard2" / "prompts"\n', 'P = PQ / "results" / "hard2" / "prompts_b"\n'),
            ('(PQ / "results" / "hard2" / "leaks.txt")', '(PQ / "results" / "hard2" / "leaks_b.txt")'),
            ('"# Written by hard2/leaks_h2.py"',
             '"# Written by hard2/prompt_variant_b.py leaks (hard2/leaks_h2.py on results/hard2/prompts_b/)"')])
    elif sys.argv[1] == "compare":
        import hashlib
        R = PQ / "results" / "hard2"
        L = ["# Written by hard2/prompt_variant_b.py compare", f"sentence of variant B: {SENTENCE}", "",
             "file | B is A plus the sentence as its last paragraph | B identical to A | sha256 A | sha256 B"]
        for f in sorted(p.name for p in (R / "prompts_v4").glob("*.txt")):
            a, b = (R / "prompts_v4" / f).read_text(), (R / "prompts_b" / f).read_text()
            h = [hashlib.sha256((R / d / f).read_bytes()).hexdigest() for d in ("prompts_v4", "prompts_b")]
            L.append(f"{f} | {b == a[:-1] + chr(10) * 2 + SENTENCE + chr(10)} | {a == b} | {h[0]} | {h[1]}")
        for f in ("leaks_v4.txt", "leaks_b.txt"):
            t = (R / f).read_text()
            L.append(f"{f}: {t.strip().splitlines()[-1]}; sha256 {hashlib.sha256(t.encode()).hexdigest()}")
        a, b = ((R / f).read_text().splitlines()[1:] for f in ("leaks_v4.txt", "leaks_b.txt"))
        L.append(f"leak check outputs identical below their first line: {a == b}")
        (R / "prompts_b_vs_a.txt").write_text("\n".join(L) + "\n")
        print("\n".join(L))


if __name__ == "__main__":
    main()
