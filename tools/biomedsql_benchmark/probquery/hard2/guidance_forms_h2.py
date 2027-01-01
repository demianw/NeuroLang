"""The forms the guidance of the NeuroLang arms teaches, on toy data, against their possible-worlds values.

    PQ_SOLVERS=default|'' python hard2/guidance_forms_h2.py OUT.txt

The forms of PROTOCOL_HARD2_V2.md item 7: PROB[event // condition], EXPECT[f; event], exists(y; ...), a union through a
helper predicate (marked V2); and three combinations of them, with a bracket compared directly as the shipped reference
teaches (marked combined). Each program runs in a fresh NeurolangPDL with the solvers of engine.py (PQ_SOLVERS=default:
lifted then model counting; unset: lifted only) and the toy facts below; its expected value is computed here by
enumerating every world of the independent probabilistic facts. Right: within 1e-9; declined: the lifted solvers refuse
the query (lifted setting only). Prints the imported packages.
"""
import itertools
import os
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from forms_h2 import imports_line  # noqa: E402

A = [(0.5, "u", "v"), (0.4, "u", "w"), (0.3, "z", "v")]
B = [(0.6, "u"), (0.2, "z")]
C = [("u",), ("z",)]
FACTS = [("a",) + f[1:] for f in A] + [("b",) + f[1:] for f in B]
PROBS = [f[0] for f in A] + [f[0] for f in B]


def worlds():
    for bits in itertools.product((0, 1), repeat=len(FACTS)):
        w = {f for f, on in zip(FACTS, bits) if on}
        p = 1.0
        for q, on in zip(PROBS, bits):
            p *= q if on else 1 - q
        yield w, p


def prob(event):
    return sum(p for w, p in worlds() if event(w))


def expect(count):
    return sum(p * count(w) for w, p in worlds())


def a_uy(w):
    return any(f[:2] == ("a", "u") for f in w)


CASES = [  # (program, possible-worlds answer, source)
    ("ans(p) :- PROB[a('u', y) // b('u')] = p",
     {(prob(lambda w: a_uy(w) and ("b", "u") in w) / prob(lambda w: ("b", "u") in w),)}, "V2"),
    ("ans(p) :- PROB[exists(y; a('u', y)) // b('u')] = p",
     {(prob(lambda w: a_uy(w) and ("b", "u") in w) / prob(lambda w: ("b", "u") in w),)}, "combined"),
    ("ans(x, p) :- c(x), PROB[b(x) // exists(y; a(x, y))] = p",
     {(x, prob(lambda w, x=x: ("b", x) in w and any(f[:2] == ("a", x) for f in w))
       / prob(lambda w, x=x: any(f[:2] == ("a", x) for f in w))) for x in ("u", "z")}, "combined"),
    ("ans(n) :- EXPECT[1; exists(y; a(x, y))] = n",
     {(expect(lambda w: len({f[1] for f in w if f[0] == "a"})),)}, "V2"),
    ("ans(n) :- EXPECT[1; a(x, y)] = n",
     {(expect(lambda w: sum(f[0] == "a" for f in w)),)}, "V2"),
    ("ans(x, p) :- PROB[a(x, 'v')] = p",
     {(x, prob(lambda w, x=x: ("a", x, "v") in w)) for x in ("u", "z")}, "V2"),
    ("h(x) :- a(x, y)\nh(x) :- b(x)\nans(p) :- PROB[h('u')] = p",
     {(prob(lambda w: a_uy(w) or ("b", "u") in w),)}, "V2"),
    ("h(x) :- a(x, y)\nh(x) :- b(x)\nans(x) :- c(x), PROB[h(x)] > 0.5",
     {(x,) for x in ("u", "z")
      if prob(lambda w, x=x: any(f[:2] == ("a", x) for f in w) or ("b", x) in w) > 0.5}, "combined"),
]


DECLINED = ("NotUnate", "NonLiftable", "UnsupportedSolverError")


def run(prog):
    from neurolang.frontend import NeurolangPDL
    from neurolang.probabilistic import dalvi_suciu_lift, small_dichotomy_theorem_based_solver as sd
    solvers = {} if os.environ.get("PQ_SOLVERS") == "default" else dict(
        probabilistic_solvers=(sd.solve_succ_query, dalvi_suciu_lift.solve_succ_query),
        probabilistic_marg_solvers=(sd.solve_marg_query, dalvi_suciu_lift.solve_marg_query))
    nl = NeurolangPDL(**solvers)
    nl.add_probabilistic_facts_from_tuples(A, name="a")
    nl.add_probabilistic_facts_from_tuples(B, name="b")
    nl.add_tuple_set(C, name="c")
    with nl.scope:
        r = nl.execute_datalog_program(prog)
    return {tuple(t) for t in r}


def same(got, want):
    if len(got) != len(want):
        return False
    key = lambda t: tuple(str(v) for v in t if not isinstance(v, float))  # noqa: E731
    g, w = {key(t): t for t in got}, {key(t): t for t in want}
    return g.keys() == w.keys() and all(
        all(abs(x - y) < 1e-9 if isinstance(y, float) else x == y for x, y in zip(g[k], w[k])) for k in w)


def main():
    lines = [f"# Written by hard2/guidance_forms_h2.py; solvers {os.environ.get('PQ_SOLVERS') or 'lifted'}",
             imports_line()]
    n = {"right": 0, "declined": 0, "WRONG": 0, "ERROR": 0}
    for prog, want, source in CASES:
        try:
            got = run(prog)
            out = "right" if same(got, want) else "WRONG"
            res = f"{out} | got {sorted(got)} | possible worlds {sorted(want)}"
        except Exception as e:  # noqa: BLE001
            names = {c.__name__ for c in type(e).__mro__}
            out = "declined" if names & set(DECLINED) and os.environ.get("PQ_SOLVERS") != "default" else "ERROR"
            res = f"{out} {type(e).__name__}: {str(e)[:200]} | possible worlds {sorted(want)}"
        n[out] += 1
        lines.append(f"[{source}] {prog.replace(chr(10), ' | ')} -> {res}")
    lines.append(f"{len(CASES)} programs: " + ", ".join(f"{k} {v}" for k, v in n.items()))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(text)


if __name__ == "__main__":
    main()
