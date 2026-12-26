"""Reference answers for the templates H21..H40 (see ``questions_hard2.py``).

Each template is a function ``f(db, **params)`` returning a list of ``Unit``s;
the answer is the sum of P(unit) (here always one unit: a probability).
Events are built with the algebra of ``gold.py`` plus ``at_least``; compute them
with ``hard_algebra.exact_bdd`` (``gold.exact`` does not know ``at_least``).

"Under heading H" always means H itself or any heading reached from H by one
or more steps from a parent to a child in ``mesh_parent``.
"""

from collections import defaultdict
from pathlib import Path

import pandas as pd

from gold import DB, Unit, all_, any_, not_, row
from hard_algebra import at_least

NOT_GENES = {"novel_or_none", "", "NONE"}
DISEASES = ["AD", "PD", "ALS", "FTD", "LBD", "PSP"]


class HardDB(DB):
    """``DB`` plus the MeSH hierarchy (children by parent), and no non-genes."""

    def __init__(self, data=None):
        data = Path(data) if data else Path(__file__).resolve().parent / "data"
        super().__init__(data)
        for index in (self.E_by, self.C_by):
            for key in [k for k in index if k[0] in NOT_GENES]:
                del index[key]
        self.children, self.parents = defaultdict(list), defaultdict(list)
        for c, p in pd.read_parquet(data / "mesh_parent.parquet").itertuples(index=False):
            self.children[p].append(c)
            self.parents[c].append(p)
        self._under = {}

    def headings(self):
        """Every heading of the hierarchy or of an indication, sorted."""
        return sorted(set(self.children) | set(self.parents) | set(self.drugs_of))

    def ancestors(self, h):
        """The heading h and every heading above it."""
        seen, todo = {h}, [h]
        while todo:
            for p in self.parents[todo.pop()]:
                if p not in seen:
                    seen.add(p)
                    todo.append(p)
        return seen

    def under(self, h):
        """The heading h and every heading below it (parent-to-child steps)."""
        if h not in self._under:
            seen, todo = {h}, [h]
            while todo:
                for c in self.children[todo.pop()]:
                    if c not in seen:
                        seen.add(c)
                        todo.append(c)
            self._under[h] = seen
        return self._under[h]

    def ind_under(self, x, h):
        """The indications of drug x under h, sorted."""
        u = self.under(h)
        return sorted(m for m in self.I_by[x] if m in u)

    def drugs_under(self, h):
        """The drugs with at least one indication under h, sorted."""
        return sorted({x for m in self.under(h) for x in self.drugs_of[m]})


# ---------------------------------------------------------------- helpers

def ev(d, g, D):
    """Dataset d is reliable and its test is evidence that g mediates D."""
    return all_(row(("R", d)), row(("E", d, g, D)))


def backed(db, g, D, keep=lambda d: True):
    """g has evidence for D in some reliable dataset (among those kept)."""
    return any_(*[ev(d, g, D) for d in sorted(db.E_by[(g, D)]) if keep(d)])


def succ(db, x, h):
    """Drug x succeeds for at least one indication under h."""
    return any_(*[row(("I", x, m)) for m in db.ind_under(x, h)])


def more(a, b):
    """Strictly more of the events a hold than of the events b."""
    return any_(*[all_(at_least(k, *a), not_(at_least(k, *b)))
                  for k in range(1, len(a) + 1)])


def exactly_one(events):
    return all_(at_least(1, *events), not_(at_least(2, *events)))


# ---------------------------------------------------------------- templates

def h21(db, g, h, D):
    return [Unit(exactly_one([backed(db, g, D), backed(db, h, D)]))]


def h22(db, g, h, D, k):
    ds = sorted(set(db.E_by[(g, D)]) | set(db.E_by[(h, D)]))
    per_ds = [all_(row(("R", d)), any_(*[row(("E", d, z, D)) for z in (g, h)
                                          if d in db.E_by[(z, D)]])) for d in ds]
    return [Unit(at_least(k, *per_ds))]


def h23(db, g, D):
    snps = [row(("C", s, g, D)) for s in sorted(db.C_by[(g, D)])]
    return [Unit(all_(backed(db, g, D), not_(any_(*snps))))]


def h24(db, g, D1, D2):
    parts = []
    for d in sorted(db.E_by[(g, D1)]):
        if db.organ[d] != "brain":
            continue
        e = [row(("R", d)), row(("E", d, g, D1))]
        if d in db.E_by[(g, D2)]:
            e.append(not_(row(("E", d, g, D2))))
        parts.append(all_(*e))
    return [Unit(any_(*parts))]


def h25(db, x, H):
    inside = set(db.ind_under(x, H))
    outside = [row(("I", x, m)) for m in sorted(db.I_by[x]) if m not in inside]
    return [Unit(all_(succ(db, x, H), not_(any_(*outside))))]


def h26(db, H, k):
    return [Unit(at_least(k, *[succ(db, x, H) for x in db.drugs_under(H)]))]


def h27(db, x, A, B):
    a = [row(("I", x, m)) for m in db.ind_under(x, A)]
    b = [row(("I", x, m)) for m in db.ind_under(x, B)]
    return [Unit(more(a, b))]


def h28(db, x, H):
    return [Unit(succ(db, x, H),
                 given=any_(*[succ(db, y, H) for y in db.drugs_under(H)]))]


def h29(db, g, D1, D2):
    both = sorted(set(db.E_by[(g, D1)]) & set(db.E_by[(g, D2)]))
    same = any_(*[all_(row(("R", d)), row(("E", d, g, D1)), row(("E", d, g, D2)))
                  for d in both])
    # 'same' first: the BDD variable order then keeps each dataset's rows together.
    return [Unit(all_(not_(same), backed(db, g, D1), backed(db, g, D2)))]


def h30(db, g):
    ad = [row(("C", s, g, "AD")) for s in sorted(db.C_by[(g, "AD")])]
    pd_ = [row(("C", s, g, "PD")) for s in sorted(db.C_by[(g, "PD")])]
    return [Unit(more(ad, pd_))]


def h31(db, g, D):
    ds = [ev(d, g, D) for d in sorted(db.E_by[(g, D)])]
    snps = [row(("C", s, g, D)) for s in sorted(db.C_by[(g, D)])]
    return [Unit(more(ds, snps))]


def h32(db, g, D):
    ds = sorted(db.E_by[(g, D)])
    inb = [ev(d, g, D) for d in ds if db.organ[d] == "brain"]
    out = [ev(d, g, D) for d in ds if db.organ[d] != "brain"]
    return [Unit(not_(more(inb, out)))]


def h33(db, g, D):
    ds = sorted(db.E_by[(g, D)])
    one = exactly_one([ev(d, g, D) for d in ds])
    return [Unit(all_(one, any_(*[ev(d, g, D) for d in ds if db.organ[d] == "brain"])),
                 given=one)]


def h34(db, g, D):
    blood = lambda d: db.organ[d] == "blood"
    return [Unit(backed(db, g, D), given=not_(backed(db, g, D, blood)))]


def h35(db, g, D, ds):
    return [Unit(ev(ds, g, D),
                 given=at_least(2, *[ev(d, g, D) for d in sorted(db.E_by[(g, D)])]))]


def h36(db, H):
    return [Unit(any_(*[all_(*[row(("I", x, m)) for m in db.ind_under(x, H)])
                        for x in db.drugs_under(H)]))]


def h37(db, g, k):
    return [Unit(at_least(k, *[backed(db, g, D) for D in DISEASES]))]


def h38(db, g, h, D):
    S = [d for d in sorted(db.E_by[(g, D)]) if db.organ[d] == "brain"]
    hold = [ev(d, g, D) for d in S]
    follows = [not_(all_(ev(d, g, D), not_(row(("E", d, h, D)))))
               if d in db.E_by[(h, D)] else not_(ev(d, g, D)) for d in S]
    return [Unit(all_(any_(*hold), *follows))]


def h39(db, g, H):
    drugs = sorted(x for x in db.drugs_under(H) if x in db.approved and g in db.T[x])
    return [Unit(at_least(2, *[succ(db, x, H) for x in drugs]))]


def h40(db, A, B):
    return [Unit(more([succ(db, x, A) for x in db.drugs_under(A)],
                      [succ(db, x, B) for x in db.drugs_under(B)]))]


TEMPLATES = {f"H{n}": f for n, f in zip(range(21, 41), [
    h21, h22, h23, h24, h25, h26, h27, h28, h29, h30,
    h31, h32, h33, h34, h35, h36, h37, h38, h39, h40])}
