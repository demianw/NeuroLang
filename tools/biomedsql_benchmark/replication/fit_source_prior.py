"""Fit the prior (a, b) of support_by_source by likelihood.

    python fit_source_prior.py SMR.parquet

Every source is held out in turn. A row is a (gene, disease) pair that the
held-out source and at least one other source tested, with k >= 1 of the n
other sources finding it. The likelihood is the beta-binomial of k and of the
held-out outcome y, conditioned on k >= 1, the rows' selection. a and b are
kept above exp(-7) and below exp(4). The fit uses all the rows: it is the
prior for new pairs, not one to score on these.
"""

import sys

import numpy as np
import pandas as pd
from neurolang_apps.utils.engines.biomedsql.init import source_tests
from scipy.optimize import minimize
from scipy.special import betaln

LOG_BOUNDS = (-7, 4)


def held_out_rows(tests):
    """k, n and y of each held-out source and pair with k >= 1."""
    pair = tests.groupby(["Gene", "Disease"], observed=True).found
    k = pair.transform("sum") - tests.found
    n = pair.transform("size") - 1
    keep = k >= 1
    return k[keep].values, n[keep].values, tests.found[keep].values


def negative_log_likelihood(log_ab, k, n, y):
    a, b = np.exp(np.clip(log_ab, *LOG_BOUNDS))
    joint = betaln(a + k + y, b + n - k + 1 - y) - betaln(a, b)
    none = np.exp(betaln(a, b + n) - betaln(a, b))
    return -(joint - np.log1p(-np.minimum(none, 1 - 1e-12))).sum()


def main(smr_path):
    smr = pd.read_parquet(
        smr_path,
        columns=["Omic", "Source", "Gene", "Disease", "p_SMR_multi",
                 "p_HEIDI"],
    )
    k, n, y = held_out_rows(source_tests(smr, ["atlas"]))
    fits = [
        minimize(negative_log_likelihood, start, (k, n, y),
                 method="Nelder-Mead")
        for start in ([0, 0], [-3, 0], [-5, -1])
    ]
    best = min(fits, key=lambda fit: fit.fun)
    a, b = np.exp(np.clip(best.x, *LOG_BOUNDS))
    print(f"{len(k)} rows, {y.mean():.3f} found: a={a:.4f} b={b:.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
