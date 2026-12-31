"""Exact P(ev_a xor ev_b) of toy2.py (fill facts do not touch the events): datasets are independent."""
import sys
for case in sys.argv[1:]:
    nA, nB, nS = map(int, case.split())
    t, r = 0.09, 0.9
    na_s = 1 - r * t; nb_s = na_s; nab_s = (1 - r) + r * (1 - t) ** 2  # shared dataset
    na_o = 1 - r * t  # dataset with only one of the genes
    pna = na_s ** nS * na_o ** (nA - nS); pnb = nb_s ** nS * na_o ** (nB - nS)
    pnab = nab_s ** nS * na_o ** (nA - nS) * na_o ** (nB - nS)
    pa, pb = 1 - pna, 1 - pnb
    pab = 1 - pna - pnb + pnab
    print(f"{case}: exact {pa + pb - 2 * pab:.10f}")
