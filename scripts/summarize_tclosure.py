#!/usr/bin/env python3
"""Summarise template_closure.py outputs (data/tclosure/n<N>_{ml,mcmc}.json).

For each decay count and head set: for g.s., ->3.904, 0+_2 (->3.353), the sum of the
13 small primaries, and N: mean bias, RMS scatter of the ML estimates around the
truth, median ML pull and robust pull width, fraction of fits at a bound; for MCMC
replicas: posterior-median bias and 68% / 90% interval coverage (per quantity,
pooled over replicas).
"""
import glob
import json
import sys
from collections import defaultdict

import numpy as np


def quantities(v, prim):
    v = np.asarray(v)
    i3904 = prim.index(3.904)
    i02 = prim.index(3.353)
    small = [i for i in range(len(prim)) if i not in (0, i3904, i02)]
    return {"g.s.": v[0], "3.904": v[i3904], "0+2": v[i02], "small": v[small].sum(), "N": v[-2]}


def main() -> int:
    d = sys.argv[1] if len(sys.argv) > 1 else "data/tclosure"
    fits = defaultdict(list)
    meta = {}
    for f in glob.glob(f"{d}/n*_*.json"):
        r = json.load(open(f))
        meta[r["n_decays"]] = r
        for x in r["fits"]:
            fits[(r["n_decays"], x["set"])].append(x)
    for (n, s), lst in sorted(fits.items(), key=lambda k: (-k[0][0], k[0][1])):
        r = meta[n]
        prim, t = r["primaries"], np.array(r["truth"] + [0.0, 0.0])
        t[-2] = n
        tq = quantities(t, prim)
        print(f"\n### {n} decays, set {s}: {len(lst)} replicas (mean {np.mean([x['n_sel'] for x in lst]):.0f} "
              f"selected events), at bound {np.mean([x['at_bound'] for x in lst]):.0%}")
        print(f"{'qty':6s} {'truth':>7s} | {'ML bias':>8s} {'ML rms':>7s} {'pull med/w':>11s} | "
              f"{'MCMC med bias':>13s} {'cov68':>6s} {'cov90':>6s} (n)")
        for k in tq:
            ml = np.array([quantities(x["ml_val"], prim)[k] for x in lst])
            # error of a sum of fractions is not stored: pulls only for single entries and N
            if k in ("g.s.", "3.904", "0+2", "N"):
                idx = {"g.s.": 0, "3.904": prim.index(3.904), "0+2": prim.index(3.353), "N": -2}[k]
                e = np.array([x["ml_err"][idx] for x in lst])
                ok = e > 0
                p = (ml[ok] - tq[k]) / e[ok]
                pull = f"{np.median(p):+5.2f}/{1.4826 * np.median(np.abs(p - np.median(p))):4.2f}" if ok.any() else "   -"
            else:
                pull = "   -"
            mc = [x for x in lst if "post_med" in x]
            if mc:
                med = np.array([quantities(x["post_med"], prim)[k] for x in mc])
                if k == "small":
                    cov68 = cov90 = float("nan")
                else:
                    lo68 = np.array([quantities(x["post_q16"], prim)[k] for x in mc])
                    hi68 = np.array([quantities(x["post_q84"], prim)[k] for x in mc])
                    lo90 = np.array([quantities(x["post_q05"], prim)[k] for x in mc])
                    hi90 = np.array([quantities(x["post_q95"], prim)[k] for x in mc])
                    cov68 = np.mean((lo68 <= tq[k]) & (tq[k] <= hi68))
                    cov90 = np.mean((lo90 <= tq[k]) & (tq[k] <= hi90))
                mcs = f"{np.mean(med - tq[k]):+13.4f} {cov68:6.0%} {cov90:6.0%} ({len(mc)})"
            else:
                mcs = ""
            fmt = (lambda z: f"{z:8.1f}") if k == "N" else (lambda z: f"{z:+8.4f}")
            print(f"{k:6s} {tq[k]:7.3f} | {fmt(np.mean(ml - tq[k]))} {np.sqrt(np.mean((ml - tq[k]) ** 2)):7.4f} "
                  f"{pull:>11s} | {mcs}")
    # all-primary MCMC coverage pooled
    print("\nMCMC coverage pooled over all 16 primaries:")
    for (n, s), lst in sorted(fits.items(), key=lambda k: (-k[0][0], k[0][1])):
        mc = [x for x in lst if "post_med" in x]
        if not mc:
            continue
        t = np.array(meta[n]["truth"])
        c68 = np.mean([np.mean((np.array(x["post_q16"][:16]) <= t) & (t <= np.array(x["post_q84"][:16]))) for x in mc])
        c90 = np.mean([np.mean((np.array(x["post_q05"][:16]) <= t) & (t <= np.array(x["post_q95"][:16]))) for x in mc])
        print(f"  {n:5d} decays {s:7s}: 68% interval covers truth {c68:.0%}, 90% interval {c90:.0%}  ({len(mc)} reps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
