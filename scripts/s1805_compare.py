#!/usr/bin/env python3
"""Compare emulator MCMC posteriors (s1805_fit.py --mcmc) with DRAGON's published
template fits (paper_figures/fit606_666_results.json, fit337_results.json alpha=1).

  python3 scripts/s1805_compare.py [data/fit606_mcmc.json data/fit666_mcmc.json data/fit337_mcmc.json]
"""
import json
import sys

PF = "/home/padsley/data/DRAGON_BGO_Calibration/paper_figures"


def dragon(res):
    if res == "337":
        s = json.load(open(f"{PF}/fit337_results.json"))["summary"]["alpha=1.0"]
        return dict(s["branches"]), s["efficiency_E0_gt_1p4"]
    s = json.load(open(f"{PF}/fit606_666_results.json"))[res]
    return s["branches"], s.get("efficiency_E0_gt_1p4")


def key(p):
    return "g.s." if p == 0 else f"→{p:.3f}"


def main() -> int:
    files = sys.argv[1:] or [f"data/fit{r}_mcmc.json" for r in ("606", "666", "337")]
    for fn in files:
        r = json.load(open(fn))
        D, deff = dragon(r["res"])
        sets = [x for x in r["results"] if "post_med" in x]
        print(f"\n=== {r['res']} keV: {r['n_selected']} events (0+_2 pair model: {r['pair02']}) ===")
        print(f"{'branch':9s}" + "".join(f"{x['set']:>22s}" for x in sets) + f"{'DRAGON (paper)':>22s}")
        for i, p in enumerate(r["primaries"]):
            k = key(p)
            row = "".join(f"{x['post_med'][i]:8.3f} [{x['post_q16'][i]:.3f},{x['post_q84'][i]:.3f}]" for x in sets)
            d = D.get(k)
            ds = f"{d[1]:8.3f} [{d[0]:.3f},{d[2]:.3f}]" if d else f"{'-':>22s}"
            print(f"{k:9s}{row}{ds}")
        n14 = None
        for x in sets:
            # efficiency for E_gamma1 >= 1.4 MeV = selected events with E0 >= 1.4 (minus bkg) / N decays
            n14 = r.get("n_e14")
        print("N decays (median [16,84]): " + "  ".join(
            f"{x['set']}: {x['post_med'][-2]:.0f} [{x['post_q16'][-2]:.0f},{x['post_q84'][-2]:.0f}]" for x in sets)
              + (f"   DRAGON eff(E0>1.4) {deff[1]:.3f} [{deff[0]:.3f},{deff[2]:.3f}]" if deff else ""))
        if "n_e14" in r:
            print("eff(E0>=1.4) = n_e14/N: " + "  ".join(
                f"{x['set']}: {r['n_e14'] / x['post_med'][-2]:.3f} [{r['n_e14'] / x['post_q84'][-2]:.3f},"
                f"{r['n_e14'] / x['post_q16'][-2]:.3f}]" for x in sets))
        print("dz (cm): " + "  ".join(f"{x['set']}: {x['post_med'][-1]:+.2f} [{x['post_q16'][-1]:+.2f},"
                                      f"{x['post_q84'][-1]:+.2f}]" for x in sets))
    return 0


if __name__ == "__main__":
    sys.exit(main())
