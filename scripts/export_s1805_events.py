#!/usr/bin/env python3
"""Export compact event files so the S1805 fits and template closure can run on the
cluster without DRAGON's analysis scripts (matplotlib polygon cuts) or the raw dumps.

  python3 scripts/export_s1805_events.py OUT_DIR

Writes OUT_DIR/events_<res>.npz (res = 606, 666, 337): calibrated per-crystal energies
(pedestal-anchored, 0.2 MeV software threshold; s1805_fit.load_events) for every event
in the signal or any background selection, sig (bool), bkg (n_bkg_sets, n_events) bool,
bkg_w; and OUT_DIR/sims606_<primary>.npz with DRAGON's per-primary simulations
(per-event deposits of BGO-hit events, DSSSD gate, number simulated).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/padsley/data/DRAGON_BGO_Calibration/calibration_scripts/level_scan")
import s1805_fit as S  # noqa: E402
import template_closure as T  # noqa: E402


def main() -> int:
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for res in ("606", "666", "337"):
        E, sig, bm, bw = S.load_events(res)
        keep = sig | np.any(bm, axis=0)
        np.savez_compressed(f"{out}/events_{res}.npz", E=E[keep].astype(np.float32), sig=sig[keep],
                            bkg=np.array(bm)[:, keep], bkg_w=bw)
        print(res, int(keep.sum()), "events,", int(sig.sum()), "signal")
    sc, prim, _ = S.build_scheme("606")
    for p in prim:
        dep, gate, n = T.load_sim(T.run_dirs(p))
        np.savez_compressed(f"{out}/sims606_{p:.3f}.npz", dep=dep.astype(np.float32), gate=gate, n_sim=n)
        print(f"sim {p:.3f}: {len(dep)} BGO-hit events of {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
