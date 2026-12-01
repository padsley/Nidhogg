#!/usr/bin/env python3
"""Real-data benchmark: S1805 39K(p,g)40Ca, Er = 606 keV, recoil-gated BGO data.

  python3 scripts/s1805_benchmark.py OUT.json MODEL.pt [...] [--kappa data/kappa_v3.json]
        [--err-scales data/closure_err_scales.json] [--res-scales 0.8 1.0 1.2 1.4]

Data: per-event raw ADC ecal[30] (DRAGON_BGO_Calibration/ccomp_e0dumps/r606.root),
recoil gate = DSSSD (in the dump) + separator TOF 2140-2260, calibrated with the
per-run per-crystal in-situ 40K/208Tl calibration (insitu_all_cal.pkl). Crystal
i (0-29, DAQ order; ODB map = identity) is taken as Ancalagon crystal i+1 --
this mapping is what the hit-pattern head tests. Crystals 6 and 22 (DAQ 5, 21)
have pedestals at 0.6-0.7 MeV after calibration, so their per-crystal spectra
are excluded and their pedestal is subtracted before choosing the E_gamma1
crystal.
Heads used (threshold-insensitive): E_gamma1 >= 1.4 MeV, hit pattern of the
E_gamma1 crystal (data: events with E_gamma1 >= 0.3 MeV, above pedestal noise;
model: every event with a hit), per-crystal >= 1.0 MeV.
Model: 16 primaries (DRAGON's template set: g.s., 0+_2 as its 5.58 MeV primary
only, 3737 ... 7532) with ENSDF secondaries from the level_scan .reaction
files; free primary branchings, N, vertex shift dz; vertex shape, beta, p0
and recoil window from the 606-keV 4-Torr validation run; resolution scale
profiled over --res-scales.
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np
import torch
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from eval_val import load_model  # noqa: E402
from nnemu.fitter import CC, EC, Fitter, Scheme, Templates  # noqa: E402
from nnemu.recoil import ACCEPTANCE_PARAMS  # noqa: E402
from nnemu.response import Response  # noqa: E402
from nnemu.trainset import C_EDGES, E_EDGES, N_CRYSTALS  # noqa: E402

CALDIR = "/home/padsley/data/DRAGON_BGO_Calibration"
LS = f"{CALDIR}/calibration_scripts/level_scan"
E_ENTRY = 8.93481        # 40Ca excitation of the 606-keV resonance (MeV)
E_02 = 3.3526            # 0+_2: pair decay, not simulated (as in the DRAGON analysis)
BAD_PC = [5, 21]         # DAQ indices with mis-calibrated pedestals
SETS = {"E1": ["e_max"], "E1+hitpat": ["e_max", "crystal_max"],
        "E1+hitpat+percrystal": ["e_max", "crystal_max", "per_crystal"]}


def parse(f):
    lv, br = {0: 0.0}, []
    for line in open(f):
        t = line.split()
        if not t or t[0] == "COMM":
            continue
        if t[0] == "LEVL":
            lv[int(t[1])] = float(t[2])
        elif t[0] == "BRAT":
            br.append((int(t[1]), float(t[2]), int(t[3])))
    return lv, br


def build_scheme():
    """Merge DRAGON's single-primary template schemes by level energy."""
    energies, sec = {0.0}, {}
    prim = [0.0, E_02]
    for f in sorted(glob.glob(f"{LS}/k39pg_40ca_606_P*.reaction")):
        lv, br = parse(f)
        for fr, w, to in br:
            if fr == -1:
                prim.append(round(lv[to], 5))
            else:
                key = round(lv[fr], 5)
                entry = sorted((round(lv[to], 5), w) for _fr, w, to in br if _fr == fr)
                if key in sec and sec[key] != entry:
                    raise ValueError(f"inconsistent secondaries for {key}")
                sec[key] = entry
            energies |= {round(lv[fr], 5) if fr != -1 else 0.0, round(lv[to], 5)}
    energies.add(E_02)
    ids = {e: i for i, e in enumerate(sorted(energies))}          # ground state -> 0
    levels = {ids[e]: e for e in energies}
    branches = [(-1, 1.0, ids[e]) for e in sorted(set(prim))]
    for e, lst in sec.items():
        branches += [(ids[e], w, ids[to]) for to, w in lst]
    return Scheme(levels, branches, E_ENTRY, free=[-1]), [round(e, 3) for e in sorted(set(prim))]


def data_heads():
    cal = pickle.load(open(f"{LS}/insitu_all_cal.pkl", "rb"))["606"]
    a = uproot.open(f"{CALDIR}/ccomp_e0dumps/r606.root")["e"].arrays(library="np")
    sel = (a["xtofh"] > 2140) & (a["xtofh"] < 2260) & (a["run"] >= 9070) & (a["run"] <= 9079)
    ec, rr = a["ecal"][sel], a["run"][sel]
    G = np.array([cal[r][0] for r in rr])
    O = np.array([cal[r][1] for r in rr])
    E = np.where(ec > 0, (G * ec + O) / 1000.0, 0.0)
    for i in BAD_PC:                                             # pedestal subtraction for the two bad crystals
        E[:, i] = np.where(ec[:, i] > 0, E[:, i] - np.median(E[:, i][ec[:, i] > 0]), 0.0)
    e0 = E.max(1)
    cmax = E.argmax(1)
    keep = e0 >= 0.3          # hit pattern: all events above the pedestal noise (model counts every hit event)
    d = dict(e_max=np.histogram(e0, E_EDGES)[0].astype(float),
             crystal_max=np.bincount(cmax[keep], minlength=N_CRYSTALS).astype(float))
    pc = np.zeros((N_CRYSTALS, len(C_EDGES) - 1))
    for i in range(N_CRYSTALS):
        v = E[:, i]
        pc[i] = np.histogram(v[v > 0], C_EDGES)[0]
    d["per_crystal"] = pc
    return d, int(sel.sum()), int(keep.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--kappa", default=None)
    ap.add_argument("--err-scales", default=None)
    ap.add_argument("--res-scales", type=float, nargs="+", default=[0.8, 1.0, 1.2, 1.4])
    ap.add_argument("--ref-run", default="k39pg_scheme_P4_z+2.5")
    a = ap.parse_args()
    torch.set_num_threads(16)
    sc, prim = build_scheme()
    print(f"scheme: {len(prim)} primaries {prim}; {len(sc.paths)} paths", flush=True)
    data, n_gated, n_e14 = data_heads()
    print(f"data: {n_gated} gated events, {n_e14} with E_gamma1 >= 0.3 MeV", flush=True)
    vh = np.load(f"data/valhist_v2/{a.ref_run}.npz")
    parts = a.ref_run.split("_")
    pm = json.load(open(f"data/pmaps_v2/{parts[0]}_{parts[2]}_{parts[3]}.json"))
    acc = np.array([pm["params"][k] for k in ACCEPTANCE_PARAMS])
    zc = 0.5 * (vh["z_edges"][1:] + vh["z_edges"][:-1])
    models = [load_model(m)[0] for m in a.models]
    kappa = json.load(open(a.kappa))["kappa"] if a.kappa else None
    scales = json.load(open(a.err_scales)) if a.err_scales else {}
    pcmask = np.broadcast_to(CC >= 1.0, (N_CRYSTALS, len(CC))).copy()
    pcmask[BAD_PC] = False
    masks = dict(e_max=torch.tensor(EC >= 1.4), crystal_max=None, per_crystal=torch.tensor(pcmask))
    resp = Response.load(os.path.join(HERE, "..", "responses", "s1805.yaml"))
    out = dict(primaries=prim, n_gated=n_gated, results=[])
    for rs in a.res_scales:
        tp = Templates(models, sc, zc, float(vh["beta"]), float(vh["p0"]), acc, resp, res_scale=rs)
        for name, heads in SETS.items():
            f = Fitter(sc, tp, vh["z_hist"], heads, masks=masks, kappa=kappa, shape_only=["crystal_max"],
                       err_scale=scales.get({"E1": "E1", "E1+hitpat": "+hitpat"}.get(name, "+percrystal"), 1.0))
            best = None
            for dz0 in (-3.0, -1.0, 1.0):
                x0 = np.r_[np.zeros(sc.n_params()), np.log(n_gated / 0.75), dz0]
                r = f.fit(data, x0=x0)
                if best is None or r["nll"] < best["nll"]:
                    best = r
            val, err = f.derived(best)
            mu = f.mu(torch.tensor(best["x"]))
            gof = {}
            for h in heads:
                n, m = data[h], mu[h].detach().numpy().clip(1e-12)
                t = 2 * (m - n + np.where(n > 0, n * np.log(np.maximum(n, 1e-12) / m), 0.0))
                msk = f.masks.get(h)
                t = t[np.asarray(msk)] if msk is not None else t
                gof[h] = (float(t.sum()), int(np.sum(m[np.asarray(msk)] >= 1) if msk is not None else np.sum(m >= 1)))
            out["results"].append(dict(res_scale=rs, set=name, nll=best["nll"], val=val.tolist(), err=err.tolist(),
                                       at_bound=best["at_bound"], deviance=gof))
            print(f"res {rs:.1f} {name:22s} nll {best['nll']:10.2f}  N {val[-2]:7.0f}±{err[-2]:4.0f} "
                  f"dz {val[-1]:+5.2f}±{err[-1]:.2f}  dev/nbins(mu>=1) {({k: (round(v[0], 1), v[1]) for k, v in gof.items()})}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
