#!/usr/bin/env python3
"""Closure test in the real-data regime: pseudo-experiments mixed from DRAGON's own
per-primary Ancalagon simulations of the 606-keV resonance (level_scan/run_606_P*,
run_gs_606_big, 0+_2 runs; older Ancalagon, per-step output, no truth), fitted with
the full 16-primary emulator model exactly as the real data are (s1805_fit.py).

  python3 scripts/template_closure.py OUT.json MODEL.pt [...] --n-decays 1550 --reps 0 40
        [--mcmc-reps 8] [--sets E1 robust] [--truth dragon|nd] [--threads 1]

Truth branchings: DRAGON's published 606-keV medians (all 16 primaries non-zero,
renormalised) or Notre Dame's. Per replica: multinomial decays per primary, events
drawn without replacement from each primary's simulation (replicas may share events
when a simulation is small), S1805 response (resolution x1.0, threshold 0.2 MeV),
recoil gate = DSSSD hit, BGO-hit events only (as the data). Fit: free primaries,
N decays, dz; vertex shape from the 4-Torr validation run (these simulations used
the old fixed 5 Torr and their own beam settings, so dz must absorb the offset).
Records ML values/errors and (first --mcmc-reps replicas) posterior quantiles.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
LS = "/home/padsley/data/DRAGON_BGO_Calibration/calibration_scripts/level_scan"
sys.path.insert(0, LS)
import s1805_fit as S  # noqa: E402
from nnemu.fitter import EC, CC, Fitter  # noqa: E402
from nnemu.mcmc import ensemble_sampler  # noqa: E402
from nnemu.response import Response  # noqa: E402
from nnemu.trainset import N_CRYSTALS, N_MULT  # noqa: E402
try:
    from sim_e0 import get_n_simulated_events  # noqa: E402   (desktop only; not needed with S1805_EVENTS_DIR)
except ImportError:
    get_n_simulated_events = None

PF = "/home/padsley/data/DRAGON_BGO_Calibration/paper_figures"


def run_dirs(p):
    if p == 0.0:
        return [f"{LS}/run_gs_606_big"]
    if abs(p - S.E_02) < 1e-3:
        return [os.path.normpath(f"{LS}/../ancalagon_0p2_606")] + sorted(glob.glob(f"{LS}/run_606_0p2_s*"))
    return [f"{LS}/run_606_P{int(round(p * 1000))}"]


def load_sim(dirs, prim=None):
    """Per-event dense deposits for events with a BGO hit, their DSSSD flag, and N simulated."""
    if S.EVENTS_DIR and prim is not None:
        z = np.load(f"{S.EVENTS_DIR}/sims606_{prim:.3f}.npz")
        return z["dep"].astype(float), z["gate"], int(z["n_sim"])
    deps, gates, n_tot = [], [], 0
    for d in dirs:
        f = uproot.open(f"{d}/dragon_hits.root")
        b = f["Bgo"].arrays(["eventID", "crystalID", "edepMeV"], library="np")
        ev, cr, e = b["eventID"].astype(np.int64), b["crystalID"].astype(np.int64), b["edepMeV"]
        uev, iev = np.unique(ev, return_inverse=True)
        dep = np.zeros((len(uev), N_CRYSTALS))
        np.add.at(dep, (iev, cr - 1), e)
        ds = f["Dsssd"].arrays(["eventID", "edepMeV"], library="np")
        g = np.isin(uev, np.unique(ds["eventID"][ds["edepMeV"] > 0].astype(np.int64)))
        n = get_n_simulated_events(f"{d}/run.log")
        deps.append(dep)
        gates.append(g)
        # event ids are per directory: offset into one index space of size sum(n)
        n_tot += n
    return np.concatenate(deps), np.concatenate(gates), n_tot


def truth_fractions(prim, which):
    if which == "dragon":
        br = json.load(open(f"{PF}/fit606_666_results.json"))["606"]["branches"]
        t = np.array([br["g.s." if p == 0 else f"→{p:.3f}"][1] for p in prim])
    else:
        nd = json.load(open(f"{PF}/fit606_666_results.json"))["606"]["comparison"]["Notre Dame (thin target)"]
        t = np.array([nd.get("g.s." if p == 0 else f"→{p:.3f}", 0.0) for p in prim])
    return t / t.sum()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--n-decays", type=int, required=True)
    ap.add_argument("--reps", type=int, nargs=2, default=[0, 40])
    ap.add_argument("--mcmc-reps", type=int, default=0, help="run MCMC for replicas with index < this")
    ap.add_argument("--mcmc-steps", type=int, default=1500)
    ap.add_argument("--sets", nargs="+", default=["E1", "robust"])
    ap.add_argument("--truth", default="dragon", choices=["dragon", "nd"])
    ap.add_argument("--res-scale", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    sc, prim, _ = S.build_scheme("606")
    tf = truth_fractions(prim, a.truth)
    sims = [load_sim(run_dirs(p) if not S.EVENTS_DIR else None, p) for p in prim]
    from eval_val import load_model
    tp, vh = S.get_templates([load_model(m)[0] for m in a.models], a.models, sc, "606", a.res_scale, False,
                             "k39pg_scheme_P4_z+2.5")
    kappa = json.load(open("data/kappa_v3.json"))["kappa"]
    scales = json.load(open("data/closure_err_scales.json"))
    resp = Response.load(os.path.join(HERE, "..", "responses", "s1805.yaml"))
    pcm = np.broadcast_to(CC >= 1.0, (N_CRYSTALS, len(CC))).copy()
    mm = np.zeros(N_MULT, bool)
    mm[1:] = True
    masks = dict(e_max=torch.tensor(EC >= 1.4), e_sum=torch.tensor(EC >= 1.4), mult=torch.tensor(mm),
                 crystal_max=None, per_crystal=torch.tensor(pcm))
    print(f"loaded {len(sims)} simulations ({time.time() - t0:.0f}s); truth {np.round(tf, 3).tolist()}", flush=True)
    out = dict(primaries=prim, truth=tf.tolist(), n_decays=a.n_decays, fits=[])
    for r in range(*a.reps):
        rng = np.random.default_rng(10_000 + r + 1000 * a.n_decays)
        counts = rng.multinomial(a.n_decays, tf)
        evs = []
        for (dep, gate, ntot), k in zip(sims, counts):
            if k == 0:
                continue
            # each decay has a BGO hit with probability len(dep)/N_sim; hit events drawn without replacement
            nh = int((rng.random(k) < len(dep) / ntot).sum())
            rows = rng.choice(len(dep), nh, replace=nh > len(dep))
            m = gate[rows]
            evs.append(dep[rows][m])
        dep = np.concatenate(evs) if evs else np.zeros((0, N_CRYSTALS))
        E = resp.apply(dep, rng, resolution_scale=a.res_scale, threshold_shift=S.THR - 0.1)
        E = np.where(E > S.THR, E, 0.0)
        data = S.heads_of(E[E.max(1) > 0])
        nsel = int((E.max(1) > 0).sum())
        for name in a.sets:
            heads = S.SETS[name]
            es = scales.get(S.ERR_KEY[name], 1.0)
            f = Fitter(sc, tp, vh["z_hist"], heads, masks=masks, kappa=kappa, err_scale=es,
                       shape_only=["mult", "crystal_max"])
            best = None
            for dz0 in (-3.0, -1.0, 1.0):
                q = f.fit(data, x0=np.r_[np.zeros(sc.n_params()), np.log(max(nsel, 10) / 0.75), dz0])
                best = q if best is None or q["nll"] < best["nll"] else best
            val, err = f.derived(best)
            rec = dict(rep=r, set=name, n_sel=nsel, counts=counts.tolist(), ml_val=val.tolist(), ml_err=err.tolist(),
                       at_bound=best["at_bound"])
            if r < a.mcmc_reps:
                lp = f.log_posterior_fn(data, temper=1.0 / es**2)
                ch = ensemble_sampler(lp, best["x"], n_walkers=3 * len(best["x"]), n_steps=a.mcmc_steps,
                                      rng=np.random.default_rng(r))
                flat = ch[ch.shape[0] // 3:].reshape(-1, ch.shape[-1])
                sub = flat[np.random.default_rng(1).choice(len(flat), min(3000, len(flat)), replace=False)]
                der = np.array([f.derived_values(x) for x in sub])
                q16, q50, q84 = np.percentile(der, [16, 50, 84], axis=0)
                q05, q95 = np.percentile(der, [5, 95], axis=0)
                rec.update(post_q05=q05.tolist(), post_q16=q16.tolist(), post_med=q50.tolist(),
                           post_q84=q84.tolist(), post_q95=q95.tolist())
            out["fits"].append(rec)
        print(f"rep {r}: {nsel} events ({time.time() - t0:.0f}s)", flush=True)
        json.dump(out, open(a.out, "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
