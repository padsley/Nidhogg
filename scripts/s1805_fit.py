#!/usr/bin/env python3
"""Emulator fits of the S1805 39K(p,g)40Ca resonances (606, 666, 337 keV).

  python3 scripts/s1805_fit.py RES OUT_PREFIX MODEL.pt [...] [--sets ...] [--pair02] [--mcmc]
        [--kappa data/kappa_v3.json] [--err-scales data/closure_err_scales.json] [--res-scale 1.2]

Data and event selection are DRAGON's own (DRAGON_BGO_Calibration/calibration_scripts/paper/
make_cut_figures.py: pid<res>.root dumps, in-situ calibration, 337 selection B with
graphical PID cuts and its shifted-polygon random background; 606/666 sepTOF window
with TOF-sideband background), with per-crystal energies kept and a pedestal-anchored
calibration: E = 1.4608 (ch - ped)/(L1 - ped) below the 40K line L1, the in-situ
two-line calibration above it (E_gamma1 >= 1.4 MeV is unchanged). Pedestals are
per run and crystal (median of the lowest 60% of readings); zero-suppressed
crystals keep the two-line calibration. Software threshold 0.2 MeV on every crystal,
emulated with threshold shift +0.1 MeV (DAQ 3, 12, 14, 24 have hardware thresholds
0.2-0.57 MeV: known small systematic for sum/multiplicity).
Heads: E_gamma1 >= 1.4 MeV, sum >= 1.4 MeV, multiplicity 1-8 (shape only: the BGO
trigger efficiency for low-energy events is unknown), hit pattern (shape only),
per-crystal >= 1.0 MeV. Background is added as a fixed template per head.
Model: DRAGON's single-primary template set for the resonance (level_scan/
k39pg_40ca_<res>_P*.reaction) + g.s. + 0+_2 (3.353), free primaries, fixed ENSDF
secondaries, free N and vertex shift dz. 0+_2: silent (as in DRAGON's analysis), or
with --pair02 a 0.511+0.511 MeV pair-annihilation approximation (isotropic,
uncorrelated photons from the vertex: back-to-back correlation and positron range
ignored). Kinematics: beta and p0 from the beam energy at the resonance; vertex shape
and recoil window from the 606-keV 4-Torr validation run (dz free).
--mcmc: affine-invariant ensemble sampler, flat Dirichlet prior on the primaries,
likelihood tempered by 1/err_scale^2 (closure-calibrated over-confidence).
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from eval_val import load_model  # noqa: E402
from nnemu.fitter import CC, EC, Fitter, Scheme, Templates  # noqa: E402
from nnemu.mcmc import ensemble_sampler  # noqa: E402
from nnemu.recoil import ACCEPTANCE_PARAMS  # noqa: E402
from nnemu.response import Response  # noqa: E402
from nnemu.trainset import C_EDGES, E_EDGES, N_CRYSTALS, N_MULT  # noqa: E402

CALDIR = "/home/padsley/data/DRAGON_BGO_Calibration"
LS = f"{CALDIR}/calibration_scripts/level_scan"
PAPER = f"{CALDIR}/calibration_scripts/paper"
SP_40CA = 8.32885                         # proton separation energy of 40Ca (MeV)
E_02 = 3.3526
E_LAB = {"606": 23.884, "666": 26.371, "337": 13.457}   # beam energy at the resonance (tab_resonance_energy)
M_K39 = 39 * 931.49410 - 33.8072
M_P = 938.27209
THR = 0.2
SETS = {"E1": ["e_max"], "E1+hitpat": ["e_max", "crystal_max"],
        "robust": ["e_max", "e_sum", "crystal_max"],
        "all": ["e_max", "e_sum", "mult", "crystal_max", "per_crystal"]}
ERR_KEY = {"E1": "E1", "E1+hitpat": "+hitpat", "robust": "+hitpat", "all": "+percrystal"}


# ------------------------------------------------------------------ scheme
def parse(f):
    lv, br, eres = {0: 0.0}, [], None
    for line in open(f):
        t = line.split()
        if not t or t[0] == "COMM":
            continue
        if t[0] == "LEVL":
            lv[int(t[1])] = float(t[2])
        elif t[0] == "BRAT":
            br.append((int(t[1]), float(t[2]), int(t[3])))
        elif t[0] == "ERES":
            eres = float(t[1])
    return lv, br, eres


def build_scheme(res, pair02=False):
    energies, sec, prim, eres = {0.0, E_02}, {}, [0.0, E_02], None
    for f in sorted(glob.glob(f"{LS}/k39pg_40ca_{res}_P*.reaction")):
        if "P0p2" in f:
            continue
        lv, br, eres = parse(f)
        for fr, w, to in br:
            energies.add(round(lv[to], 5))
            if fr == -1:
                prim.append(round(lv[to], 5))
                continue
            key = round(lv[fr], 5)
            energies.add(key)
            entry = sorted((round(lv[t2], 5), w2) for f2, w2, t2 in br if f2 == fr)
            if key in sec and sec[key] != entry:
                raise ValueError(f"inconsistent secondaries for {key}")
            sec[key] = entry
    levels_e = sorted(energies)
    ids = {e: i for i, e in enumerate(levels_e)}
    branches = [(-1, 1.0, ids[e]) for e in sorted(set(prim))]
    for e, lst in sec.items():
        branches += [(ids[e], w, ids[to]) for to, w in lst]
    levels = {ids[e]: e for e in levels_e}
    extra = {ids[E_02]: [0.51099895, 0.51099895]} if pair02 else None
    sc = Scheme(levels, branches, SP_40CA + eres, free=[-1], extra_gammas=extra)
    return sc, sorted(set(round(p, 3) for p in prim)), eres


# ------------------------------------------------------------------ data
EVENTS_DIR = os.environ.get("S1805_EVENTS_DIR")      # compact exports (scripts/export_s1805_events.py)


def load_events(res):
    """DRAGON's selection (signal) and background masks, with per-crystal energies."""
    if EVENTS_DIR:
        z = np.load(f"{EVENTS_DIR}/events_{res}.npz")
        return z["E"].astype(float), z["sig"], list(z["bkg"]), float(z["bkg_w"])
    import pickle  # noqa: F401
    src = open(f"{PAPER}/make_cut_figures.py").read().split("summary = {}")[0]
    g = {"__file__": f"{PAPER}/make_cut_figures.py", "__name__": "s1805cuts"}
    exec(src, g)
    import uproot
    parts = [f"pid{res}"] + (["pid337b"] if res == "337" else [])
    ts = [uproot.open(f"{CALDIR}/ccomp_e0dumps/{p}.root")["e"].arrays(library="np") for p in parts]
    t = {k: np.concatenate([x[k] for x in ts]) for k in ts[0]}
    d = g["load"](res)                                     # their dict (same event order)
    assert len(d["run"]) == len(t["run"]) and np.all(d["run"] == t["run"])
    cal = g["CAL"][res]
    G = np.array([cal.get(r, cal[min(cal, key=lambda k: abs(k - r))])[0] for r in t["run"]])
    O = np.array([cal.get(r, cal[min(cal, key=lambda k: abs(k - r))])[1] for r in t["run"]])
    ec = t["ecal"].astype(float)
    E2 = np.where(ec > 0, (G * ec + O) / 1000.0, 0.0)
    L1 = (1460.8 - O) / G
    E = E2.copy()
    for i in range(N_CRYSTALS):
        if np.mean(ec[:, i] > 0) < 0.5:                    # zero-suppressed: two-line calibration
            continue
        for r in np.unique(t["run"]):
            m = (t["run"] == r) & (ec[:, i] > 0)
            v = ec[m, i]
            if len(v) < 20:                                  # too few readings this run: keep two-line calibration
                continue
            ped = np.median(v[v <= np.percentile(v, 60)])
            lo = m & (ec[:, i] < L1[:, i])
            E[lo, i] = 1.4608 * (ec[lo, i] - ped) / (L1[lo, i] - ped)
    E = np.where(E > THR, E, 0.0)
    steps, B = g["selections"](res, d)
    if res == "337":
        sig = B
        bk = []
        for shift in list(np.arange(-1850, -350, 150)) + list(np.arange(450, 1750, 150)):
            sep_s = d["sep"] - shift
            bk.append(steps[2][1] & g["inside"](g["P_MCPRF_SEP"], d["mrf"], sep_s)
                      & g["inside"](g["P_EF_MCPD"], d["ef"], d["mds"]) & g["inside"](g["P_SEP_MCPD"], sep_s, d["mds"]))
        bkg_masks, bkg_w = bk, 1.0 / len(bk)
    else:
        sig = steps[-1][1] & g["in_sig"](res, d)
        bkg_masks, bkg_w = [steps[-1][1] & g["in_sb"](d, res)], g["sb_scale"](res)
    return E, sig, bkg_masks, bkg_w


def heads_of(E):
    hit = E.max(1) > 0
    e0, es = E.max(1), E.sum(1)
    nh = (E > 0).sum(1)
    pc = np.zeros((N_CRYSTALS, len(C_EDGES) - 1))
    for i in range(N_CRYSTALS):
        v = E[:, i]
        pc[i] = np.histogram(v[v > 0], C_EDGES)[0]
    return dict(e_max=np.histogram(e0[hit], E_EDGES)[0].astype(float),
                e_sum=np.histogram(es[hit], E_EDGES)[0].astype(float),
                mult=np.bincount(np.minimum(nh, N_MULT - 1), minlength=N_MULT).astype(float),
                crystal_max=np.bincount(E.argmax(1)[hit], minlength=N_CRYSTALS).astype(float),
                per_crystal=pc)


# ------------------------------------------------------------------ kinematics, templates
def kinematics(res):
    T = E_LAB[res]
    p = np.sqrt(T * T + 2 * M_K39 * T)
    return p / (T + M_K39 + M_P), p


def get_templates(models, model_paths, sc, res, res_scale, pair02, ref):
    beta, p0 = kinematics(res)
    key = hashlib.sha1(json.dumps([model_paths, res, res_scale, pair02, ref, THR,
                                   [list(map(float, g)) for g, _ in sc.paths]]).encode()).hexdigest()[:12]
    path = f"data/templates/{res}_{key}.pt"
    vh = np.load(f"data/valhist_v2/{ref}.npz")
    zc = 0.5 * (vh["z_edges"][1:] + vh["z_edges"][:-1])
    if os.path.exists(path):
        tp = Templates.__new__(Templates)
        z, T, Tm = torch.load(path)
        tp.z = z.numpy()
        tp.T = {h: v.double() for h, v in T.items()}
        tp.Tm = {h: v.double() for h, v in Tm.items()}
        return tp, vh
    parts = ref.split("_")
    pm = json.load(open(f"data/pmaps_v2/{parts[0]}_{parts[2]}_{parts[3]}.json"))
    acc = np.array([pm["params"][k] for k in ACCEPTANCE_PARAMS])
    tp = Templates(models, sc, zc, beta, p0, acc, Response.load(os.path.join(HERE, "..", "responses", "s1805.yaml")),
                   res_scale=res_scale, thr_shift=THR - 0.1)
    os.makedirs("data/templates", exist_ok=True)
    torch.save((torch.as_tensor(tp.z), {h: v.float() for h, v in tp.T.items()},
                {h: v.float() for h, v in tp.Tm.items()}), path)     # float32 on disk (cache size)
    return tp, vh


def gof(f, x, data, nboot=400):
    """Per head: deviance of data vs. Poisson replicas of the fitted model (shape-only
    heads normalised to the data) -> p-value."""
    mu = {h: v.detach().numpy() for h, v in f.mu(torch.tensor(x)).items()}
    rng, out = np.random.default_rng(3), {}
    for h in f.heads:
        m = mu[h] + (f.bkg[h].numpy() if h in f.bkg else 0)
        msk = np.asarray(f.masks[h]) if f.masks.get(h) is not None else np.ones(m.shape, bool)
        m, n = m[msk].clip(1e-12), np.asarray(data[h])[msk]
        if h in f.shape_only:
            m = m * n.sum() / m.sum()
        dev = lambda k: 2 * np.sum(m - k + np.where(k > 0, k * np.log(np.maximum(k, 1e-12) / m), 0.0))  # noqa: E731
        d0 = dev(n)
        boot = np.array([dev(rng.poisson(m)) for _ in range(nboot)])
        out[h] = dict(deviance=float(d0), boot_mean=float(boot.mean()), p=float(np.mean(boot >= d0)))
    return out


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("res", choices=["606", "666", "337"])
    ap.add_argument("out")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--sets", nargs="+", default=["E1", "E1+hitpat", "all"])
    ap.add_argument("--pair02", action="store_true")
    ap.add_argument("--mcmc", action="store_true")
    ap.add_argument("--mcmc-steps", type=int, default=3000)
    ap.add_argument("--kappa", default="data/kappa_v3.json")
    ap.add_argument("--err-scales", default="data/closure_err_scales.json")
    ap.add_argument("--res-scale", type=float, default=1.2)
    ap.add_argument("--ref-run", default="k39pg_scheme_P4_z+2.5")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    sc, prim, eres = build_scheme(a.res, a.pair02)
    E, sig, bmasks, bw = load_events(a.res)
    data = heads_of(E[sig])
    bkg = {h: bw * sum(heads_of(E[m])[h] for m in bmasks) for h in data}
    nsig = int(sig.sum())
    print(f"{a.res} keV: {len(prim)} primaries, {len(sc.paths)} paths; {nsig} selected events, background "
          f"{bkg['crystal_max'].sum():.2f}; beta {kinematics(a.res)[0]:.4f} p0 {kinematics(a.res)[1]:.0f}", flush=True)
    models = [load_model(m)[0] for m in a.models]
    tp, vh = get_templates(models, a.models, sc, a.res, a.res_scale, a.pair02, a.ref_run)
    print(f"templates ready ({time.time() - t0:.0f}s)", flush=True)
    kappa = json.load(open(a.kappa))["kappa"] if a.kappa else None
    scales = json.load(open(a.err_scales)) if a.err_scales else {}
    pcm = np.broadcast_to(CC >= 1.0, (N_CRYSTALS, len(CC))).copy()
    mm = np.zeros(N_MULT, bool)
    mm[1:] = True
    masks = dict(e_max=torch.tensor(EC >= 1.4), e_sum=torch.tensor(EC >= 1.4), mult=torch.tensor(mm),
                 crystal_max=None, per_crystal=torch.tensor(pcm))
    out = dict(res=a.res, primaries=prim, n_selected=nsig, pair02=a.pair02, results=[],
               n_e14=float(data["e_max"][EC >= 1.4].sum() - bkg["e_max"][EC >= 1.4].sum()))
    for name in a.sets:
        heads = SETS[name]
        es = scales.get(ERR_KEY[name], 1.0)
        f = Fitter(sc, tp, vh["z_hist"], heads, masks=masks, kappa=kappa, err_scale=es,
                   shape_only=["mult", "crystal_max"], background={h: bkg[h] for h in heads})
        best = None
        for dz0 in (-3.0, -1.0, 1.0):
            x0 = np.r_[np.zeros(sc.n_params()), np.log(max(nsig, 10) / 0.75), dz0]
            r = f.fit(data, x0=x0)
            best = r if best is None or r["nll"] < best["nll"] else best
        val, err = f.derived(best)
        res = dict(set=name, err_scale=es, nll=best["nll"], ml_val=val.tolist(), ml_err=err.tolist(),
                   ml_at_bound=best["at_bound"], gof=gof(f, best["x"], data))
        print(f"[{name}] ML: N {val[-2]:.0f}±{err[-2]:.0f}  dz {val[-1]:+.2f}±{err[-1]:.2f}  "
              f"g.s. {val[0]:.3f}  GOF p: {({h: round(v['p'], 3) for h, v in res['gof'].items()})}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if a.mcmc:
            lp = f.log_posterior_fn(data, temper=1.0 / es**2)
            chain = ensemble_sampler(lp, best["x"], n_walkers=3 * len(best["x"]), n_steps=a.mcmc_steps,
                                     rng=np.random.default_rng(1))
            flat = chain[chain.shape[0] // 3:].reshape(-1, chain.shape[-1])
            sub = flat[np.random.default_rng(2).choice(len(flat), min(4000, len(flat)), replace=False)]
            der = np.array([f.derived_values(x) for x in sub])
            q = np.percentile(der, [16, 50, 84], axis=0)
            res.update(post_q16=q[0].tolist(), post_med=q[1].tolist(), post_q84=q[2].tolist(),
                       post_mean=der.mean(0).tolist(), mcmc_shape=list(chain.shape))
            print(f"[{name}] MCMC done ({time.time() - t0:.0f}s): g.s. {q[1][0]:.3f} [{q[0][0]:.3f},{q[2][0]:.3f}]",
                  flush=True)
        out["results"].append(res)
        json.dump(out, open(a.out + ".json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
