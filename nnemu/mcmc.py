"""Affine-invariant ensemble sampler (Goodman & Weare 2010 stretch move), the
algorithm of emcee, in a few lines so no extra dependency is needed."""
import numpy as np


def ensemble_sampler(log_prob, x0, n_walkers=None, n_steps=2000, a=2.0, init_scale=1e-2, rng=None):
    """Returns the chain, shape (n_steps, n_walkers, ndim). Walkers start in a
    small ball around x0 (the ML point)."""
    rng = rng or np.random.default_rng()
    x0 = np.asarray(x0, float)
    ndim = len(x0)
    n_walkers = n_walkers or 4 * ndim
    n_walkers += n_walkers % 2
    X = x0 + init_scale * rng.standard_normal((n_walkers, ndim))
    lp = np.array([log_prob(x) for x in X])
    chain = np.empty((n_steps, n_walkers, ndim))
    half = n_walkers // 2
    for s in range(n_steps):
        for k in (0, 1):
            act = np.arange(k * half, (k + 1) * half)
            oth = np.arange((1 - k) * half, (2 - k) * half)
            z = ((a - 1) * rng.random(half) + 1) ** 2 / a
            Y = X[oth[rng.integers(0, half, half)]]
            prop = Y + z[:, None] * (X[act] - Y)
            lpp = np.array([log_prob(x) for x in prop])
            acc = np.log(rng.random(half)) < (ndim - 1) * np.log(z) + lpp - lp[act]
            X[act[acc]], lp[act[acc]] = prop[acc], lpp[acc]
        chain[s] = X
    return chain
