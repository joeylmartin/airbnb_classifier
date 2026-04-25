import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from globals import Col, ColType
from ingest import df, _S_ROOM, _S_LIST, _S_AVAIL, _S_OCC


# ── KDE helpers ───────────────────────────────────────────────────────────────

def kde2d(x, y, bandwidth, n_grid=300):
    """
    Evaluate a 2D Gaussian KDE over a regular grid.

    Parameters
    ----------
    x, y      : 1-D array-like of paired observations
    bandwidth : float passed to scipy gaussian_kde as bw_method.
                Scales the covariance matrix (smaller → tighter / less smooth).
                Try 0.1–0.5 for tight clusters, 'scott' or 'silverman' for
                automatic selection.
    n_grid    : resolution of the evaluation grid (n_grid × n_grid)

    Returns
    -------
    xi, yi    : 2-D grid arrays
    zi        : density values on the grid
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    kde = gaussian_kde(np.vstack([x, y]), bw_method=bandwidth)

    xi = np.linspace(x.min(), x.max(), n_grid)
    yi = np.linspace(y.min(), y.max(), n_grid)
    Xi, Yi = np.meshgrid(xi, yi)
    zi = kde(np.vstack([Xi.ravel(), Yi.ravel()])).reshape(Xi.shape)
    return Xi, Yi, zi


# ── Correlation helpers ───────────────────────────────────────────────────────

def get_corr_cols():
    """Lazily compute CORR_COLS to avoid module-level df access in workers."""
    return [
        c for c in Col.of_type(ColType.NUMERIC, ColType.DERIVED, ColType.BOOLEAN)
        if c.key in df.columns
    ]


def build_corr_df(cols=None):
    """Return a numeric DataFrame ready for correlation, using get_corr_cols() by default."""
    cols = cols or get_corr_cols()
    return df[[c.key for c in cols]].apply(pd.to_numeric, errors="coerce")


# ── Weight optimiser ──────────────────────────────────────────────────────────

_OPT_ROOM = _OPT_LIST = _OPT_AVAIL = _OPT_OCC = None


def _init_worker(room, list_, avail, occ):
    """Initialise per-worker globals so _gmm_objective has its data."""
    global _OPT_ROOM, _OPT_LIST, _OPT_AVAIL, _OPT_OCC
    _OPT_ROOM  = room
    _OPT_LIST  = list_
    _OPT_AVAIL = avail
    _OPT_OCC   = occ


def _gmm_objective(w):
    """Module-level objective so multiprocessing can pickle it."""
    from sklearn.mixture import GaussianMixture

    scores = (
        _OPT_ROOM * w[0] + _OPT_LIST * w[1]
        + _OPT_AVAIL * w[2] + _OPT_OCC * w[3]
    ).reshape(-1, 1)

    try:
        gm = GaussianMixture(n_components=2, max_iter=100, random_state=0)
        gm.fit(scores)
    except Exception:
        return 0.0

    means  = gm.means_.flatten()
    stds   = np.sqrt(gm.covariances_.flatten())
    pooled = np.sqrt(0.5 * (stds[0] ** 2 + stds[1] ** 2))

    if pooled < 1e-9:
        return 0.0

    return -(abs(means[0] - means[1]) / pooled)


def optimise_weights(bounds=None, seed=41, popsize=30, maxiter=500, tol=1e-5,
                     sample_n=96000, workers=1, n_restarts=1):
    """
    Search for the weight combination that maximises bimodal separation.

    Fits a 2-component GMM and maximises Cohen's d = |μ1−μ2| / pooled_std.

    Parameters
    ----------
    bounds     : [(min,max) x4] for [room, listings, avail, occ]
    seed       : base random seed (each restart uses seed+i)
    popsize    : DE population multiplier per dimension (scipy default 15)
    maxiter    : max DE generations per restart
    tol        : convergence tolerance
    sample_n   : rows to subsample; None uses the full dataset
    workers    : parallel processes (>=1)
    n_restarts : independent DE runs; returns the best result

    Returns
    -------
    dict with keys: w_room, w_listings, w_avail, w_occ, cohens_d
    """
    from scipy.optimize import differential_evolution
    from multiprocessing import Pool
    global _OPT_ROOM, _OPT_LIST, _OPT_AVAIL, _OPT_OCC

    if bounds is None:
        bounds = [(0.001, 1), (0.001, 1), (0.001, 1), (0.001, 1)]

    n        = len(_S_ROOM)
    sample_n = min(sample_n, n)
    rng_base = np.random.default_rng(seed)

    # Sample once and reuse across restarts so each restart sees the same data.
    idx = rng_base.choice(n, size=sample_n, replace=False)
    _OPT_ROOM  = _S_ROOM[idx]
    _OPT_LIST  = _S_LIST[idx]
    _OPT_AVAIL = _S_AVAIL[idx]
    _OPT_OCC   = _S_OCC[idx]

    print(f"Running weight optimisation on {sample_n:,} rows, "
          f"{n_restarts} restart(s), {workers} worker(s)…")

    best_result = None
    with Pool(processes=workers,
              initializer=_init_worker,
              initargs=(_OPT_ROOM, _OPT_LIST, _OPT_AVAIL, _OPT_OCC)) as pool:
        for i in range(n_restarts):
            result = differential_evolution(
                _gmm_objective, bounds,
                seed=seed + i, popsize=popsize, maxiter=maxiter, tol=tol,
                workers=pool.map, updating="deferred", polish=True,
            )
            if best_result is None or result.fun < best_result.fun:
                best_result = result
            if n_restarts > 1:
                w_i = result.x / np.linalg.norm(result.x)
                print(f"  restart {i+1}/{n_restarts} (seed={seed+i}): Cohen's d = {-result.fun:.4f}  "
                      f"[{w_i[0]:.4f}, {w_i[1]:.4f}, {w_i[2]:.4f}, {w_i[3]:.4f}]")

    w_opt    = best_result.x / np.linalg.norm(best_result.x)
    cohens_d = -best_result.fun

    out = dict(w_room=w_opt[0], w_listings=w_opt[1],
               w_avail=w_opt[2], w_occ=w_opt[3], cohens_d=cohens_d)

    print(f"\nOptimal weights (unit-normalised):")
    print(f"  W_ROOM_TYPE     = {w_opt[0]:.4f}")
    print(f"  W_HOST_LISTINGS = {w_opt[1]:.4f}")
    print(f"  W_AVAILABILITY  = {w_opt[2]:.4f}")
    print(f"  W_OCCUPANCY     = {w_opt[3]:.4f}")
    print(f"  Cohen's d       = {cohens_d:.4f}")
    return out
