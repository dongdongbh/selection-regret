"""H3: how much correlation evidence does an evaluator paper's ``n`` carry?

Simulation (pinned by the analysis plan).  For each ``n`` in 4..15, over 10,000
iterations:

1. subsample ``n`` policies **without replacement** from the primary+secondary
   pool, weighted by episode count;
2. take one bootstrap draw of the frozen human Bradley-Terry strengths;
3. generate synthetic evaluator scores from a bivariate-normal copula whose
   true Pearson correlation with the human strengths is ``r*``;
4. record the measured Pearson ``r``.

The 95% band of the measured ``r`` is plotted against ``n``, one band per
``r*``, annotated at ``(n=7, r=0.929)`` "SC3-Eval" and ``(n=7, r=0.989)``
"RoboWorld" -- the two published claims the figure recalibrates.

Copula construction.  The human strengths keep their empirical marginal; they
are mapped to normal scores ``z = Phi^-1(rank / (n+1))`` (van der Waerden)
**standardised to exact unit variance** (row-wise: mean 0, population sd 1),
the evaluator score is drawn as ``e = r* z + sqrt(1 - r*^2) eps`` with
``eps ~ N(0, 1)``, and the reported statistic is
``r = pearson(theta_subsample, e)`` -- the correlation an evaluator paper
would print, between the human strengths and the evaluator's scores.  The
copula-scale correlation ``pearson(z, e)`` is stored alongside as a diagnostic.

The standardisation matters at these ``n``: the raw van der Waerden scores have
variance well below 1 in small samples (~0.65 at n = 4, ~0.83 at n = 15), so
without it the mixture ``r* z + sqrt(1 - r*^2) eps`` puts too little weight on
the signal and the *realised* copula correlation is biased below ``r*`` exactly
where the figure's claim lives.  Rescaling makes ``corr(z, e) = r*`` in
expectation at every ``n``; both scales (raw-strength ``measured_r`` and
copula ``copula_r``) are stored, and which one the figure reports is a prereg
decision, not one taken here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.stats import norm, rankdata

DEFAULT_N_VALUES = tuple(range(4, 16))
DEFAULT_N_ITER = 10_000
DEFAULT_SEED = 20260802
DEFAULT_R_STARS = (0.929, 0.989)
R_STAR_LABELS = {0.929: "SC3-Eval", 0.989: "RoboWorld"}
HIGHLIGHT_N = 7
CI_LEVEL = 0.95

FIG_PNG = "h3_n_sensitivity.png"
FIG_PDF = "h3_n_sensitivity.pdf"
DRAWS_FILE = "h3_draws.npz"

# Okabe-Ito, colourblind-safe
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")


@dataclass
class H3Result:
    n_values: np.ndarray  # (n_n,)
    r_stars: np.ndarray  # (n_r,)
    measured_r: np.ndarray  # (n_r, n_n, n_iter)
    copula_r: np.ndarray  # (n_r, n_n, n_iter) diagnostic
    lo: np.ndarray  # (n_r, n_n)
    hi: np.ndarray
    median: np.ndarray
    n_nan: np.ndarray  # (n_r, n_n)


def weighted_choice_without_replacement(rng: np.random.Generator,
                                        weights: np.ndarray, n: int,
                                        size: int) -> np.ndarray:
    """``size`` independent weighted samples of ``n`` distinct indices.

    Efraimidis-Spirakis exponential-key scheme: with keys
    ``-log(U_i) / w_i`` the ``n`` smallest keys are a weighted
    sample without replacement (equivalent to successive weighted draws).
    """
    w = np.asarray(weights, dtype=np.float64)
    k = w.size
    if n > k:
        raise ValueError(f"cannot draw {n} of {k} policies without replacement")
    keys = rng.exponential(size=(size, k)) / w[None, :]
    return np.argpartition(keys, n - 1, axis=1)[:, :n]


def standardize_rows(z: np.ndarray) -> np.ndarray:
    """Centre each row and scale it to exact unit (population) variance.

    Van der Waerden scores are symmetric but under-dispersed at small ``n``;
    the copula needs ``var(z) == 1`` for ``r* z + sqrt(1 - r*^2) eps`` to have
    correlation ``r*`` with ``z``.  Degenerate rows (all-equal, sd 0) are left
    at zero and surface as NaN correlations downstream.
    """
    z = np.asarray(z, dtype=np.float64)
    z = z - z.mean(axis=1, keepdims=True)
    sd = np.sqrt((z * z).mean(axis=1, keepdims=True))
    return np.divide(z, sd, out=np.zeros_like(z), where=sd > 0)


def _rowwise_pearson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    num = (xc * yc).sum(axis=1)
    den = np.sqrt((xc * xc).sum(axis=1) * (yc * yc).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def simulate(draws: np.ndarray, episodes: np.ndarray, *,
             n_values: Sequence[int] = DEFAULT_N_VALUES,
             r_stars: Sequence[float] = DEFAULT_R_STARS,
             n_iter: int = DEFAULT_N_ITER,
             seed: int = DEFAULT_SEED,
             ci_level: float = CI_LEVEL) -> H3Result:
    """Run the H3 n-sensitivity simulation against bootstrap BT strengths."""
    draws = np.asarray(draws, dtype=np.float64)
    episodes = np.asarray(episodes, dtype=np.float64)
    n_values = np.asarray(list(n_values), dtype=int)
    r_stars = np.asarray(list(r_stars), dtype=float)
    n_draws = draws.shape[0]

    measured = np.empty((r_stars.size, n_values.size, n_iter))
    copula = np.empty_like(measured)
    rng = np.random.default_rng(seed)

    for ni, n in enumerate(n_values):
        sel = weighted_choice_without_replacement(rng, episodes, int(n), n_iter)
        draw_idx = rng.integers(0, n_draws, size=n_iter)
        theta = draws[draw_idx[:, None], sel]  # (n_iter, n)
        ranks = rankdata(theta, axis=1)
        # van der Waerden scores, rescaled to exact unit variance so that
        # corr(z, e) == r* at every n (see module docstring)
        z = standardize_rows(norm.ppf(ranks / (n + 1.0)))
        for ri, r_star in enumerate(r_stars):
            eps = rng.standard_normal((n_iter, int(n)))
            e = r_star * z + np.sqrt(1.0 - r_star ** 2) * eps
            measured[ri, ni] = _rowwise_pearson(theta, e)
            copula[ri, ni] = _rowwise_pearson(z, e)

    tail = 100.0 * (1.0 - ci_level) / 2.0
    lo = np.nanpercentile(measured, tail, axis=2)
    hi = np.nanpercentile(measured, 100.0 - tail, axis=2)
    med = np.nanmedian(measured, axis=2)
    n_nan = np.isnan(measured).sum(axis=2)
    return H3Result(n_values=n_values, r_stars=r_stars, measured_r=measured,
                    copula_r=copula, lo=lo, hi=hi, median=med, n_nan=n_nan)


def make_figure(result: H3Result, out_dir: str | Path, *,
                ci_level: float = CI_LEVEL) -> list[Path]:
    """Single-panel, colourblind-safe band plot; PNG + PDF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=200)
    pct = int(round(100 * ci_level))

    for ri, r_star in enumerate(result.r_stars):
        color = COLORS[ri % len(COLORS)]
        label = R_STAR_LABELS.get(round(float(r_star), 3))
        legend = f"true r* = {r_star:.3f}"
        if label:
            legend += f"  ({label})"
        ax.fill_between(result.n_values, result.lo[ri], result.hi[ri],
                        color=color, alpha=0.22, linewidth=0)
        ax.plot(result.n_values, result.median[ri], color=color, linewidth=2.0,
                marker="o", markersize=3.5, label=legend)
        ax.plot(result.n_values, result.lo[ri], color=color, linewidth=0.9,
                linestyle="--", alpha=0.9)
        ax.plot(result.n_values, result.hi[ri], color=color, linewidth=0.9,
                linestyle="--", alpha=0.9)
        ax.axhline(r_star, color=color, linewidth=0.7, linestyle=":", alpha=0.6)

    n_lo, n_hi = int(result.n_values.min()), int(result.n_values.max())
    # headroom above r = 1 so the callouts never sit on top of a band
    y_bottom = np.floor((float(np.nanmin(result.lo)) - 0.03) * 10) / 10

    # annotate the published claims at their reported n, parked in the headroom
    if HIGHLIGHT_N in set(result.n_values.tolist()):
        labelled = [(ri, r) for ri, r in enumerate(result.r_stars)
                    if R_STAR_LABELS.get(round(float(r), 3))]
        for slot, (ri, r_star) in enumerate(labelled):
            label = R_STAR_LABELS[round(float(r_star), 3)]
            color = COLORS[ri % len(COLORS)]
            ax.plot([HIGHLIGHT_N], [r_star], marker="*", markersize=14,
                    color=color, markeredgecolor="black", markeredgewidth=0.5,
                    zorder=6, linestyle="none")
            left = slot % 2 == 0
            x_text = n_lo + 0.05 if left else n_hi - 2.9
            ax.annotate(
                f"{label}: reported r = {r_star:.3f}\nat n = {HIGHLIGHT_N}",
                xy=(HIGHLIGHT_N, r_star), xycoords="data",
                xytext=(x_text, 1.27), textcoords="data",
                fontsize=8, color="black", ha="left", va="top",
                bbox={"boxstyle": "round,pad=0.28", "facecolor": "white",
                      "edgecolor": color, "linewidth": 0.8, "alpha": 0.95},
                arrowprops={"arrowstyle": "->", "color": color, "linewidth": 1.0,
                            "shrinkB": 6},
                zorder=7,
            )

    ax.set_xlabel("number of policies compared, n (count)")
    ax.set_ylabel("measured Pearson r (unitless)")
    ax.set_title(f"H3: {pct}% interval of the measured evaluator-human\n"
                 "correlation at realistic policy counts")
    ax.set_xticks(result.n_values)
    # set_ticks enlarges the view interval, so pin the limits afterwards
    ax.set_yticks(np.round(np.arange(y_bottom, 1.001, 0.1), 2))
    ax.set_xlim(n_lo - 0.4, n_hi + 0.4)
    ax.set_ylim(y_bottom - 0.01, 1.34)
    ax.grid(True, linewidth=0.4, alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8)
    fig.tight_layout()

    paths = [out_dir / FIG_PNG, out_dir / FIG_PDF]
    for p in paths:
        fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return paths


def band_at(result: H3Result, n: int, *, scale: str = "raw",
            ci_level: float = CI_LEVEL) -> dict[float, tuple[float, float, float]]:
    """``{r_star: (lo, median, hi)}`` at a given ``n``.

    ``scale="raw"`` (default) is the plotted statistic,
    ``pearson(theta, evaluator)``; ``scale="copula"`` is the diagnostic
    ``pearson(z, evaluator)`` on the unit-variance normal scores.  Which of the
    two the paper reports is pinned at prereg lock, not here.
    """
    idx = int(np.where(result.n_values == n)[0][0])
    if scale == "raw":
        return {
            float(r): (float(result.lo[ri, idx]), float(result.median[ri, idx]),
                       float(result.hi[ri, idx]))
            for ri, r in enumerate(result.r_stars)
        }
    if scale != "copula":
        raise ValueError(f"unknown scale: {scale!r}")
    tail = 100.0 * (1.0 - ci_level) / 2.0
    out = {}
    for ri, r in enumerate(result.r_stars):
        vals = result.copula_r[ri, idx]
        out[float(r)] = (float(np.nanpercentile(vals, tail)),
                         float(np.nanmedian(vals)),
                         float(np.nanpercentile(vals, 100.0 - tail)))
    return out
