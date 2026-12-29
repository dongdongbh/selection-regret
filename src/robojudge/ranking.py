"""Bradley-Terry human ranking from RoboArena pairwise preferences.

Protocol (pinned by the pre-registration):

* One human comparison per session (slots A vs B).  A ``TIE`` contributes
  **0.5 wins to each side** -- ties are expanded explicitly here, never
  delegated to library defaults.
* Bradley-Terry MLE on the resulting (fractional) win matrix.
* Identifiability: mean log-strength fixed to 0.
* Primary policy set = policies with ``>= min_episodes`` episodes in the dump
  (episodes counted over *all* slots A..G, matching
  ``global_metadata.yaml: total_policy_episodes``).  Secondary set = all
  policies.
* Bootstrap: resample **sessions** with replacement (the session is the
  independent unit), recompute BT each draw.

Numerical note.  The solver minimises the BT negative log-likelihood plus a
ridge penalty ``ridge * ||theta||^2``.  With ``ridge > 0`` the objective is
strictly convex, so the estimate exists for every bootstrap resample -- some
resamples of the rare policies (8-33 episodes) are separated or drop a policy
entirely, where the unpenalised MLE is +/-inf or undefined.  The default
``ridge = 1e-6`` is small enough that the full-data estimates are unchanged to
~1e-5 (the ``rank`` CLI reports the measured deviation from ``ridge = 0``),
and it also pins the translation so ``mean(theta) == 0`` exactly.

Estimand.  That has a consequence the CIs must carry on their face.  For a
policy set whose bootstrap ensemble contains **separated** resamples, the
location and magnitude of those draws come from the penalty, so the interval is
a *penalized-BT (Gaussian prior) MAP* interval, not an MLE interval; only for
an ensemble with zero separated draws is the ridge numerical bookkeeping and
the interval an MLE interval.  :func:`estimand_label` decides which of the two
labels a set gets, and it is written into the CSV header, the ``estimand``
column and the manifest.  The ``rank --ridge-sensitivity`` mode quantifies the
residual dependence by re-running the bootstrap at bracketing ridge values and
reporting the largest CI-endpoint movement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize

DEFAULT_MIN_EPISODES = 600
DEFAULT_N_BOOTSTRAP = 10_000
DEFAULT_SEED = 20260802
DEFAULT_RIDGE = 1e-6
CI_LEVEL = 0.95

#: |theta| above this in a bootstrap draw means that resample is separated:
#: the unpenalised MLE would be infinite and the value is set by the penalty
SEPARATION_THRESHOLD = 5.0

#: gradient sup-norm above which a fit is not treated as converged
GRAD_TOL = 1e-5

#: ridge values bracketing the default, used by ``rank --ridge-sensitivity``
DEFAULT_RIDGE_SENSITIVITY = (1e-5, 1e-7)
DEFAULT_RIDGE_SENSITIVITY_DRAWS = 2_000

BT_SCORES_FILE = "bt_scores.csv"
BT_SCORES_ALL_FILE = "bt_scores_all.csv"
RANK_FLIP_FILE = "rank_flip_matrix.csv"
RANK_FLIP_ALL_FILE = "rank_flip_matrix_all.csv"
PAIRWISE_FILE = "pairwise_p_row_beats_col.csv"
PAIRWISE_ALL_FILE = "pairwise_p_row_beats_col_all.csv"
DRAWS_FILE = "bootstrap_draws.npz"


# --------------------------------------------------------------------------
# win matrix
# --------------------------------------------------------------------------


@dataclass
class Comparisons:
    """Session-level pairwise comparisons over a fixed policy list."""

    policies: list[str]
    a_idx: np.ndarray  # int64 (n_sessions,)
    b_idx: np.ndarray  # int64 (n_sessions,)
    w_ab: np.ndarray  # float64 wins credited to A over B (1.0 / 0.5 / 0.0)
    w_ba: np.ndarray  # float64 wins credited to B over A

    @property
    def n_sessions(self) -> int:
        return int(self.a_idx.size)

    @property
    def n_policies(self) -> int:
        return len(self.policies)


def build_comparisons(policy_a: Sequence[str], policy_b: Sequence[str],
                      preference: Sequence[str],
                      policies: Sequence[str]) -> Comparisons:
    """Encode sessions as fractional pairwise wins; ties are half-wins."""
    index = {p: i for i, p in enumerate(policies)}
    a_idx, b_idx, w_ab, w_ba = [], [], [], []
    for pa, pb, pref in zip(policy_a, policy_b, preference):
        if pa not in index or pb not in index:
            continue
        if pref == "A":
            wa, wb = 1.0, 0.0
        elif pref == "B":
            wa, wb = 0.0, 1.0
        elif pref == "TIE":
            wa, wb = 0.5, 0.5
        else:
            raise ValueError(f"unexpected preference value: {pref!r}")
        a_idx.append(index[pa])
        b_idx.append(index[pb])
        w_ab.append(wa)
        w_ba.append(wb)
    return Comparisons(
        policies=list(policies),
        a_idx=np.asarray(a_idx, dtype=np.int64),
        b_idx=np.asarray(b_idx, dtype=np.int64),
        w_ab=np.asarray(w_ab, dtype=np.float64),
        w_ba=np.asarray(w_ba, dtype=np.float64),
    )


def win_matrix(cmp: Comparisons, sel: np.ndarray | None = None) -> np.ndarray:
    """``W[i, j]`` = fractional wins of policy ``i`` over policy ``j``."""
    k = cmp.n_policies
    if sel is None:
        a, b, wab, wba = cmp.a_idx, cmp.b_idx, cmp.w_ab, cmp.w_ba
    else:
        a, b, wab, wba = cmp.a_idx[sel], cmp.b_idx[sel], cmp.w_ab[sel], cmp.w_ba[sel]
    flat = np.bincount(a * k + b, weights=wab, minlength=k * k)
    flat += np.bincount(b * k + a, weights=wba, minlength=k * k)
    return flat.reshape(k, k)


# --------------------------------------------------------------------------
# Bradley-Terry solver
# --------------------------------------------------------------------------


def _bt_objective(theta: np.ndarray, W: np.ndarray, N: np.ndarray,
                  wins: np.ndarray, ridge: float) -> tuple[float, np.ndarray]:
    d = theta[:, None] - theta[None, :]
    # log sigma(d) computed stably
    log_sig = -np.logaddexp(0.0, -d)
    nll = -float(np.sum(W * log_sig))
    sig = 1.0 / (1.0 + np.exp(-d))
    grad = np.sum(N * sig, axis=1) - wins
    if ridge:
        nll += ridge * float(theta @ theta)
        grad = grad + 2.0 * ridge * theta
    return nll, grad


@dataclass
class BTFit:
    """One Bradley-Terry fit plus the optimiser's own verdict on it."""

    theta: np.ndarray
    success: bool
    status: int
    message: str
    grad_max: float
    n_iter: int

    @property
    def converged(self) -> bool:
        """Optimiser reported success *and* the gradient really is flat."""
        return bool(self.success) and self.grad_max <= GRAD_TOL


def bt_fit(W: np.ndarray, *, ridge: float = DEFAULT_RIDGE,
           tol: float = 1e-9, max_iter: int = 1000,
           init: np.ndarray | None = None) -> BTFit:
    """Bradley-Terry fit with convergence diagnostics.

    Same optimisation as :func:`bt_log_strengths` (which is a thin wrapper);
    this variant also returns ``res.success``/status and the sup-norm of the
    final gradient, so a bootstrap can record whether each of its fits actually
    converged instead of assuming it.
    """
    W = np.asarray(W, dtype=np.float64)
    k = W.shape[0]
    if k == 0:
        return BTFit(np.zeros(0), True, 0, "empty", 0.0, 0)
    N = W + W.T
    np.fill_diagonal(N, 0.0)
    wins = W.sum(axis=1)
    theta0 = np.zeros(k) if init is None else np.asarray(init, dtype=np.float64).copy()
    res = minimize(
        _bt_objective,
        theta0,
        args=(W, N, wins, float(ridge)),
        jac=True,
        method="L-BFGS-B",
        # ftol is *relative* to the (large) NLL, so drive the stop on the
        # projected-gradient tolerance instead.
        options={"maxiter": max_iter, "ftol": 1e-16, "gtol": tol},
    )
    theta = np.asarray(res.x, dtype=np.float64)
    jac = np.asarray(res.jac, dtype=np.float64) if res.jac is not None else np.zeros(k)
    return BTFit(
        theta=theta - theta.mean(),
        success=bool(res.success),
        status=int(getattr(res, "status", -1)),
        message=str(getattr(res, "message", "")),
        grad_max=float(np.max(np.abs(jac))) if jac.size else 0.0,
        n_iter=int(getattr(res, "nit", -1)),
    )


def bt_log_strengths(W: np.ndarray, *, ridge: float = DEFAULT_RIDGE,
                     tol: float = 1e-9, max_iter: int = 1000,
                     init: np.ndarray | None = None) -> np.ndarray:
    """Bradley-Terry log-strengths, mean-centred.

    ``W[i, j]`` may be fractional (ties expanded to 0.5/0.5).  Returns
    ``theta`` with ``mean(theta) == 0``.
    """
    return bt_fit(W, ridge=ridge, tol=tol, max_iter=max_iter, init=init).theta


# --------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------


@dataclass
class BootstrapResult:
    policies: list[str]
    point: np.ndarray  # (K,) point-estimate log-strengths
    draws: np.ndarray  # (n_draws, K)
    n_sessions: int
    seed: int
    ridge: float
    #: per-draw optimiser verdict (res.success and a flat gradient)
    converged: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    #: per-draw gradient sup-norm at the returned theta
    grad_max: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: per-draw separation flag (max |theta| > SEPARATION_THRESHOLD)
    separated: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    point_fit: BTFit | None = None


def bootstrap_bt(cmp: Comparisons, *, n_draws: int = DEFAULT_N_BOOTSTRAP,
                 seed: int = DEFAULT_SEED, ridge: float = DEFAULT_RIDGE,
                 progress_every: int = 0,
                 separation_threshold: float = SEPARATION_THRESHOLD) -> BootstrapResult:
    """Session-level bootstrap of the BT log-strengths.

    Every fit's ``res.success``/gradient is checked and recorded per draw,
    together with the separation flag, so the freeze can state how many of its
    10,000 fits converged rather than assuming all of them did.
    """
    point_fit = bt_fit(win_matrix(cmp), ridge=ridge)
    point = point_fit.theta
    rng = np.random.default_rng(seed)
    n = cmp.n_sessions
    k = cmp.n_policies
    draws = np.empty((n_draws, k), dtype=np.float64)
    converged = np.empty(n_draws, dtype=bool)
    grad_max = np.empty(n_draws, dtype=np.float64)
    for d in range(n_draws):
        sel = rng.integers(0, n, size=n)
        fit = bt_fit(win_matrix(cmp, sel), ridge=ridge, init=point)
        draws[d] = fit.theta
        converged[d] = fit.converged
        grad_max[d] = fit.grad_max
        if progress_every and (d + 1) % progress_every == 0:
            print(f"  ... {d + 1}/{n_draws} bootstrap draws", flush=True)
    separated = np.abs(draws).max(axis=1) > separation_threshold
    return BootstrapResult(policies=list(cmp.policies), point=point, draws=draws,
                           n_sessions=n, seed=seed, ridge=ridge,
                           converged=converged, grad_max=grad_max,
                           separated=separated, point_fit=point_fit)


def pairwise_win_prob(draws: np.ndarray) -> np.ndarray:
    """``P[i, j]`` = P(strength_i > strength_j) across bootstrap draws.

    Exact ties in a draw split 0.5/0.5; the diagonal is 0.  This is *not* a
    flip-probability matrix -- see :func:`rank_flip_matrix`.
    """
    gt = (draws[:, :, None] > draws[:, None, :]).mean(axis=0)
    eq = (draws[:, :, None] == draws[:, None, :]).mean(axis=0)
    p = gt + 0.5 * eq
    np.fill_diagonal(p, 0.0)
    return p


def point_rank_positions(point: np.ndarray) -> np.ndarray:
    """0-based position of each policy in the point ranking (best first)."""
    order = np.argsort(-np.asarray(point, dtype=np.float64), kind="stable")
    pos = np.empty(order.size, dtype=np.int64)
    pos[order] = np.arange(order.size)
    return pos


def rank_flip_matrix(draws: np.ndarray, point: np.ndarray) -> np.ndarray:
    """``F[i, j]`` = P(policy ``i`` is *outranked by* policy ``j``).

    Defined only where ``i`` is ranked **above** ``j`` in the point ranking --
    the upper triangle once rows and columns are ordered by that ranking, i.e.
    the probability that the frozen ordering of the pair is reversed in a
    bootstrap draw (exact ties split 0.5/0.5).  Every other cell, including the
    diagonal and the whole lower triangle, is ``NaN``: below the diagonal the
    flip probability is the complement ``1 - F[j, i]``, and repeating it would
    invite reading a flip probability off a pair in the wrong direction.
    """
    draws = np.asarray(draws, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)
    beats = pairwise_win_prob(draws)
    pos = point_rank_positions(point)
    above = pos[:, None] < pos[None, :]
    flip = np.full(beats.shape, np.nan)
    # P(i outranked by j) = P(theta_j > theta_i) = beats[j, i]
    flip[above] = beats.T[above]
    return flip


def bootstrap_diagnostics(draws: np.ndarray,
                          threshold: float = SEPARATION_THRESHOLD,
                          converged: np.ndarray | None = None,
                          grad_max: np.ndarray | None = None) -> dict[str, Any]:
    """Separation and convergence diagnostics for a bootstrap ensemble.

    A resample that isolates or fully separates a rarely-compared policy has an
    unbounded unpenalised MLE; with ``ridge > 0`` it lands at a large but finite
    ``|theta|``.  Draws with ``max |theta| > threshold`` are flagged so the
    magnitude of that effect is on the record rather than silently baked in.
    ``converged``/``grad_max`` (from :func:`bootstrap_bt`) put the optimiser's
    own verdict on the record too.
    """
    mx = np.abs(draws).max(axis=1)
    out = {
        "threshold": float(threshold),
        "n_draws": int(draws.shape[0]),
        "n_draws_above_threshold": int((mx > threshold).sum()),
        "frac_draws_above_threshold": float((mx > threshold).mean()),
        "max_abs_theta": float(mx.max()),
        "max_abs_theta_p50": float(np.percentile(mx, 50)),
        "max_abs_theta_p99": float(np.percentile(mx, 99)),
    }
    if converged is not None:
        conv = np.asarray(converged, dtype=bool)
        out["n_draws_not_converged"] = int((~conv).sum())
        out["frac_draws_converged"] = float(conv.mean()) if conv.size else float("nan")
        sep = mx > threshold
        out["n_draws_not_converged_and_separated"] = int((~conv & sep).sum())
    if grad_max is not None:
        g = np.asarray(grad_max, dtype=np.float64)
        out["grad_max_over_draws"] = float(g.max()) if g.size else float("nan")
        out["grad_max_p99"] = float(np.percentile(g, 99)) if g.size else float("nan")
        out["grad_tol"] = float(GRAD_TOL)
    return out


def estimand_label(diagnostics: dict[str, Any], ridge: float) -> str:
    """What the bootstrap interval of this ensemble is an interval *of*.

    With at least one separated resample the penalty -- not the data -- sets
    the location and magnitude of those draws, so the interval is a
    penalized-BT (Gaussian prior) MAP interval and must say so.
    """
    if int(diagnostics.get("n_draws_above_threshold", 0)) > 0:
        return (f"penalized-BT (Gaussian prior, ridge={ridge:g}) MAP; "
                f"{diagnostics['n_draws_above_threshold']}/{diagnostics['n_draws']} "
                f"bootstrap resamples separated (max|theta| > "
                f"{diagnostics['threshold']:g}), where the penalty sets the "
                f"magnitude -- NOT an MLE interval")
    return (f"BT MLE (ridge={ridge:g} numerical only; "
            f"0/{diagnostics['n_draws']} resamples separated)")


def estimand_token(diagnostics: dict[str, Any], ridge: float) -> str:
    """Compact machine-readable form of :func:`estimand_label`."""
    kind = ("penalized-BT-MAP"
            if int(diagnostics.get("n_draws_above_threshold", 0)) > 0 else "BT-MLE")
    return f"{kind}(ridge={ridge:g})"


def strength_cis(draws: np.ndarray, level: float = CI_LEVEL) -> tuple[np.ndarray, np.ndarray]:
    lo = 100.0 * (1.0 - level) / 2.0
    return (np.percentile(draws, lo, axis=0), np.percentile(draws, 100.0 - lo, axis=0))


def ridge_sensitivity(cmp: Comparisons, *,
                      ridges: Sequence[float] = DEFAULT_RIDGE_SENSITIVITY,
                      n_draws: int = DEFAULT_RIDGE_SENSITIVITY_DRAWS,
                      seed: int = DEFAULT_SEED, level: float = CI_LEVEL,
                      progress_every: int = 0) -> dict[str, Any]:
    """How far do the bootstrap CI endpoints move when the ridge changes?

    Re-runs the *whole* bootstrap (same seed, so the same resamples) at each
    ridge in ``ridges`` and reports the largest movement of any CI endpoint of
    any policy between the two runs -- the bound on how much of the reported
    uncertainty is the penalty rather than the data.
    """
    ridges = [float(r) for r in ridges]
    if len(ridges) < 2:
        raise ValueError("ridge sensitivity needs at least two ridge values")
    per_ridge: dict[str, Any] = {}
    los: list[np.ndarray] = []
    his: list[np.ndarray] = []
    for r in ridges:
        res = bootstrap_bt(cmp, n_draws=n_draws, seed=seed, ridge=r,
                           progress_every=progress_every)
        lo, hi = strength_cis(res.draws, level)
        los.append(lo)
        his.append(hi)
        diag = bootstrap_diagnostics(res.draws, converged=res.converged,
                                     grad_max=res.grad_max)
        per_ridge[f"{r:g}"] = {
            "ci_lo": lo.tolist(),
            "ci_hi": hi.tolist(),
            "point": res.point.tolist(),
            "n_draws_separated": diag["n_draws_above_threshold"],
            "n_draws_not_converged": diag.get("n_draws_not_converged"),
            "max_abs_theta": diag["max_abs_theta"],
        }
    d_lo = np.abs(los[0] - los[-1])
    d_hi = np.abs(his[0] - his[-1])
    move = np.maximum(d_lo, d_hi)
    worst = int(np.argmax(move))
    return {
        "ridges": ridges,
        "n_draws": int(n_draws),
        "seed": int(seed),
        "ci_level": float(level),
        "policies": list(cmp.policies),
        "max_ci_endpoint_movement": float(move.max()),
        "max_ci_endpoint_movement_policy": cmp.policies[worst],
        "max_lo_movement": float(d_lo.max()),
        "max_hi_movement": float(d_hi.max()),
        "per_policy_max_movement": {p: float(m)
                                    for p, m in zip(cmp.policies, move)},
        "per_ridge": per_ridge,
        "note": (f"bootstrap re-run at ridge {ridges[0]:g} vs {ridges[-1]:g} "
                 f"({n_draws} draws each, same seed/resamples); the movement is "
                 f"the penalty's contribution to the interval endpoints"),
    }


# --------------------------------------------------------------------------
# sessions table helpers
# --------------------------------------------------------------------------


def load_sessions(path: str | Path) -> dict[str, Any]:
    """Read the parser output into plain python/numpy columns."""
    table = pq.read_table(path)
    cols = {
        name: table.column(name).to_pylist()
        for name in ("session_id", "policy_a", "policy_b", "preference",
                     "episode_policies")
    }
    return cols


def episode_counts(episode_policies: Iterable[Sequence[str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for names in episode_policies:
        for name in names:
            counts[name] = counts.get(name, 0) + 1
    return counts


def order_policies(counts: dict[str, int]) -> list[str]:
    """Deterministic policy order: descending episodes, then name."""
    return [p for p, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def comparison_tallies(cmp: Comparisons) -> dict[str, np.ndarray]:
    W = win_matrix(cmp)
    N = W + W.T
    np.fill_diagonal(N, 0.0)
    tie_mask_ab = cmp.w_ab == 0.5
    ties = np.zeros(cmp.n_policies)
    np.add.at(ties, cmp.a_idx[tie_mask_ab], 1.0)
    np.add.at(ties, cmp.b_idx[tie_mask_ab], 1.0)
    wins = np.zeros(cmp.n_policies)
    np.add.at(wins, cmp.a_idx[cmp.w_ab == 1.0], 1.0)
    np.add.at(wins, cmp.b_idx[cmp.w_ba == 1.0], 1.0)
    losses = np.zeros(cmp.n_policies)
    np.add.at(losses, cmp.b_idx[cmp.w_ab == 1.0], 1.0)
    np.add.at(losses, cmp.a_idx[cmp.w_ba == 1.0], 1.0)
    return {
        "n_comparisons": N.sum(axis=1),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "half_wins": W.sum(axis=1),
    }
