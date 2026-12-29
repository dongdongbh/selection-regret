"""Batched Bradley-Terry fits for the review5 double bootstraps.

`rankmod.bt_log_strengths` fits one 7x7 win matrix with L-BFGS-B (about 2 ms).
A 400 x 1,000 double bootstrap needs millions of fits, so this module solves the
SAME penalised objective (ties = half wins, ridge * ||theta||^2, mean-centred)
for a whole batch of win matrices at once with damped Newton steps.  The optimum
is unique (strictly convex), so the answer is the same point; `check()` asserts
it against `rankmod` draw by draw, and c11 additionally reproduces c1's and c9's
winner-agreement numbers exactly with it.

Win matrices come from session counts: W_flat = counts @ M, where M (n x k*k)
holds each session's win credit.  Counts are integers and credits are 0, 0.5 or
1, so W is exact in float64 and equals `rankmod.win_matrix(cmp, sel)`.
"""

from __future__ import annotations

import numpy as np

RIDGE = 1e-6


def incidence(a_idx, b_idx, w_ab, w_ba, k: int) -> np.ndarray:
    """(n, k*k) matrix: row s carries session s's credit at [a*k+b] and [b*k+a]."""
    n = len(a_idx)
    M = np.zeros((n, k * k))
    r = np.arange(n)
    np.add.at(M, (r, np.asarray(a_idx) * k + np.asarray(b_idx)), w_ab)
    np.add.at(M, (r, np.asarray(b_idx) * k + np.asarray(a_idx)), w_ba)
    return M


def cmp_incidence(cmp) -> np.ndarray:
    return incidence(cmp.a_idx, cmp.b_idx, cmp.w_ab, cmp.w_ba, cmp.n_policies)


def counts(sel: np.ndarray, n: int) -> np.ndarray:
    """(B, n) multiplicity of each session in each row of sel (B, m)."""
    B = sel.shape[0]
    flat = (np.arange(B)[:, None] * n + sel).ravel()
    return np.bincount(flat, minlength=B * n).reshape(B, n).astype(np.float64)


def _nll(th, W, ridge):
    d = th[:, :, None] - th[:, None, :]
    return (W * np.logaddexp(0.0, -d)).sum((1, 2)) + ridge * (th * th).sum(1)


def bt_batch(W: np.ndarray, init=None, ridge: float = RIDGE, tol: float = 1e-10,
             max_iter: int = 200) -> np.ndarray:
    """Mean-centred BT log-strengths for W (B, k, k); raises if any fit fails."""
    W = np.asarray(W, dtype=np.float64)
    B, k, _ = W.shape
    N = W + W.transpose(0, 2, 1)
    wins = W.sum(2)
    th = np.zeros((B, k)) if init is None else np.broadcast_to(init, (B, k)).copy()
    f = _nll(th, W, ridge)
    diag = np.arange(k)
    act = np.arange(B)
    for _ in range(max_iter):
        t_a, W_a, N_a = th[act], W[act], N[act]
        d = t_a[:, :, None] - t_a[:, None, :]
        s = 1.0 / (1.0 + np.exp(-d))
        g = (N_a * s).sum(2) - wins[act] + 2.0 * ridge * t_a
        keep = np.abs(g).max(1) > tol
        if not keep.any():
            act = act[:0]
            break
        act, t_a, W_a, N_a, s, g = act[keep], t_a[keep], W_a[keep], N_a[keep], s[keep], g[keep]
        h = N_a * s * (1.0 - s)
        H = -h
        H[:, diag, diag] = h.sum(2) + 2.0 * ridge
        step = np.linalg.solve(H, g[..., None])[..., 0]
        dec = (g * step).sum(1)
        f_a = f[act]
        t = np.ones(act.size)
        for _ in range(60):
            new = t_a - t[:, None] * step
            fn = _nll(new, W_a, ridge)
            ok = fn <= f_a - 1e-4 * t * dec + 1e-12 * np.abs(f_a)
            if ok.all():
                break
            t = np.where(ok, t, t / 2)
        th[act], f[act] = new, fn
    if act.size:
        raise RuntimeError(f"{act.size} BT fits did not reach |grad| <= {tol}")
    return th - th.mean(1, keepdims=True)


def fit_sel(M: np.ndarray, sel: np.ndarray, init, k: int) -> np.ndarray:
    """BT fits for each row of session draws sel (B, n) on incidence M."""
    W = counts(sel, M.shape[0]) @ M
    return bt_batch(W.reshape(-1, k, k), init)


def check(cmp, rankmod, n_draws: int = 200, seed: int = 0) -> dict:
    """Batched fits equal rankmod's L-BFGS fits on random session resamples."""
    k = cmp.n_policies
    M = cmp_incidence(cmp)
    n = cmp.n_sessions
    rng = np.random.default_rng(seed)
    sel = rng.integers(0, n, size=(n_draws, n))
    W_fast = (counts(sel, n) @ M).reshape(-1, k, k)
    p = rankmod.bt_log_strengths(rankmod.win_matrix(cmp), ridge=RIDGE)
    fast = bt_batch(W_fast, p)
    ref = np.stack([rankmod.bt_log_strengths(rankmod.win_matrix(cmp, s), ridge=RIDGE, init=p)
                    for s in sel])
    w_diff = max(np.abs(W_fast[i] - rankmod.win_matrix(cmp, sel[i])).max()
                 for i in range(n_draws))
    d = float(np.abs(fast - ref).max())
    same = int((fast.argmax(1) == ref.argmax(1)).sum())
    assert w_diff == 0.0 and d < 1e-5 and same == n_draws, (w_diff, d, same)
    return {"n_draws": n_draws, "max_abs_win_matrix_diff": float(w_diff),
            "max_abs_theta_diff": d, "argmax_equal": same}
