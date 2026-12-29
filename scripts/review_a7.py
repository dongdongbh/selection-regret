"""A7 — the Deviation 3 method arm: a stacked re-scoring, held out by policy.

    OMP_NUM_THREADS=4 uv run python scripts/review_a7.py

Deviation 3 exists because the method promised in prereg section 3 cannot
move the locked statistic. Aggregation is induced-preference Bradley-Terry, so
any per-episode re-scoring that is one increasing function of the judge's own
scalar leaves every within-session winner unchanged and leaves Kendall's tau
exactly where it was. The fix, adopted 2026-09-01, is a re-scoring whose input
is a per-episode **vector**, which can reverse a within-session order.

What runs here, word for word from the registered text:

1. **Inputs allowed** — the judge's own scalar, the same judge's secondary
   numeric outputs (SigLIP2's per-frame cosines; the first-frame and shuffled
   arm scores from A3), and the other headline judges' scalars.
   **Forbidden** — episode duration, instruction text, anything the blind floor
   uses. A **floor-only** stacker built from exactly those forbidden features is
   fitted beside it, so a gain cannot be the floor in disguise.
2. **Fitting** — pairwise logistic regression on sessions, which is
   Bradley-Terry with the re-scoring as the score function, trained only on
   sessions whose two policies are both in the training fold.
3. **Held out** — leave-one-policy-out over the frozen seven policies. Each
   fold's tau is the full leaderboard with the held-out policy scored by a model
   that never saw its sessions.
4. **Decision rule, directional** — a gain only if the paired interval of
   (stacked tau - best single-judge tau) excludes zero AND the top-1 flip rate
   does not rise. Otherwise the method part is reported as a null.
5. **Tie-break variant** — reported beside it, never instead of it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from robojudge import ranking as rankmod
from robojudge.review import core as C

N_DRAWS = C.N_BOOTSTRAP
LAMBDA_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]

JUDGES = ["roboreward_4b", "roboreward_8b", "cosmos_reason2_8b",
          "qwen25vl_7b", "internvl3_8b", "siglip2_b16"]

W = {"A": 1.0, "TIE": 0.5, "B": 0.0}


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------


def per_frame_cosines(n_frames: int = 3) -> dict[str, list[float]]:
    """SigLIP2's secondary numeric output, straight from the recorded rows."""
    base = C.REPO / "runs/judge/full-2026-08/siglip2_b16/video"
    out: dict[str, list[float]] = {}
    for shard in sorted(base.glob("shard-*")):
        if not (shard / "manifest.json").is_file():
            continue
        with open(shard / "scores.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                v = (row.get("extra") or {}).get("per_frame_cosine") or []
                out[row["episode_id"]] = (list(v) + [np.nan] * n_frames)[:n_frames]
    return out


def build_features(st: C.SessionTable) -> tuple[np.ndarray, list[str], np.ndarray,
                                                list[str], list[str]]:
    """Episode-level design matrices: the allowed one and the forbidden floor."""
    ep_ids = [f"{s}:{slot}" for s in st.session_ids for slot in ("A", "B")]
    pos = {e: i for i, e in enumerate(ep_ids)}
    n = len(ep_ids)

    cols: list[np.ndarray] = []
    names: list[str] = []

    def add(name: str, scores: dict[str, float | None]) -> None:
        v = np.full(n, np.nan)
        for e, s in scores.items():
            if e in pos and s is not None:
                v[pos[e]] = s
        cols.append(v)
        names.append(name)

    for j in JUDGES:
        add(f"{j}.video", C.arm_scores("full-2026-08", j, "video")[0])
    pfc = per_frame_cosines()
    for k in range(3):
        v = np.full(n, np.nan)
        for e, vals in pfc.items():
            if e in pos:
                v[pos[e]] = vals[k]
        cols.append(v)
        names.append(f"siglip2_b16.per_frame_cosine[{k}]")
    for j, arm in [("internvl3_8b", "first_frame"), ("internvl3_8b", "shuffled"),
                   ("siglip2_b16", "first_frame"), ("siglip2_b16", "shuffled")]:
        add(f"{j}.{arm}", C.arm_scores("a3-2026-08-09", j, arm)[0])

    X = np.column_stack(cols)

    # the forbidden set, used only for the floor-only control
    dur = np.full(n, np.nan)
    instr_chars = np.full(n, np.nan)
    instr_words = np.full(n, np.nan)
    for i, sid in enumerate(st.session_ids):
        text = st.meta["language_instruction"][i]
        for slot, key in (("A", "a_duration"), ("B", "b_duration")):
            p = pos[f"{sid}:{slot}"]
            dur[p] = st.meta[key][i]
            instr_chars[p] = len(text)
            instr_words[p] = len(text.split())
    F = np.column_stack([dur, instr_chars, instr_words])
    fnames = ["episode_duration", "instruction_chars", "instruction_words"]
    return X, names, F, fnames, ep_ids


# ---------------------------------------------------------------------------
# pairwise logistic regression = Bradley-Terry with a linear score function
# ---------------------------------------------------------------------------


def fit_pairwise(D: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float,
                 init: np.ndarray | None = None) -> np.ndarray:
    """L2-penalised logistic fit on the difference rows ``D`` (no intercept).

    An intercept would cancel in a within-session difference, so there is none;
    the parameter count is exactly the number of features.
    """
    k = D.shape[1]

    def obj(b: np.ndarray) -> tuple[float, np.ndarray]:
        m = -y * (D @ b)
        loss = float(w @ np.logaddexp(0.0, m)) + lam * float(b @ b)
        s = 1.0 / (1.0 + np.exp(-m))
        grad = D.T @ (w * (-y) * s) + 2.0 * lam * b
        return loss, grad

    b0 = np.zeros(k) if init is None else np.asarray(init, dtype=float).copy()
    res = minimize(obj, b0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-8})
    return np.asarray(res.x, dtype=float)


def standardise(X: np.ndarray, train_eps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd over the training fold's episodes only, NaN-safe."""
    sub = X[train_eps]
    mu = np.nanmean(sub, axis=0)
    sd = np.nanstd(sub, axis=0)
    sd[~np.isfinite(sd) | (sd <= 0)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    return mu, sd


def scored(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Every episode's stacked score; a missing feature falls back to the fold mean."""
    Z = (X - mu) / sd
    return np.nan_to_num(Z, nan=0.0) @ beta


# ---------------------------------------------------------------------------


def bt_from_pref(pref: np.ndarray, pa: np.ndarray, pb: np.ndarray,
                 sel: np.ndarray | None = None) -> np.ndarray:
    """Bradley-Terry log-strengths from +1/-1/0 (NaN = session unusable)."""
    idx = np.arange(pref.size) if sel is None else sel
    p = pref[idx]
    ok = ~np.isnan(p)
    idx = idx[ok]
    p = p[ok]
    k = C.N_POLICIES
    wa = np.where(p > 0, 1.0, np.where(p < 0, 0.0, 0.5))
    flat = np.bincount(pa[idx] * k + pb[idx], weights=wa, minlength=k * k)
    flat += np.bincount(pb[idx] * k + pa[idx], weights=1.0 - wa, minlength=k * k)
    return rankmod.bt_log_strengths(flat.reshape(k, k))


def pref_from_scores(s: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    sa, sb = s[ia], s[ib]
    out = np.sign(sa - sb)
    out[np.isnan(sa) | np.isnan(sb)] = np.nan
    return out


def make_rows(Z: np.ndarray, ia: np.ndarray, ib: np.ndarray, sess: np.ndarray,
              hw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Difference rows, targets and weights; a human tie becomes two half rows."""
    d = Z[ia[sess]] - Z[ib[sess]]
    w = hw[sess]
    direct = w != 0.5
    D = np.vstack([d[direct], d[~direct], d[~direct]])
    y = np.concatenate([np.where(w[direct] == 1.0, 1.0, -1.0),
                        np.ones((~direct).sum()), -np.ones((~direct).sum())])
    sw = np.concatenate([np.ones(direct.sum()),
                         np.full((~direct).sum(), 0.5), np.full((~direct).sum(), 0.5)])
    return D, y, sw


def main() -> None:
    t0 = time.time()
    st = C.load_sessions()
    n_sess = len(st.rows)
    X, names, F, fnames, ep_ids = build_features(st)
    print(f"[a7] {n_sess} sessions, {X.shape[1]} allowed features, "
          f"{F.shape[1]} floor features ({time.time() - t0:.0f}s)", flush=True)

    pos = {e: i for i, e in enumerate(ep_ids)}
    ia = np.array([pos[f"{s}:A"] for s in st.session_ids])
    ib = np.array([pos[f"{s}:B"] for s in st.session_ids])
    pa = np.array([C.POLICIES.index(a) for _, a, _, _ in st.rows])
    pb = np.array([C.POLICIES.index(b) for _, _, b, _ in st.rows])
    hw = np.array([W[p] for _, _, _, p in st.rows])
    human_pref = np.where(hw == 1.0, 1.0, np.where(hw == 0.0, -1.0, 0.0))

    # the forbidden features that cancel within a session, demonstrated not assumed
    zero_cols = [fnames[k] for k in range(F.shape[1])
                 if np.allclose(F[ia, k] - F[ib, k], 0.0)]

    judge_pref = {j: pref_from_scores(X[:, names.index(f"{j}.video")], ia, ib)
                  for j in JUDGES}

    folds = list(range(C.N_POLICIES))
    in_train = {p: (pa != p) & (pb != p) for p in folds}
    train_sess = {p: np.flatnonzero(in_train[p]) for p in folds}
    train_eps = {p: np.union1d(ia[train_sess[p]], ib[train_sess[p]]) for p in folds}

    # --- regularisation, chosen by nested leave-one-policy-out on training folds
    lam_for = {}
    for p in folds:
        best, best_ll = LAMBDA_GRID[0], np.inf
        inner_pols = [q for q in folds if q != p]
        for lam in LAMBDA_GRID:
            lls = []
            for q in inner_pols:
                tr = np.flatnonzero((pa != p) & (pb != p) & (pa != q) & (pb != q))
                te = np.flatnonzero((pa != p) & (pb != p) & ((pa == q) | (pb == q)))
                if tr.size == 0 or te.size == 0:
                    continue
                mu, sd = standardise(X, np.union1d(ia[tr], ib[tr]))
                Z = np.nan_to_num((X - mu) / sd, nan=0.0)
                D, y, sw = make_rows(Z, ia, ib, tr, hw)
                b = fit_pairwise(D, y, sw, lam)
                Dt, yt, swt = make_rows(Z, ia, ib, te, hw)
                lls.append(float(swt @ np.logaddexp(0.0, -yt * (Dt @ b)) / swt.sum()))
            if lls and float(np.mean(lls)) < best_ll:
                best_ll, best = float(np.mean(lls)), lam
        lam_for[p] = best
    print(f"[a7] lambda per fold: {lam_for}", flush=True)

    tie_partner = {j: ("roboreward_8b" if j == "roboreward_4b" else "roboreward_4b")
                   for j in JUDGES}

    def one_draw(sel: np.ndarray) -> dict:
        h = bt_from_pref(human_pref, pa, pb, sel)
        h_top = int(np.argmax(h))
        out: dict = {"human_top1": h_top}
        for j in JUDGES:
            th = bt_from_pref(judge_pref[j], pa, pb, sel)
            out[f"tau::{j}"] = float(C.tau_rows(h, th)[0])
            out[f"top1::{j}"] = int(np.argmax(th))
            # tie-break variant: a session tied under j is decided by a named judge
            k = tie_partner[j]
            merged = np.where(judge_pref[j] == 0.0, judge_pref[k], judge_pref[j])
            merged = np.where(np.isnan(judge_pref[j]), np.nan, merged)
            tb = bt_from_pref(merged, pa, pb, sel)
            out[f"tau::tiebreak/{j}+{k}"] = float(C.tau_rows(h, tb)[0])
            out[f"top1::tiebreak/{j}+{k}"] = int(np.argmax(tb))
        for tag, warm in (("stacked", warm_stack), ("floor", warm_floor)):
            taus, tops = [], []
            for p in folds:
                sel_tr = sel[in_train[p][sel]]
                if sel_tr.size < 50:
                    taus.append(np.nan)
                    tops.append(-1)
                    continue
                Z = ZS[tag][p]
                D, y, sw = make_rows(Z, ia, ib, sel_tr, hw)
                b = fit_pairwise(D, y, sw, lam_for[p], init=warm[p])
                s = Z @ b
                th = bt_from_pref(pref_from_scores(s, ia, ib), pa, pb, sel)
                taus.append(float(C.tau_rows(h, th)[0]))
                tops.append(int(np.argmax(th)))
            out[f"tau::{tag}"] = float(np.nanmean(taus))
            out[f"top1flip::{tag}"] = float(np.mean([t != h_top for t in tops if t >= 0]))
            out[f"taus::{tag}"] = taus
        return out

    # Standardisation is fixed to the training fold's own episodes, not recomputed
    # per bootstrap draw: "training folds only" is what the deviation requires, and
    # the fold mean cancels inside a within-session difference anyway, so only the
    # per-feature scale survives.  Precomputing it also takes the cost out of the
    # inner loop.
    ZS = {"stacked": {}, "floor": {}}
    warm_stack, warm_floor = {}, {}
    point_betas = {}
    for tag, M, warm in (("stacked", X, warm_stack), ("floor", F, warm_floor)):
        for p in folds:
            mu, sd = standardise(M, train_eps[p])
            ZS[tag][p] = np.nan_to_num((M - mu) / sd, nan=0.0)
            D, y, sw = make_rows(ZS[tag][p], ia, ib, train_sess[p], hw)
            warm[p] = fit_pairwise(D, y, sw, lam_for[p])
            point_betas[f"{tag}/{C.POLICIES[p]}"] = warm[p].tolist()

    point = one_draw(np.arange(n_sess))
    print(f"[a7] point: stacked {point['tau::stacked']:+.3f}  "
          f"floor {point['tau::floor']:+.3f}  "
          + "  ".join(f"{j} {point[f'tau::{j}']:+.3f}" for j in JUDGES), flush=True)

    best_judge = max(JUDGES, key=lambda j: point[f"tau::{j}"])
    print(f"[a7] best single judge: {best_judge} "
          f"{point[f'tau::{best_judge}']:+.3f}", flush=True)

    rng = np.random.default_rng(C.SEED)
    keys = [k for k in point if k.startswith(("tau::", "top1flip::"))]
    acc = {k: np.full(N_DRAWS, np.nan) for k in keys}
    t1 = time.time()
    for d in range(N_DRAWS):
        r = one_draw(rng.integers(0, n_sess, size=n_sess))
        for k in keys:
            acc[k][d] = r[k]
        if (d + 1) % 500 == 0:
            print(f"[a7] draw {d + 1}/{N_DRAWS} "
                  f"({(time.time() - t1) / (d + 1) * (N_DRAWS - d - 1) / 60:.0f} min left)",
                  flush=True)

    write(point, acc, best_judge, names, fnames, zero_cols, lam_for, point_betas,
          n_sess)
    print(f"[a7] done in {time.time() - t0:.0f}s")


def write(point, acc, best_judge, names, fnames, zero_cols, lam_for, betas, n_sess):
    d_key = f"tau::{best_judge}"
    payload, rows = {}, []
    for label in ["stacked", "floor"] + JUDGES + \
                 [k[5:] for k in point if k.startswith("tau::tiebreak/")]:
        k = f"tau::{label}"
        lo, hi = C.percentile_ci(acc[k])
        delta = acc[k] - acc[d_key]
        dlo, dhi = C.percentile_ci(delta)
        rows.append([label, C.fmt(point[k]), f"[{C.fmt(lo)}, {C.fmt(hi)}]",
                     C.fmt(point[k] - point[d_key]), f"[{C.fmt(dlo)}, {C.fmt(dhi)}]",
                     "excludes 0" if (dlo > 0 or dhi < 0) else "includes 0"])
        payload[label] = {"tau": point[k], "ci": [lo, hi],
                          "delta_vs_best_single_judge": point[k] - point[d_key],
                          "delta_ci": [dlo, dhi],
                          "delta_excludes_zero": bool(dlo > 0 or dhi < 0)}

    st_flip = point["top1flip::stacked"]
    judge_flip = {j: float(point[f"top1::{j}"] != point["human_top1"]) for j in JUDGES}
    gain = payload["stacked"]["delta_excludes_zero"] and \
        payload["stacked"]["delta_vs_best_single_judge"] > 0 and \
        st_flip <= judge_flip[best_judge]

    md = ["# A7 — the Deviation 3 method arm", "",
          f"**Verdict: {'GAIN' if gain else 'NULL'}.** The decision rule was fixed "
          "before the run: a gain only if the paired interval of "
          "(stacked tau − best single-judge tau) excludes zero AND the top-1 flip rate "
          "does not rise.", "",
          f"Best single judge on this session set: `{best_judge}`, "
          f"tau {C.fmt(point[d_key])}.", "",
          C.md_table(["scorer", "mean held-out tau", "95% CI",
                      "delta vs best single judge", "95% CI of the delta", "verdict"],
                     rows), "",
          "## What was fitted", "",
          f"* **Stacked re-scoring**: {len(names)} parameters, one per feature, no "
          "intercept (an intercept cancels in a within-session difference). Features: "
          + ", ".join(f"`{n}`" for n in names) + ".",
          f"* **Floor-only control**: {len(fnames)} parameters, from exactly the "
          "features the method forbids: " + ", ".join(f"`{n}`" for n in fnames) + ".",
          f"* Ridge strength chosen per outer fold by nested leave-one-policy-out "
          f"inside the training fold, over {LAMBDA_GRID}: " +
          ", ".join(f"{C.POLICIES[p]} -> {lam_for[p]:g}" for p in sorted(lam_for)) + ".",
          "* Feature standardisation uses the training fold's episodes only.", "",
          "## Two structural facts a reader needs", "",
          "**A monotone re-scoring of one scalar cannot move tau.** That is the whole "
          "reason Deviation 3 exists, and `tests/test_review_a7.py` asserts it: the "
          "induced-preference rule compares two episodes inside a session, and any "
          "increasing function of a single score preserves that comparison.", "",
          f"**Most of the floor cancels by construction.** Of the {len(fnames)} "
          f"forbidden features, {len(zero_cols)} contribute exactly zero to every "
          "session difference — " + ", ".join(f"`{c}`" for c in zero_cols) +
          " — because both policies in a RoboArena session share the instruction. "
          "The floor-only stacker is therefore a duration-only stacker in effect, "
          "which is the same structural fact section 6b of the campaign manifest "
          "found for the blind arm.", "",
          "## Tie-breaking, reported beside the method and never instead of it", "",
          "A session tied under judge J is decided by a named second judge: "
          "RoboReward-4B, except for RoboReward-4B itself, which is broken by "
          "RoboReward-8B. The naming rule is the campaign table's best single judge, "
          "stated here rather than chosen after seeing the result.", "",
          "## Top-1 flip rate", "",
          C.md_table(["scorer", "top-1 differs from the human top-1"],
                     [["stacked (mean over folds)", f"{st_flip:.3f}"],
                      ["floor-only (mean over folds)", f"{point['top1flip::floor']:.3f}"]]
                     + [[j, f"{judge_flip[j]:.0f}"] for j in JUDGES]), "",
          "## Limits", "",
          "The bootstrap resamples sessions and refits the stacker inside every draw, "
          "so the interval carries the estimation uncertainty of the weights as well as "
          "the sampling uncertainty of the sessions. The ridge strength is chosen once "
          "on the full training folds and held fixed across draws; re-selecting it "
          "inside every draw would multiply the cost by the grid size and cannot move a "
          "null into a gain.", "",
          "Cosmos-Reason2's eight unscored sessions are imputed to the training-fold "
          "mean for the stacker, so the stacker runs on all "
          f"{n_sess} sessions while Cosmos's own row runs on the sessions it scored."]
    C.write_outputs("a7", markdown="\n".join(md),
                    payload={"verdict": "GAIN" if gain else "NULL",
                             "best_single_judge": best_judge,
                             "n_parameters_stacked": len(names),
                             "n_parameters_floor": len(fnames),
                             "features_allowed": names, "features_floor": fnames,
                             "floor_features_that_cancel": zero_cols,
                             "lambda_per_fold": {C.POLICIES[p]: lam_for[p]
                                                 for p in lam_for},
                             "betas": betas, "rows": payload,
                             "top1_flip_stacked": st_flip,
                             "top1_flip_floor": point["top1flip::floor"],
                             "top1_flip_judges": judge_flip,
                             "per_fold_tau_stacked": point["taus::stacked"],
                             "per_fold_tau_floor": point["taus::floor"]},
                    inputs=[C.SESSIONS_PARQUET],
                    config={"lambda_grid": LAMBDA_GRID,
                            "folds": "leave-one-policy-out over the frozen 7",
                            "decision_rule": "interval of (stacked - best single) "
                                             "excludes zero AND top-1 flip does not rise"},
                    row_counts={"sessions": n_sess, "folds": C.N_POLICIES})


if __name__ == "__main__":
    main()
