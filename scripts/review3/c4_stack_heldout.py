"""C4 — a genuinely held-out statistic for the A7 stacked re-scoring arm.

    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review3/c4_stack_heldout.py [--draws N] [--procs 4]

The A7 "held-out tau" is the mean over 7 leave-one-policy-out folds of the tau
over ALL 21 policy pairs.  In fold p the stacker is trained on the human labels
of every session between the other six policies, so 15 of the 21 pairs in each
fold are ordered by a model that saw those very sessions' labels.

This script keeps A7 exactly (it imports every helper from review_a7.py and
re-runs the same setup and the same bootstrap stream) and adds one statistic:

    heldout_pair_tau — in fold p keep only the 6 pairs (p, q).  Score +1 if the
    stacked BT and the human BT order p and q the same way, -1 if opposite, 0 if
    either side ties.  Pool over the 7 folds: 42 pair evaluations, each unordered
    pair counted twice (once from each end), mean in [-1, 1].

For a single judge nothing is fitted, so its value is its ordinary 21-pair
concordance counted twice.  The published A7 point and CI are reproduced and
asserted before anything new is reported (full run only).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review_a7 as A7  # noqa: E402
from robojudge import io as rjio  # noqa: E402
from robojudge.review import core as C  # noqa: E402

OUT = C.REPO / "runs/review3-2026-09-22/c4"
A7_JSON = C.REPO / "runs/review/20260901/a7/a7.json"
REF = "roboreward_4b"          # the A7 best single judge
ARMS = ["stacked", "floor"] + A7.JUDGES

CTX: dict = {}


def setup() -> None:
    """Everything A7.main() computes before its bootstrap loop, verbatim."""
    st = C.load_sessions()
    n_sess = len(st.rows)
    X, names, F, fnames, ep_ids = A7.build_features(st)
    pos = {e: i for i, e in enumerate(ep_ids)}
    ia = np.array([pos[f"{s}:A"] for s in st.session_ids])
    ib = np.array([pos[f"{s}:B"] for s in st.session_ids])
    pa = np.array([C.POLICIES.index(a) for _, a, _, _ in st.rows])
    pb = np.array([C.POLICIES.index(b) for _, _, b, _ in st.rows])
    hw = np.array([A7.W[p] for _, _, _, p in st.rows])
    human_pref = np.where(hw == 1.0, 1.0, np.where(hw == 0.0, -1.0, 0.0))
    judge_pref = {j: A7.pref_from_scores(X[:, names.index(f"{j}.video")], ia, ib)
                  for j in A7.JUDGES}
    folds = list(range(C.N_POLICIES))
    in_train = {p: (pa != p) & (pb != p) for p in folds}
    train_sess = {p: np.flatnonzero(in_train[p]) for p in folds}
    train_eps = {p: np.union1d(ia[train_sess[p]], ib[train_sess[p]]) for p in folds}

    # ridge strength: nested leave-one-policy-out, copied from A7.main()
    lam_for = {}
    for p in folds:
        best, best_ll = A7.LAMBDA_GRID[0], np.inf
        for lam in A7.LAMBDA_GRID:
            lls = []
            for q in (q for q in folds if q != p):
                tr = np.flatnonzero((pa != p) & (pb != p) & (pa != q) & (pb != q))
                te = np.flatnonzero((pa != p) & (pb != p) & ((pa == q) | (pb == q)))
                if tr.size == 0 or te.size == 0:
                    continue
                mu, sd = A7.standardise(X, np.union1d(ia[tr], ib[tr]))
                Z = np.nan_to_num((X - mu) / sd, nan=0.0)
                D, y, sw = A7.make_rows(Z, ia, ib, tr, hw)
                b = A7.fit_pairwise(D, y, sw, lam)
                Dt, yt, swt = A7.make_rows(Z, ia, ib, te, hw)
                lls.append(float(swt @ np.logaddexp(0.0, -yt * (Dt @ b)) / swt.sum()))
            if lls and float(np.mean(lls)) < best_ll:
                best_ll, best = float(np.mean(lls)), lam
        lam_for[p] = best

    ZS, warm = {"stacked": {}, "floor": {}}, {"stacked": {}, "floor": {}}
    for tag, M in (("stacked", X), ("floor", F)):
        for p in folds:
            mu, sd = A7.standardise(M, train_eps[p])
            ZS[tag][p] = np.nan_to_num((M - mu) / sd, nan=0.0)
            D, y, sw = A7.make_rows(ZS[tag][p], ia, ib, train_sess[p], hw)
            warm[tag][p] = A7.fit_pairwise(D, y, sw, lam_for[p])
    CTX.update(n_sess=n_sess, ia=ia, ib=ib, pa=pa, pb=pb, hw=hw,
               human_pref=human_pref, judge_pref=judge_pref, folds=folds,
               in_train=in_train, lam_for=lam_for, ZS=ZS, warm=warm)


def pair_concordance(h: np.ndarray, th: np.ndarray, p: int) -> list[float]:
    """+1/-1/0 for each of the 6 pairs (p, q), q != p."""
    return [float(np.sign(h[p] - h[q]) * np.sign(th[p] - th[q]))
            for q in range(C.N_POLICIES) if q != p]


def one_draw(sel: np.ndarray) -> dict:
    """A7.one_draw for the stacked/floor/single-judge arms, plus the held-out pairs."""
    c = CTX
    h = A7.bt_from_pref(c["human_pref"], c["pa"], c["pb"], sel)
    h_top = int(np.argmax(h))
    out: dict = {"human_top1": h_top}
    for j in A7.JUDGES:
        th = A7.bt_from_pref(c["judge_pref"][j], c["pa"], c["pb"], sel)
        out[f"tau::{j}"] = float(C.tau_rows(h, th)[0])
        conc = [v for p in c["folds"] for v in pair_concordance(h, th, p)]
        out[f"hp::{j}"] = float(np.mean(conc))
    for tag in ("stacked", "floor"):
        taus, tops, conc = [], [], []
        for p in c["folds"]:
            sel_tr = sel[c["in_train"][p][sel]]
            if sel_tr.size < 50:
                taus.append(np.nan)
                tops.append(-1)
                continue
            Z = c["ZS"][tag][p]
            D, y, sw = A7.make_rows(Z, c["ia"], c["ib"], sel_tr, c["hw"])
            b = A7.fit_pairwise(D, y, sw, c["lam_for"][p], init=c["warm"][tag][p])
            th = A7.bt_from_pref(A7.pref_from_scores(Z @ b, c["ia"], c["ib"]),
                                 c["pa"], c["pb"], sel)
            taus.append(float(C.tau_rows(h, th)[0]))
            tops.append(int(np.argmax(th)))
            conc += pair_concordance(h, th, p)
        out[f"tau::{tag}"] = float(np.nanmean(taus))
        out[f"hp::{tag}"] = float(np.mean(conc)) if conc else np.nan
        out[f"tops::{tag}"] = tops
        out[f"taus::{tag}"] = taus
    return out


KEYS = [f"{s}::{a}" for s in ("tau", "hp") for a in ARMS]


def worker(args: tuple[int, int, int]) -> dict[str, np.ndarray]:
    """Draws d with d % procs == w, from the ONE registered resample stream."""
    w, procs, n_draws = args
    rng = np.random.default_rng(C.SEED)
    acc = {k: np.full(n_draws, np.nan) for k in KEYS}
    t0 = time.time()
    for d in range(n_draws):
        sel = rng.integers(0, CTX["n_sess"], size=CTX["n_sess"])  # advance for every d
        if d % procs != w:
            continue
        r = one_draw(sel)
        for k in KEYS:
            acc[k][d] = r[k]
        if w == 0 and (d // procs + 1) % 250 == 0:
            left = (time.time() - t0) / (d + 1) * (n_draws - d - 1) / 60
            print(f"[c4] draw {d + 1}/{n_draws} (~{left:.0f} min left)", flush=True)
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=C.N_BOOTSTRAP)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    full = args.draws == C.N_BOOTSTRAP
    t0 = time.time()
    setup()
    print(f"[c4] setup {time.time() - t0:.0f}s; lambda {CTX['lam_for']}", flush=True)

    a7 = json.loads(A7_JSON.read_text())
    point = one_draw(np.arange(CTX["n_sess"]))
    # reproduction 1: the published points
    assert abs(point["tau::stacked"] - a7["rows"]["stacked"]["tau"]) < 1e-12
    assert abs(point["tau::floor"] - a7["rows"]["floor"]["tau"]) < 1e-12
    for j in A7.JUDGES:
        assert abs(point[f"tau::{j}"] - a7["rows"][j]["tau"]) < 1e-12, j
    assert point["taus::stacked"] == a7["per_fold_tau_stacked"]
    flip_pub = a7["top1_flip_stacked"]
    flip = float(np.mean([t != point["human_top1"] for t in point["tops::stacked"]]))
    assert abs(flip - flip_pub) < 1e-12
    print(f"[c4] point reproduced: stacked {point['tau::stacked']:+.3f}; "
          f"held-out pairs stacked {point['hp::stacked']:+.3f}", flush=True)

    with mp.get_context("fork").Pool(args.procs) as pool:
        parts = pool.map(worker, [(w, args.procs, args.draws) for w in range(args.procs)])
    # draw d belongs to worker d % procs; take each draw from its owner
    owner = np.arange(args.draws) % args.procs
    acc = {k: np.choose(owner, [p_[k] for p_ in parts]) for k in KEYS}
    print(f"[c4] bootstrap done in {time.time() - t0:.0f}s", flush=True)

    ci = {k: C.percentile_ci(acc[k]) for k in KEYS}
    dci = {k: C.percentile_ci(acc[k] - acc[f"{k.split('::')[0]}::{REF}"]) for k in KEYS}
    # reproduction 2: the published CI and paired delta CI (full run only)
    if full:
        assert np.allclose(ci["tau::stacked"], a7["rows"]["stacked"]["ci"], atol=1e-12), ci["tau::stacked"]
        assert np.allclose(dci["tau::stacked"], a7["rows"]["stacked"]["delta_ci"], atol=1e-12), dci["tau::stacked"]
        for j in A7.JUDGES:
            assert np.allclose(ci[f"tau::{j}"], a7["rows"][j]["ci"], atol=1e-12), j
        print("[c4] published CI and delta CI reproduced exactly", flush=True)

    write(point, acc, ci, dci, full, args, time.time() - t0)


def write(point, acc, ci, dci, full, args, secs) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ht = point["human_top1"]
    rows, payload = [], {}
    for a in ARMS:
        hk, tk = f"hp::{a}", f"tau::{a}"
        d_pt = point[hk] - point[f"hp::{REF}"]
        excl = dci[hk][0] > 0 or dci[hk][1] < 0
        payload[a] = {
            "heldout_pair_tau": point[hk], "heldout_pair_tau_ci": list(ci[hk]),
            "delta_vs_roboreward_4b": d_pt, "delta_ci": list(dci[hk]),
            "delta_excludes_zero": bool(excl) if a != REF else False,
            "a7_tau_all_pairs": point[tk], "a7_tau_ci": list(ci[tk]),
            "a7_delta_ci": list(dci[tk])}
        rows.append([a, C.fmt(point[hk]), f"[{C.fmt(ci[hk][0])}, {C.fmt(ci[hk][1])}]",
                     C.fmt(d_pt), f"[{C.fmt(dci[hk][0])}, {C.fmt(dci[hk][1])}]",
                     "—" if a == REF else ("excludes 0" if excl else "includes 0"),
                     C.fmt(point[tk])])
    folds = [{"held_out_policy": C.POLICIES[p],
              "stacked_top1": C.POLICIES[t] if t >= 0 else None,
              "equals_human_top1": bool(t == ht),
              "a7_fold_tau_all_pairs": point["taus::stacked"][p],
              "heldout_pairs_concordant_of_6": None}
             for p, t in enumerate(point["tops::stacked"])]
    # per-fold held-out concordance, recomputed at the point for the table
    h = A7.bt_from_pref(CTX["human_pref"], CTX["pa"], CTX["pb"])
    for p in CTX["folds"]:
        Z = CTX["ZS"]["stacked"][p]
        b = CTX["warm"]["stacked"][p]
        th = A7.bt_from_pref(A7.pref_from_scores(Z @ b, CTX["ia"], CTX["ib"]),
                             CTX["pa"], CTX["pb"])
        c6 = pair_concordance(h, th, p)
        folds[p]["heldout_pairs_concordant_of_6"] = int(sum(v > 0 for v in c6))
        folds[p]["heldout_pair_tau_fold"] = float(np.mean(c6))
    n_flip = sum(not f["equals_human_top1"] for f in folds)
    judge_top = {j: C.POLICIES[int(np.argmax(A7.bt_from_pref(
        CTX["judge_pref"][j], CTX["pa"], CTX["pb"])))] for j in A7.JUDGES}

    s = payload["stacked"]
    gain = s["delta_excludes_zero"] and s["delta_vs_roboreward_4b"] > 0 and \
        n_flip / 7 <= float(judge_top[REF] != C.POLICIES[ht])
    verdict = "GAIN" if gain else "NULL"

    md = [
        "# C4 — a genuinely held-out statistic for the stacked re-scoring (A7)", "",
        f"**Verdict: {verdict}. The A7 null {'does not change' if not gain else 'CHANGES'}.** "
        f"On only the held-out pairs the stacked arm scores {C.fmt(s['heldout_pair_tau'])} "
        f"[{C.fmt(s['heldout_pair_tau_ci'][0])}, {C.fmt(s['heldout_pair_tau_ci'][1])}]; "
        f"its paired difference from RoboReward-4B is {C.fmt(s['delta_vs_roboreward_4b'])} "
        f"[{C.fmt(s['delta_ci'][0])}, {C.fmt(s['delta_ci'][1])}].", "",
        "## What was wrong with the A7 number", "",
        "A7 reports the mean over 7 leave-one-policy-out folds of tau over all 21 policy "
        "pairs. In fold p the stacker is trained on the human labels of every session "
        "between the other six policies. So 15 of the 21 pairs in each fold are ordered "
        "by a model that saw those sessions' human labels. Only the 6 pairs that "
        "include p are held out.", "",
        "## The held-out statistic", "",
        "In fold p, keep only the 6 pairs (p, q). Score a pair +1 if the stacked "
        "Bradley-Terry (BT) leaderboard and the human BT leaderboard order p and q the "
        "same way, -1 if they order them oppositely, and 0 if either side ties. Pool "
        "the 7 folds: 42 pair evaluations, each unordered pair counted twice (once from "
        "each end). `heldout_pair_tau` is their mean, in [-1, 1]. A single judge fits "
        "nothing, so its value equals its ordinary 21-pair concordance (its tau). The "
        "floor-only control is refitted per fold like the stacker.", "",
        f"Interval: the registered paired session bootstrap, {args.draws:,} draws, seed "
        f"{C.SEED}, the same resample stream as A7. The stacker and floor are refitted "
        "inside every draw. The difference is paired: arm minus RoboReward-4B in the "
        "same draw.", "",
        C.md_table(["arm", "heldout_pair_tau", "95% CI", "Δ vs RoboReward-4B",
                    "95% CI of Δ", "Δ interval", "A7 all-pairs tau (leaky, for reference)"],
                   rows), "",
        "**Residual limit.** The BT leaderboard in fold p is still fitted on all sessions "
        "of the draw. The 6 held-out pairs are scored by a model that never saw policy "
        "p's sessions, but the strengths of the other policies come from sessions whose "
        "labels the model did see. This leak is indirect; the 15 directly leaked pairs "
        "are gone.", "",
        "## Top-1 per fold (point estimate, all sessions)", "",
        f"Human top-1: `{C.POLICIES[ht]}`.", "",
        C.md_table(["held-out policy", "stacked top-1", "equals human top-1",
                    "held-out pairs concordant (of 6)", "A7 fold tau (all 21 pairs)"],
                   [[f["held_out_policy"], f["stacked_top1"],
                     "yes" if f["equals_human_top1"] else "NO",
                     f["heldout_pairs_concordant_of_6"], C.fmt(f["a7_fold_tau_all_pairs"])]
                    for f in folds]), "",
        f"**Flip-rate definition.** A7's stacked \"top-1 flip rate\" is the share of the "
        f"7 folds whose stacked leaderboard puts a different policy first than the human "
        f"leaderboard does: here {n_flip} of 7 = {n_flip / 7:.3f}. For a single judge "
        "there is one leaderboard, so its flip value is one 0/1 indicator. RoboReward-4B's "
        f"top-1 is `{judge_top[REF]}` "
        f"({'equal to' if judge_top[REF] == C.POLICIES[ht] else 'different from'} the human "
        "top-1). The two numbers are not the same kind of quantity: a rate over 7 "
        "refits versus one indicator.", "",
        "## Reproduction", "",
        ("The A7 point (+0.741), its CI, the paired Δ vs RoboReward-4B and its CI "
         "(−0.068 [−0.218, +0.408]), every single-judge tau and CI, and the 0.714 flip "
         "rate were recomputed here and asserted equal to `runs/review/20260901/a7/a7.json`."
         if full else f"SMOKE RUN ({args.draws} draws): only the point values were asserted."), "",
        f"Runtime {secs / 60:.1f} min on {args.procs} processes.",
    ]
    (OUT / "c4.md").write_text("\n".join(md) + "\n")
    (OUT / "c4.json").write_text(json.dumps({
        "verdict": verdict, "reference_judge": REF, "n_draws": args.draws,
        "full_reproduction_asserted": full, "arms": payload, "folds": folds,
        "human_top1": C.POLICIES[ht], "stacked_top1_flip_rate": n_flip / 7,
        "judge_top1": judge_top}, indent=2, default=C._jsonable) + "\n")
    rjio.write_manifest(
        OUT, inputs=[rjio.file_input(C.SESSIONS_PARQUET), rjio.file_input(A7_JSON),
                     rjio.file_input(Path(A7.__file__))],
        config={"analysis": "c4_stack_heldout", "seed": C.SEED, "n_bootstrap": args.draws,
                "procs": args.procs, "lambda_per_fold": {C.POLICIES[p]: v for p, v in
                                                        CTX["lam_for"].items()},
                "statistic": "heldout_pair_tau: pooled concordance over the 6 (p,q) "
                             "pairs of each leave-one-policy-out fold"},
        row_counts={"sessions": CTX["n_sess"], "folds": 7, "pair_evaluations": 42})
    print(f"[c4] wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
