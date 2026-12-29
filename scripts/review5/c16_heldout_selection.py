"""C16 — held-out policy selection: pick on some sessions, score on others (review 5).

    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c16_heldout_selection.py [--splits 50]

Reviewer request: select policies with one subset of sessions, measure their
preference regret on a disjoint subset, and vary the number of selection
sessions.  Cohort, arms, induced preferences and the Bradley-Terry objective are
c1's (imported): the matched cohort (sessions every non-clean arm scored), the
seven policies, ridge 1e-6, seed 20260802.  Fits use `fastbt.bt_batch`, which
solves the same penalised objective as `rankmod.bt_log_strengths` in batches;
`check_fits` asserts the two agree on this script's own subsets.

Each split: half of the sessions of every policy pair go to the evaluation half
(odd leftovers split evenly at random), the human Bradley-Terry fit on that half
gives log-strengths h.  From the other half a nested random subset of m sessions
is drawn; each selector picks a policy from it.  Held-out regret = max(h) - h[pick].
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review3"))
sys.path.insert(0, str(REPO / "scripts" / "review5"))

import c1_selection as C1                     # noqa: E402
from c1_selection import A3, C, K, rankmod    # noqa: E402
from robojudge import io as rjio              # noqa: E402
import fastbt                                 # noqa: E402

OUT = REPO / "runs/review5-2026-09-24/c16"
M_SIZES = [50, 100, 200, 400, 800, None]      # None = the whole selection half
VIDEO = ["roboreward_4b/video", "roboreward_8b/video", "cosmos_reason2_8b/video",
         "qwen25vl_7b/video", "internvl3_8b/video", "siglip2_b16/video",
         "qwen25vl_72b/video", "llmv_qwen35_9b/video"]
HUMAN_PREF = "human preferences (same budget)"
HUMAN_PROG = "HUMAN partial_success"
RANDOM = "uniform random"
BASELINE = "pi0_droid (fixed baseline choice, not a predeclared incumbent)"
BASE_POLICY = "pi0_droid"
TIE_EPS = 1e-9


def load():
    st = C.load_sessions()
    scores = C1.load_scores()
    matched, _ = C1.matched_sessions(st, scores)
    mt = A3.subset(st, matched)
    human = mt.human()
    cmps = {HUMAN_PREF: rankmod.build_comparisons(human.policy_a, human.policy_b,
                                                  human.preference, C.POLICIES)}
    for l in VIDEO + [HUMAN_PROG]:
        ind = C.arm_preferences(scores[l], mt)
        assert ind.session_ids == human.session_ids, f"{l} not aligned with the cohort"
        cmps[l] = rankmod.build_comparisons(ind.policy_a, ind.policy_b, ind.preference,
                                            C.POLICIES)
    pair = [tuple(sorted((a, b))) for a, b in zip(human.policy_a, human.policy_b)]
    return human, cmps, pair


def make_splits(pair, R, rng):
    """(R, n) bool eval mask and (R, n_pool) pool positions in random order."""
    n = len(pair)
    strata: dict = {}
    for i, p in enumerate(pair):
        strata.setdefault(p, []).append(i)
    strata = [np.asarray(v) for _, v in sorted(strata.items())]
    odd = [j for j, v in enumerate(strata) if v.size % 2]
    ev = np.zeros((R, n), dtype=bool)
    for r in range(R):
        extra = set(rng.permutation(odd)[: len(odd) // 2].tolist())
        for j, v in enumerate(strata):
            k = v.size // 2 + (j in extra)
            ev[r, rng.permutation(v)[:k]] = True
    n_pool = n - int(ev[0].sum())
    assert (ev.sum(1) == n - n_pool).all()
    pool = np.stack([rng.permutation(np.flatnonzero(~ev[r])) for r in range(R)])
    return ev, pool


def fit_mask(M, mask):
    """BT log-strengths for each row of a (R, n) 0/1 session mask."""
    k = C.N_POLICIES
    return fastbt.bt_batch((mask.astype(np.float64) @ M).reshape(-1, k, k))


def pick(th, rng):
    """argmax per row; exact ties (within TIE_EPS) broken uniformly at random."""
    cand = th >= th.max(1, keepdims=True) - TIE_EPS
    return (rng.random(th.shape) * cand).argmax(1), cand.sum(1) > 1


def check_fits(cmps, ev, pool, n_check=20):
    """fastbt equals rankmod's L-BFGS fit on this script's own subsets."""
    worst, same, total = 0.0, 0, 0
    for l in (HUMAN_PREF, VIDEO[0], HUMAN_PROG):
        cmp, M = cmps[l], fastbt.cmp_incidence(cmps[l])
        for m in (50, None):
            sel = pool[:n_check, :m]
            mask = np.zeros((n_check, cmp.n_sessions), dtype=bool)
            np.put_along_axis(mask, sel, True, 1)
            if l == HUMAN_PREF and m is None:
                mask = ev[:n_check]
            fast = fit_mask(M, mask)
            ref = np.stack([rankmod.bt_log_strengths(rankmod.win_matrix(cmp, np.flatnonzero(r)),
                                                     ridge=C.RIDGE) for r in mask])
            worst = max(worst, float(np.abs(fast - ref).max()))
            same += int((fast.argmax(1) == ref.argmax(1)).sum())
            total += n_check
    assert worst < 1e-3 and same == total, (worst, same, total)
    return {"max_abs_theta_diff": worst, "argmax_equal": same, "fits_compared": total}


def summarize(reg, hit):
    lo, hi = C.percentile_ci(reg)
    return {"mean": float(reg.mean()), "lo": lo, "hi": hi, "median": float(np.median(reg)),
            "p_pick_is_heldout_winner": float(hit.mean())}


def run(R: int) -> dict:
    t0 = time.time()
    human, cmps, pair = load()
    n = len(pair)
    ss = np.random.SeedSequence(C.SEED).spawn(2)
    rng_split, rng_pick = np.random.default_rng(ss[0]), np.random.default_rng(ss[1])
    ev, pool = make_splits(pair, R, rng_split)
    n_pool = pool.shape[1]
    check = check_fits(cmps, ev, pool)
    print(f"[c16] n={n} pool={n_pool} fit check {check} {time.time() - t0:.0f}s", flush=True)

    Ms = {l: fastbt.cmp_incidence(c) for l, c in cmps.items()}
    h = fit_mask(Ms[HUMAN_PREF], ev)
    hbest = h.max(1)
    winner = h.argmax(1)
    rr = np.arange(R)
    reg = lambda p: hbest - h[rr, p]            # noqa: E731

    base = C.POLICIES.index(BASE_POLICY)
    res: dict = {}
    for m in M_SIZES:
        mk = "all" if m is None else str(m)
        mask = np.zeros((R, n), dtype=bool)
        np.put_along_axis(mask, pool[:, :m], True, 1)
        for l in VIDEO + [HUMAN_PREF, HUMAN_PROG]:
            p, tie = pick(fit_mask(Ms[l], mask), rng_pick)
            res.setdefault(l, {})[mk] = dict(summarize(reg(p), p == winner),
                                             p_tie_broken=float(tie.mean()),
                                             pick_counts=np.bincount(p, minlength=C.N_POLICIES).tolist())
        p = rng_pick.integers(0, C.N_POLICIES, size=R)
        res.setdefault(RANDOM, {})[mk] = summarize(reg(p), p == winner)
        p = np.full(R, base)
        res.setdefault(BASELINE, {})[mk] = summarize(reg(p), p == winner)
        print(f"[c16] m={mk} done {time.time() - t0:.0f}s", flush=True)

    full = rankmod.bt_log_strengths(rankmod.win_matrix(cmps[HUMAN_PREF]), ridge=C.RIDGE)
    wc = np.bincount(winner, minlength=C.N_POLICIES)
    return {"n_sessions": n, "n_eval": n - n_pool, "n_pool": n_pool, "n_splits": R,
            "m_sizes": [n_pool if m is None else m for m in M_SIZES],
            "seed": C.SEED, "ridge": C.RIDGE, "policies": C.POLICIES,
            "fit_check": check,
            "full_cohort_human_top1": C.POLICIES[int(full.argmax())],
            "heldout_winner_share": {C.POLICIES[i]: float(wc[i] / R) for i in range(C.N_POLICIES)},
            "p_heldout_winner_is_pi0_fast_droid": float((winner == C.POLICIES.index("pi0_fast_droid")).mean()),
            "heldout_top_gap_mean": float(np.mean(np.sort(h, 1)[:, -1] - np.sort(h, 1)[:, -2])),
            "selectors": res, "seconds": time.time() - t0}


def render(res: dict, d: Path) -> None:
    f3 = lambda x: C.fmt(x, sign=False)   # noqa: E731
    mk = ["50", "100", "200", "400", "800", "all"]
    ms = res["m_sizes"]
    sels = list(res["selectors"])
    reg_rows = [[s.split("/")[0]] + [f"{f3(res['selectors'][s][k]['mean'])} "
                                     f"{K.rate_ci(res['selectors'][s][k]['lo'], res['selectors'][s][k]['hi'])}"
                                     for k in mk] for s in sels]
    hit_rows = [[s.split("/")[0]] + [f3(res["selectors"][s][k]["p_pick_is_heldout_winner"]) for k in mk]
                for s in sels]
    tie_rows = [[s.split("/")[0]] + [f3(res["selectors"][s][k]["p_tie_broken"]) for k in mk]
                for s in sels if "p_tie_broken" in res["selectors"][s]["all"]]
    hdr = ["selector"] + [f"m={m}" for m in ms]
    max_tie = max((v.get("p_tie_broken", 0.0) for s in sels for v in res["selectors"][s].values()))
    ws = ", ".join(f"{p} {v:.3f}" for p, v in sorted(res["heldout_winner_share"].items(),
                                                     key=lambda kv: -kv[1]) if v > 0)
    fc = res["fit_check"]
    lines = [
        "# C16 — held-out selection: pick on some sessions, score on others", "",
        f"Matched cohort: {res['n_sessions']:,} sessions, seven policies. "
        f"{res['n_splits']:,} random splits, seed {res['seed']}.", "",
        "## How it works", "",
        f"- Each split puts half of the sessions of every policy pair into an **evaluation half** "
        f"({res['n_eval']:,} sessions). The rest ({res['n_pool']:,} sessions) is the **selection half**.",
        "- A Bradley-Terry fit (a model that gives each policy one strength number from "
        "pairwise wins) on the human preferences of the evaluation half gives the held-out "
        "log-strengths h.",
        "- Each selector sees only m sessions drawn at random from the selection half. "
        "The m subsets are nested inside each split (the 50 are part of the 100, and so on).",
        "- An evaluator selector fits Bradley-Terry to its own induced preferences on the m "
        "sessions and picks the strongest policy. The human-preference selector does the same "
        "with the human labels. `HUMAN partial_success` uses the raters' progress scores.",
        "- **Held-out regret** = max(h) - h[pick]. It is 0 when the pick is the held-out winner.",
        "- Intervals are 2.5th-97.5th percentiles over splits.",
        f"- `{BASELINE.split(' (')[0]}` is a fixed baseline choice (the base pi0 model), "
        "**not a predeclared incumbent**: RoboArena declares none.", "",
        "## Held-out reference", "",
        f"- Full-cohort human top-1: `{res['full_cohort_human_top1']}`.",
        f"- **Held-out winner is pi0_fast_droid in {res['p_heldout_winner_is_pi0_fast_droid']:.3f} "
        f"of splits.** Winner shares: {ws}.",
        f"- Mean held-out gap between the top two policies: {res['heldout_top_gap_mean']:.3f}.", "",
        "## Mean held-out regret [95% interval over splits]", "",
        C.md_table(hdr, reg_rows), "",
        "## P(pick = held-out winner)", "",
        C.md_table(hdr, hit_rows), "",
        *(["## Share of splits where the selector's top two tied exactly (broken at random)", "",
           C.md_table(hdr, tie_rows), ""] if max_tie > 0 else
          ["Exact ties for a selector's top pick (broken at random if present): none in any split.", ""]),
        f"Fit check: batched fits vs `rankmod.bt_log_strengths` on {fc['fits_compared']} of "
        f"this script's own subsets, max |theta diff| {fc['max_abs_theta_diff']:.1e}, "
        f"argmax equal {fc['argmax_equal']}/{fc['fits_compared']}.", ""]
    (d / "c16.md").write_text("\n".join(lines) + "\n")
    with open(d / "c16_regret.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["selector", "m", "mean", "lo", "hi"])
        for s in sels:
            for k, m in zip(mk, ms):
                v = res["selectors"][s][k]
                w.writerow([s, m, f"{v['mean']:.6f}", f"{v['lo']:.6f}", f"{v['hi']:.6f}"])
    rjio.write_manifest(d, inputs=[rjio.file_input(p) for p in
                                   (d / "c16.json", d / "c16_regret.csv",
                                    C.SESSIONS_PARQUET, K.EPISODE_INDEX, C.CLEAN_IDS)],
                        config={"analysis": "c16", "seed": res["seed"], "ridge": res["ridge"],
                                "n_splits": res["n_splits"], "m_sizes": res["m_sizes"],
                                "selectors": sels, "tie_eps": TIE_EPS,
                                "split": "stratified by unordered policy pair; odd leftovers split evenly at random",
                                "selection_subset": "nested simple random subsets of the selection half"},
                        row_counts={"sessions": res["n_sessions"], "eval": res["n_eval"],
                                    "pool": res["n_pool"]})
    print((d / "c16.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=2000)
    a = ap.parse_args()
    d = OUT if a.splits == 2000 else OUT / "_smoke"
    d.mkdir(parents=True, exist_ok=True)
    res = run(a.splits)
    (d / "c16.json").write_text(json.dumps(res, indent=1, default=C._jsonable))
    render(res, d)
    print(f"[c16] {res['seconds']:.0f}s -> {d}")


if __name__ == "__main__":
    main()
