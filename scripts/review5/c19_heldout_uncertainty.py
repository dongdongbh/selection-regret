"""C19 — held-out selection on the six competitive policies, with an outer session bootstrap (review 5).

    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c19_heldout_uncertainty.py [--B 200 --R 100 --procs 4]
    ... --smoke    # B=4, R=10, point runs at 200 splits, writes c19/_smoke

Two cohorts, both built from c16's matched cohort and c16's functions (imported):
  seven: c16's 2,498 sessions, seven policies.
  six:   the matched sessions comparing two of the six policies other than
         paligemma_binning_droid; win matrices are c16's with that policy's row
         and column removed (those sessions give it no credit, so this is exact).

Point estimates: c16's procedure at 2,000 splits and c16's seeds.  For seven
policies this must reproduce c16.json exactly (asserted); for six it is new.

Uncertainty: B outer resamples of the cohort's sessions (with replacement,
stratified by unordered policy pair, seeded per draw).  Resampled copies are
distinct sessions (plug-in principle), so two copies of one session can fall on
opposite halves.  Inside each outer draw, R random half splits exactly as c16;
each selector's mean held-out regret over the R splits is one outer value.
Intervals are 2.5th-97.5th percentiles over the B outer values, and paired
differences are taken inside each outer draw (same resample, same splits).
Uniform random uses its exact expected regret per split, max(h) - mean(h),
instead of one random pick; same estimand, no pick noise.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review5"))

import c16_heldout_selection as C16                                   # noqa: E402
from c16_heldout_selection import (C, C1, A3, K, rankmod, fastbt, rjio,   # noqa: E402,F401
                                   VIDEO, HUMAN_PREF, HUMAN_PROG, RANDOM, BASELINE, BASE_POLICY)

OUT = REPO / "runs/review5-2026-09-24/c19"
C16_JSON = REPO / "runs/review5-2026-09-24/c16/c16.json"
DROP = "paligemma_binning_droid"
LLMV = "llmv_qwen35_9b/video"
SELECTORS = VIDEO + [HUMAN_PREF, HUMAN_PROG, RANDOM, BASELINE]
DATA: dict = {}        # filled before the pool forks


def cohorts() -> dict:
    """{name: dict(Ms, pair, k, policies)} for the seven- and six-policy cohorts."""
    human, cmps, pair = C16.load()
    k7 = C.N_POLICIES
    Ms7 = {l: fastbt.cmp_incidence(c) for l, c in cmps.items()}
    d = C.POLICIES.index(DROP)
    keep = [i for i in range(k7) if i != d]
    rows = np.array([DROP not in p for p in pair])
    cols = [a * k7 + b for a in keep for b in keep]
    drop_cols = [a * k7 + b for a in range(k7) for b in range(k7) if d in (a, b)]
    assert all(Ms7[l][rows][:, drop_cols].sum() == 0 for l in Ms7)   # column cut is exact
    six = {l: M[rows][:, cols] for l, M in Ms7.items()}
    return {"seven": dict(Ms=Ms7, pair=pair, k=k7, policies=list(C.POLICIES), cmps=cmps),
            "six": dict(Ms=six, pair=[p for p, r in zip(pair, rows) if r], k=k7 - 1,
                        policies=[C.POLICIES[i] for i in keep], rows=rows, cmps=cmps)}


def matched_check() -> dict:
    """Is the six-policy cohort the same as 'sessions all 8 evaluators scored'?"""
    st = C.load_sessions()
    scores = C1.load_scores()
    matched, _ = C1.matched_sessions(st, scores)
    six_ids = {s for s, a, b, _ in st.rows if DROP not in (a, b)}
    own8 = set.intersection(*(set(C.arm_preferences(scores[l], st).session_ids) for l in VIDEO))
    return {"six_policy_sessions_all_8_evaluators": len(own8 & six_ids),
            "six_policy_sessions_c16_matched": len(matched & six_ids)}


def fit(M, mask, k):
    return fastbt.bt_batch((mask.astype(np.float64) @ M).reshape(-1, k, k))


def check_six(D, n_check=20, seed=0) -> dict:
    """fastbt on the column-reduced six-policy matrices equals rankmod on a six-policy Comparisons."""
    rng = np.random.default_rng(seed)
    pol7 = C.POLICIES
    remap = {pol7.index(p): i for i, p in enumerate(D["policies"])}
    worst, same, total = 0.0, 0, 0
    for l in (HUMAN_PREF, LLMV, HUMAN_PROG):
        c = D["cmps"][l]
        r = D["rows"]
        c6 = rankmod.Comparisons(policies=D["policies"],
                                 a_idx=np.array([remap[i] for i in c.a_idx[r]]),
                                 b_idx=np.array([remap[i] for i in c.b_idx[r]]),
                                 w_ab=c.w_ab[r], w_ba=c.w_ba[r])
        n = c6.n_sessions
        for m in (50, n // 2):
            mask = np.zeros((n_check, n), dtype=bool)
            for j in range(n_check):
                mask[j, rng.choice(n, m, replace=False)] = True
            fast = fit(D["Ms"][l], mask, D["k"])
            ref = np.stack([rankmod.bt_log_strengths(rankmod.win_matrix(c6, np.flatnonzero(x)),
                                                     ridge=C.RIDGE) for x in mask])
            worst = max(worst, float(np.abs(fast - ref).max()))
            same += int((fast.argmax(1) == ref.argmax(1)).sum())
            total += n_check
    assert worst < 1e-3 and same == total, (worst, same, total)
    return {"max_abs_theta_diff": worst, "argmax_equal": same, "fits_compared": total}


def split_run(Ms, pair, k, base, R, rng_split, rng_pick, per_split=False):
    """c16's `run` loop, any policy count.  Same RNG call order as c16.

    Returns reg (n_sel, n_m, R) and hit (same) when per_split, else their means
    over splits; the last extra row is uniform random's expected regret."""
    n = len(pair)
    ev, pool = C16.make_splits(pair, R, rng_split)
    n_pool = pool.shape[1]
    m_sizes = [m for m in C16.M_SIZES if m is None or m < n_pool]
    h = fit(Ms[HUMAN_PREF], ev, k)
    hbest, winner, rr = h.max(1), h.argmax(1), np.arange(R)
    reg = np.zeros((len(SELECTORS) + 1, len(m_sizes), R))
    hit = np.zeros_like(reg)
    tie = np.zeros((len(SELECTORS), len(m_sizes)))
    for j, m in enumerate(m_sizes):
        mask = np.zeros((R, n), dtype=bool)
        np.put_along_axis(mask, pool[:, :m], True, 1)
        picks = []
        for l in VIDEO + [HUMAN_PREF, HUMAN_PROG]:
            p, t = C16.pick(fit(Ms[l], mask, k), rng_pick)
            picks.append(p)
            tie[len(picks) - 1, j] = t.mean()
        picks.append(rng_pick.integers(0, k, size=R))
        picks.append(np.full(R, base))
        for i, p in enumerate(picks):
            reg[i, j] = hbest - h[rr, p]
            hit[i, j] = p == winner
        reg[-1, j] = hbest - h.mean(1)           # exact expectation of a uniform pick
        hit[-1, j] = 1.0 / k
    ms = [n_pool if m is None else m for m in m_sizes]
    if per_split:
        return reg, hit, tie, ms, n_pool, winner, h
    return reg.mean(2), hit.mean(2)


def point(name, R) -> dict:
    """c16's point run (c16's seeds) on one cohort."""
    D = DATA[name]
    ss = np.random.SeedSequence(C.SEED).spawn(2)
    base = D["policies"].index(BASE_POLICY)
    reg, hit, tie, ms, n_pool, winner, h = split_run(
        D["Ms"], D["pair"], D["k"], base, R,
        np.random.default_rng(ss[0]), np.random.default_rng(ss[1]), per_split=True)
    wc = np.bincount(winner, minlength=D["k"])
    hs = np.sort(h, 1)
    return {"n_sessions": len(D["pair"]), "n_pool": n_pool, "n_eval": len(D["pair"]) - n_pool,
            "n_splits": R, "m_sizes": ms, "policies": D["policies"],
            "mean": reg.mean(2), "hit": hit.mean(2), "tie": tie,
            "heldout_winner_share": {D["policies"][i]: float(wc[i] / R) for i in range(D["k"])},
            "heldout_top_gap_mean": float(np.mean(hs[:, -1] - hs[:, -2]))}


def outer(job):
    """One outer resample -> (mean regret, hit rate), each (n_sel+1, n_m)."""
    name, b, R = job
    D = DATA[name]
    ss = np.random.SeedSequence([C.SEED, 19, ["seven", "six"].index(name), b]).spawn(3)
    rng = np.random.default_rng(ss[0])
    strata: dict = {}
    for i, p in enumerate(D["pair"]):
        strata.setdefault(p, []).append(i)
    idx = np.concatenate([rng.choice(np.asarray(v), len(v), replace=True)
                          for _, v in sorted(strata.items())])
    Ms = {l: M[idx] for l, M in D["Ms"].items()}
    pair = [D["pair"][i] for i in idx]
    return split_run(Ms, pair, D["k"], D["policies"].index(BASE_POLICY), R,
                     np.random.default_rng(ss[1]), np.random.default_rng(ss[2]))


def ci(x):
    return list(C.percentile_ci(x))


def summarize(name, pt, boot_reg, boot_hit) -> dict:
    """Point estimates, per-selector intervals, and the paired-difference intervals."""
    names = SELECTORS + [RANDOM + " (expected)"]
    ms = pt["m_sizes"]
    sel = {}
    for i, s in enumerate(names):
        sel[s] = {}
        for j, m in enumerate(ms):
            sel[s][str(m)] = {"mean": float(pt["mean"][i, j]),
                              "p_pick_is_heldout_winner": float(pt["hit"][i, j]),
                              "boot_lo_hi": ci(boot_reg[:, i, j]),
                              "boot_mean_of_outer_means": float(boot_reg[:, i, j].mean()),
                              "boot_hit_lo_hi": ci(boot_hit[:, i, j])}
            if i < len(SELECTORS) - 2:
                sel[s][str(m)]["p_tie_broken"] = float(pt["tie"][i, j])
    ir = names.index(RANDOM + " (expected)")
    ih = names.index(HUMAN_PREF)
    j200, jmax = ms.index(200), len(ms) - 1
    # point differences use the expected random regret on the point splits too
    diffs = []
    for jj in (j200, jmax):
        for ref, iref in (("uniform random (expected)", ir), (HUMAN_PREF, ih)):
            for i, s in enumerate(SELECTORS):
                if i in (ir, iref) or s == RANDOM:
                    continue
                diffs.append({"a": s, "b": ref, "m": ms[jj],
                              "point": float(pt["mean"][i, jj] - pt["mean"][iref, jj]),
                              "lo_hi": ci(boot_reg[:, i, jj] - boot_reg[:, iref, jj])})
    il = names.index(LLMV)
    for i, s in enumerate(VIDEO):
        if s != LLMV:
            diffs.append({"a": LLMV, "b": s, "m": ms[jmax],
                          "point": float(pt["mean"][il, jmax] - pt["mean"][i, jmax]),
                          "lo_hi": ci(boot_reg[:, il, jmax] - boot_reg[:, i, jmax])})
    for d in diffs:
        d["excludes_zero"] = bool(d["lo_hi"][0] > 0 or d["lo_hi"][1] < 0)
    return {k: v for k, v in pt.items() if k not in ("mean", "hit", "tie")} | {
        "selectors": sel, "paired_differences": diffs}


def run(B, R, R_point, procs) -> dict:
    t0 = time.time()
    DATA.update(cohorts())
    info = {"matched": matched_check(), "fit_check_six": check_six(DATA["six"])}
    print(f"[c19] loaded {info} {time.time() - t0:.0f}s", flush=True)
    pts = {c: point(c, R_point) for c in DATA}
    if R_point == 2000:                         # c16 reproduction, exact (same seeds, same order)
        c16 = json.loads(C16_JSON.read_text())["selectors"]
        mk = ["50", "100", "200", "400", "800", "all"]
        dmax = max(abs(c16[s][k]["mean"] - pts["seven"]["mean"][i, j])
                   for i, s in enumerate(SELECTORS) for j, k in enumerate(mk))
        hmax = max(abs(c16[s][k]["p_pick_is_heldout_winner"] - pts["seven"]["hit"][i, j])
                   for i, s in enumerate(SELECTORS) for j, k in enumerate(mk))
        assert dmax < 1e-9 and hmax < 1e-12, (dmax, hmax)
        info["c16_reproduction_max_abs_diff"] = {"mean_regret": dmax, "p_hit": hmax}
    print(f"[c19] point runs done {time.time() - t0:.0f}s", flush=True)
    out = {"B": B, "R": R, "R_point": R_point, "seed": C.SEED, "ridge": C.RIDGE,
           "dropped": DROP, "checks": info, "cohorts": {}}
    boots = {}
    with mp.get_context("fork").Pool(procs) as pool:
        for c in DATA:
            res = []
            for i, r in enumerate(pool.imap(outer, [(c, b, R) for b in range(B)])):
                res.append(r)
                if (i + 1) % max(1, B // 10) == 0:
                    print(f"[c19] {c} outer {i + 1}/{B} {time.time() - t0:.0f}s", flush=True)
            boots[c] = (np.stack([r[0] for r in res]), np.stack([r[1] for r in res]))
            out["cohorts"][c] = summarize(c, pts[c], *boots[c])
    # inner Monte Carlo noise of an R-split mean, for reading the outer width
    for c in DATA:
        out["cohorts"][c]["outer_sd_llmv_max_m"] = float(boots[c][0][:, SELECTORS.index(LLMV), -1].std())
    out["seconds"] = time.time() - t0
    return out, boots


def render(res: dict, d: Path, boots) -> None:
    f = lambda x: f"{x:.3f}"                                                      # noqa: E731
    fi = lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]"                                    # noqa: E731
    short = lambda s: s.split("/")[0].split(" (")[0] + (" (exp.)" if "expected" in s else "")  # noqa: E731
    L = [f"# C19 — held-out selection on six competitive policies; outer session bootstrap", "",
         f"Outer bootstrap: B={res['B']} session resamples (stratified by policy pair), "
         f"R={res['R']} half splits in each. Point estimates: {res['R_point']:,} splits with "
         f"c16's seeds. Seed {res['seed']}. Runtime {res['seconds'] / 60:.1f} min.", "",
         "- Point estimate = mean over splits on the real cohort (seven policies: c16's numbers, "
         "reproduced exactly).",
         "- Interval = 2.5th-97.5th percentile over outer resamples of the mean over R splits.",
         "- Uniform random (exp.) = exact expected regret of a uniform pick; used for all "
         "differences against random.", ""]
    for c, r in res["cohorts"].items():
        ms = r["m_sizes"]
        hdr = "| selector | " + " | ".join(f"m={m}" for m in ms) + " |"
        sep = "|---" * (len(ms) + 1) + "|"
        ws = ", ".join(f"{p} {v:.3f}" for p, v in sorted(r["heldout_winner_share"].items(),
                                                          key=lambda kv: -kv[1]) if v > 0)
        L += [f"## {c} policies: {r['n_sessions']:,} sessions "
              f"(evaluation half {r['n_eval']:,}, selection half {r['n_pool']:,})", "",
              f"Held-out winner shares: {ws}. Mean held-out top-two gap {r['heldout_top_gap_mean']:.3f}.", "",
              "### Mean held-out regret [95% outer-bootstrap interval]", "", hdr, sep]
        for s, v in r["selectors"].items():
            L.append(f"| {short(s)} | " + " | ".join(f"{f(v[str(m)]['mean'])} {fi(v[str(m)]['boot_lo_hi'])}"
                                                      for m in ms) + " |")
        L += ["", "### P(pick = held-out winner)", "", hdr, sep]
        for s, v in r["selectors"].items():
            L.append(f"| {short(s)} | " + " | ".join(f(v[str(m)]["p_pick_is_heldout_winner"]) for m in ms) + " |")
        L += ["", "### Paired differences in mean held-out regret (negative = first is better)", "",
              "| first | minus | m | point | 95% interval | excludes 0 |", "|---|---|---|---|---|---|"]
        for x in r["paired_differences"]:
            L.append(f"| {short(x['a'])} | {short(x['b'])} | {x['m']} | {x['point']:+.3f} | "
                     f"{fi(x['lo_hi'])} | {'yes' if x['excludes_zero'] else 'no'} |")
        L.append("")
    ch = res["checks"]
    L += ["## Checks", "", f"- {json.dumps(ch)}", ""]
    (d / "c19.md").write_text("\n".join(L) + "\n")
    with open(d / "c19_regret.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cohort", "selector", "m", "mean", "lo", "hi"])
        for c, r in res["cohorts"].items():
            for s, v in r["selectors"].items():
                for m in r["m_sizes"]:
                    x = v[str(m)]
                    w.writerow([c, s, m, f"{x['mean']:.6f}", f"{x['boot_lo_hi'][0]:.6f}",
                                f"{x['boot_lo_hi'][1]:.6f}"])
    with open(d / "c19_diffs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cohort", "first", "minus", "m", "point", "lo", "hi"])
        for c, r in res["cohorts"].items():
            for x in r["paired_differences"]:
                w.writerow([c, x["a"], x["b"], x["m"], f"{x['point']:.6f}",
                            f"{x['lo_hi'][0]:.6f}", f"{x['lo_hi'][1]:.6f}"])
    np.savez_compressed(d / "c19_outer.npz", **{f"{c}_{k}": a for c, (r, h) in boots.items()
                                                 for k, a in (("reg", r), ("hit", h))},
                        selectors=np.array(SELECTORS + [RANDOM + " (expected)"]))
    rjio.write_manifest(d, inputs=[rjio.file_input(p) for p in
                                   (d / "c19.json", d / "c19_regret.csv", d / "c19_diffs.csv",
                                    d / "c19_outer.npz", C16_JSON, C.SESSIONS_PARQUET,
                                    K.EPISODE_INDEX, C.CLEAN_IDS)],
                        config={"analysis": "c19", "seed": res["seed"], "ridge": res["ridge"],
                                "B": res["B"], "R": res["R"], "R_point": res["R_point"],
                                "dropped_policy_six": DROP, "selectors": SELECTORS,
                                "outer": "session bootstrap stratified by unordered policy pair; "
                                         "copies are distinct sessions",
                                "inner": "c16 splits (stratified half split, nested selection subsets)",
                                "random_in_bootstrap": "exact expected regret max(h)-mean(h)"},
                        row_counts={c: r["n_sessions"] for c, r in res["cohorts"].items()})
    print((d / "c19.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None, help="subdirectory of c19 for sensitivity runs")
    a = ap.parse_args()
    B, R, Rp = (4, 10, 200) if a.smoke else (a.B, a.R, 2000)
    d = OUT / "_smoke" if a.smoke else (OUT / a.out if a.out else OUT)
    d.mkdir(parents=True, exist_ok=True)
    res, boots = run(B, R, Rp, min(a.procs, 4))
    (d / "c19.json").write_text(json.dumps(res, indent=1, default=C._jsonable))
    render(res, d, boots)
    print(f"[c19] {res['seconds']:.0f}s -> {d}")


if __name__ == "__main__":
    main()
