"""C10 — LLM-as-a-Verifier: the original run against two independent reruns.

    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review4/c10_llmv_reruns.py
    (add `--draws N` for a smoke run; outputs then go under `c10/_smoke/`)

For each run (original `llmv-2026-09-04` and reruns `llmv-rerun{1,2}-2026-09-24`)
and each target (session, rater, site): the run's own cohort, the human
reference and the arm refit on one shared resample per draw, with
`scripts/review3/c1_selection.py`'s `arm_stats` / `human_stats` unchanged,
10,000 draws, seed 20260802.  The original run's numbers must reproduce
review3 C1 exactly; that is asserted.

Cross-run: episode-score Pearson / Spearman r, and the share of induced
session preferences (A / B / TIE) that differ, for every pair of runs.
"""

from __future__ import annotations

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review3"))

import c1_selection as C1               # noqa: E402  (also imports review2 _common)
from c1_selection import C, K           # noqa: E402

ROOT = REPO / "runs/review4-2026-09-24"
C.REVIEW_ROOT = ROOT                    # c1_selection pointed it at review3
C1_JSON = REPO / "runs/review3-2026-09-22/c1/c1.json"

JUDGE, ARM = "llmv_qwen35_9b", "video"
RUNS = {"original": "llmv-2026-09-04",
        "rerun1": "llmv-rerun1-2026-09-24",
        "rerun2": "llmv-rerun2-2026-09-24"}
SCHEMES = ["session", "rater", "site"]
KEYS = ["tau", "p_agree", "p_keep", "regret_mean"]


def one(args):
    run, scheme, n_draws = args
    st = C.load_sessions()
    scores, stats = C.arm_scores(RUNS[run], JUDGE, ARM)
    label = f"{JUDGE}/{ARM}"
    spec = C.ArmSpec(label, C.arm_preferences(scores, st), stats)
    cl = None
    if scheme != "session":
        u = K.unit_maps(st)[scheme]
        cl = {s: u[s] for s, *_ in st.rows}
    g = C.group_bootstrap(st.human(), [spec], clusters=cl, n_draws=n_draws)
    a = C1.arm_stats(g, label)
    a.pop("pair_order_probability")
    o = np.argsort(-g.human_point)     # human_stats' "frozen pair" = this cohort's top-2
    return run, scheme, {"arm": a, "human": C1.human_stats(g, int(o[0]), int(o[1])),
                         "score_stats": stats}


def cross_run() -> dict:
    st = C.load_sessions()
    sc = {r: C.arm_scores(t, JUDGE, ARM)[0] for r, t in RUNS.items()}
    pref = {}
    for r, s in sc.items():
        ind = C.arm_preferences(s, st)
        pref[r] = dict(zip(ind.session_ids, ind.preference))
    out = {}
    for a, b in itertools.combinations(RUNS, 2):
        both = sorted(e for e in sc[a] if sc[a][e] is not None and sc[b].get(e) is not None)
        x = np.array([sc[a][e] for e in both])
        y = np.array([sc[b][e] for e in both])
        ss = sorted(set(pref[a]) & set(pref[b]))
        diff = [s for s in ss if pref[a][s] != pref[b][s]]
        flip = [s for s in diff if {pref[a][s], pref[b][s]} == {"A", "B"}]
        out[f"{a} vs {b}"] = {
            "n_episodes_both_scored": len(both),
            "pearson_r": float(np.corrcoef(x, y)[0, 1]),
            "spearman_r": float(spearmanr(x, y).statistic),   # average ranks: many exact ties
            "mean_abs_diff": float(np.abs(x - y).mean()),
            "n_sessions_both_induced": len(ss),
            "share_preferences_differ": len(diff) / len(ss),
            "share_A_B_reversed": len(flip) / len(ss),
        }
    out["episodes_scored"] = {r: sum(v is not None for v in s.values()) for r, s in sc.items()}
    out["episodes_total"] = {r: len(s) for r, s in sc.items()}
    return out


def reproduction(res, n_draws) -> dict:
    ref = json.loads(C1_JSON.read_text())["schemes"]
    rows, ok = [], True
    for sc in SCHEMES:
        mine = res["original"][sc]["arm"]
        r = ref[sc]["own"]["arms"][f"{JUDGE}/{ARM}"]
        same = (mine["p_agree"] == r["p_agree"] and mine["p_keep"] == r["p_keep"]
                and abs(mine["tau"] - r["tau"]) < 1e-12
                and np.allclose(mine["tau_ci"], r["tau_ci"], atol=1e-12, rtol=0)
                and abs(mine["regret_mean"] - r["regret_mean"]) < 1e-12)
        ok &= same
        rows.append({"scheme": sc, "exact": bool(same),
                     **{k: [mine[k], r[k]] for k in KEYS}})
    if n_draws == C.N_BOOTSTRAP:
        assert ok, rows
    return {"exact_vs_review3_c1": bool(ok), "rows": rows}


def f3(x):
    return f"{x:.3f}"


def main() -> None:
    C.check_tau_matches_scipy()
    n_draws = (int(sys.argv[sys.argv.index("--draws") + 1])
               if "--draws" in sys.argv else C.N_BOOTSTRAP)
    if n_draws != C.N_BOOTSTRAP:
        C.REVIEW_ROOT = ROOT / "c10" / "_smoke"
    jobs = [(r, s, n_draws) for r in RUNS for s in SCHEMES]
    res: dict = {r: {} for r in RUNS}
    with ProcessPoolExecutor(len(jobs)) as ex:
        for run, scheme, out in ex.map(one, jobs):
            res[run][scheme] = out
            print(f"[c10] {run} {scheme} done", flush=True)
    rep = reproduction(res, n_draws)
    xr = cross_run()

    spread = {}
    for sc in SCHEMES:
        spread[sc] = {k: {"min": min(res[r][sc]["arm"][k] for r in RUNS),
                          "max": max(res[r][sc]["arm"][k] for r in RUNS),
                          "range": max(res[r][sc]["arm"][k] for r in RUNS)
                          - min(res[r][sc]["arm"][k] for r in RUNS),
                          "sd": float(np.std([res[r][sc]["arm"][k] for r in RUNS], ddof=1))}
                      for k in KEYS}
        spread[sc]["point_picks"] = sorted({res[r][sc]["arm"]["point_top1"] for r in RUNS})

    hdr = ["run", "tag", "n sessions", "point pick (human rank)", "tau [95% CI]",
           "winner agreement", "own-winner retention", "mean regret [95% CI]"]
    md = ["# C10 — LLM-as-a-Verifier: original run vs two independent reruns", "",
          f"{n_draws:,} paired draws per (run, target), seed {C.SEED}; own cohort of each "
          "run; statistics from `scripts/review3/c1_selection.py` (`arm_stats`).", "",
          f"Reproduction of review3 C1 by the original run (tau, tau CI, winner agreement, "
          f"retention, mean regret; three targets): "
          f"**{'EXACT' if rep['exact_vs_review3_c1'] else 'NOT EXACT'}**", ""]
    for sc in SCHEMES:
        rows = []
        for r, t in RUNS.items():
            a = res[r][sc]["arm"]
            rows.append([r, t, a["n_sessions"],
                         f"{a['point_top1']} ({a['point_human_rank_of_pick']})",
                         f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}",
                         f3(a["p_agree"]), f3(a["p_keep"]),
                         f"{a['regret_mean']:.3f} {K.rate_ci(*a['regret_ci'])}"])
        s = spread[sc]
        rows.append(["spread (max - min)", "", "", ", ".join(s["point_picks"]),
                     f3(s["tau"]["range"]), f3(s["p_agree"]["range"]),
                     f3(s["p_keep"]["range"]), f3(s["regret_mean"]["range"])])
        md += [f"## Target `{sc}`", "", C.md_table(hdr, rows), ""]
    md += ["## Agreement between runs", "",
           "Episodes scored: " + ", ".join(f"{r} {xr['episodes_scored'][r]:,}/"
                                           f"{xr['episodes_total'][r]:,}" for r in RUNS), "",
           C.md_table(["pair", "episodes", "Pearson r", "Spearman r", "mean |diff|",
                       "sessions", "preferences differ", "A/B reversed"],
                      [[p, v["n_episodes_both_scored"], f3(v["pearson_r"]), f3(v["spearman_r"]),
                        f3(v["mean_abs_diff"]), v["n_sessions_both_induced"],
                        f3(v["share_preferences_differ"]), f3(v["share_A_B_reversed"])]
                       for p, v in xr.items() if " vs " in p]), "",
           "`preferences differ`: share of sessions whose induced preference (A, B or TIE) "
           "is not the same in the two runs. `A/B reversed`: the subset where one run says "
           "A and the other says B.", ""]

    inputs = [C.SESSIONS_PARQUET, C1_JSON]
    for t in RUNS.values():
        inputs += sorted((REPO / "runs/judge" / t / JUDGE / ARM).glob("shard-*/scores.jsonl"))
    d = C.write_outputs("c10", markdown="\n".join(md),
                        payload={"meta": {"n_draws": n_draws, "seed": C.SEED, "runs": RUNS,
                                          "schemes": SCHEMES},
                                 "reproduction": rep, "runs": res, "spread": spread,
                                 "cross_run": xr},
                        inputs=inputs,
                        config={"n_bootstrap": n_draws, "runs": RUNS, "schemes": SCHEMES},
                        row_counts={"runs": len(RUNS), "schemes": len(SCHEMES)})
    print(f"[c10] wrote {d}; reproduction exact: {rep['exact_vs_review3_c1']}")


if __name__ == "__main__":
    main()
