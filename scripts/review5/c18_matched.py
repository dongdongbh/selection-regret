"""C18 — the main table on the matched cohort (2,498 sessions every evaluator scored).

    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c18_matched.py            # full
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c18_matched.py --smoke    # 3x20, 200 draws

1. Double-bootstrap 95% interval (400 outer x 1,000 inner, session unit, fastbt) of
   each arm's winner agreement on the matched cohort.  c11's functions and streams
   (outer default_rng(20260802), inner default_rng([20260802, o])), so the four
   arms c11 already ran on the matched cohort must reproduce c11's per-outer
   agreement exactly (asserted at full size).
2. Single-level 10,000-draw recomputation on c1's stream: p_agree must equal c1's
   matched session p_agree (asserted); regret must match c1 to solver tolerance.
3. Frozen-choice regret is copied from c9.json (not recomputed); the fastbt draws
   cross-check it for every arm.
4. The table: c1.json matched values under all six schemes + the above.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review5"))

import c11_uncertainty as C11                      # noqa: E402  (also sets up c1 / fastbt)
from c11_uncertainty import C, C1, K               # noqa: E402
from robojudge import io as rjio                   # noqa: E402

OUT = REPO / "runs/review5-2026-09-24/c18"
C9_JSON = REPO / "runs/review4-2026-09-24/c9/c9.json"
C11_MATCHED = C11.PARTS / "double" / "matched-o400-i1000.pkl"
ARMS = ["roboreward_4b/video", "roboreward_8b/video", "cosmos_reason2_8b/video",
        "qwen25vl_7b/video", "internvl3_8b/video", "siglip2_b16/video",
        "qwen25vl_72b/video", "llmv_qwen35_9b/video", "HUMAN partial_success"]
SCHEMES = ["session", "rater", "site", "site-equal", "rater-equal", "drop-dominant"]
REGRET_TOL = 1e-5   # fastbt vs rankmod L-BFGS (same optimum, solver tolerance)


def compute(n_outer: int, n_inner: int, n_draws: int) -> dict:
    t0 = time.time()
    st, scores = C.load_sessions(), C1.load_scores()
    C11.MATCHED_ARMS = ARMS                        # cohort_groups("matched") reads it
    groups = C11.cohort_groups(st, scores, "matched")
    double, single = {}, {}
    for g in groups:
        h, arms = g["half"]["h"], g["half"]["arms"]
        d = C11.double_boot(h, arms, n_outer, n_inner, log=f"c18 n={g['n']}")
        for i, l in enumerate(d["labels"]):
            double[l] = {"n": g["n"], "agree": d["agree"][:, i]}
        hp, hd, ad = C11.single_boot(h, arms, n_draws)
        r = np.arange(hd.shape[0])
        H = hd.argmax(1)
        for l, (ap, a) in ad.items():
            E, P = a.argmax(1), int(ap.argmax())
            single[l] = {"p_agree": float((E == H).mean()),
                         "regret": hd[r, H] - hd[r, E],
                         "frozen_pick": C.POLICIES[P],
                         "frozen_regret": hd[r, H] - hd[r, P],
                         "p_ref_winner_is_pick": float((H == P).mean())}
        print(f"[c18] group n={g['n']} {g['labels']} {time.time() - t0:.0f}s", flush=True)
    return {"double": double, "single": single, "n_groups": len(groups),
            "group_sizes": [g["n"] for g in groups], "n_outer": n_outer,
            "n_inner": n_inner, "n_draws": n_draws, "seconds": time.time() - t0}


def f3(x):
    return f"{x:.3f}"


def render(res: dict, d: Path, full: bool) -> None:
    c1 = json.loads(C11.C1_JSON.read_text())["schemes"]
    c9 = json.loads(C9_JSON.read_text())["frozen_choice"]
    mc = {sc: c1[sc]["matched"] for sc in SCHEMES}
    checks = {}

    # --- check: single-level p_agree = c1 (exact), regret close
    pa_diff = {l: res["single"][l]["p_agree"] - mc["session"]["arms"][l]["p_agree"] for l in ARMS}
    rg_diff = {l: float(res["single"][l]["regret"].mean()) - mc["session"]["arms"][l]["regret_mean"]
               for l in ARMS}
    if full:
        assert all(v == 0.0 for v in pa_diff.values()), pa_diff
        assert max(map(abs, rg_diff.values())) < REGRET_TOL, rg_diff
    checks["single_level_p_agree_equals_c1"] = all(v == 0.0 for v in pa_diff.values())
    checks["single_level_regret_mean_max_abs_diff_vs_c1"] = max(map(abs, rg_diff.values()))

    # --- check: frozen regret from our draws vs c9 (copied values are c9's)
    fz = {}
    for l in ARMS:
        c9f, s = c9["session"]["matched"][l]["frozen"], res["single"][l]
        fz[l] = {"pick_same": c9f["pick"] == s["frozen_pick"],
                 "p_ref_winner_is_pick_diff": s["p_ref_winner_is_pick"] - c9f["p_ref_winner_is_pick"],
                 "regret_mean_diff": float(s["frozen_regret"].mean()) - c9f["regret_mean"]}
    if full:
        assert all(v["pick_same"] and v["p_ref_winner_is_pick_diff"] == 0.0
                   and abs(v["regret_mean_diff"]) < REGRET_TOL for v in fz.values()), fz
    ex = "roboreward_4b/video"
    checks["frozen_c9_crosscheck"] = {
        "example_arm": ex, "c9_regret_mean": c9["session"]["matched"][ex]["frozen"]["regret_mean"],
        "recomputed_regret_mean": float(res["single"][ex]["frozen_regret"].mean()),
        "all_arms_pick_same": all(v["pick_same"] for v in fz.values()),
        "all_arms_p_ref_winner_is_pick_exact": all(v["p_ref_winner_is_pick_diff"] == 0.0
                                                   for v in fz.values()),
        "max_abs_regret_mean_diff": max(abs(v["regret_mean_diff"]) for v in fz.values())}

    # --- check: c11's four matched arms reproduce exactly (full size only)
    if full:
        c11m = pickle.loads(C11_MATCHED.read_bytes())
        dmax = max(float(np.abs(res["double"][l]["agree"] - c11m["agree"][:, i]).max())
                   for i, l in enumerate(c11m["labels"]))
        assert dmax == 0.0, dmax
        checks["c11_matched_per_outer_agreement_max_abs_diff"] = dmax
        checks["c11_matched_arms_checked"] = c11m["labels"]

    # --- rows
    rows = {}
    for l in ARMS:
        a = mc["session"]["arms"][l]
        ag = res["double"][l]["agree"]
        lo, hi = C.percentile_ci(ag)
        f = c9["session"]["matched"][l]["frozen"]
        rows[l] = {
            "status": C1.ARMS[l][0], "n_sessions": a["n_sessions"],
            "tau": a["tau"], "tau_ci": a["tau_ci"],
            "point_pick": a["point_top1"], "point_pick_reference_rank": a["point_human_rank_of_pick"],
            "p_agree": {sc: mc[sc]["arms"][l]["p_agree"] for sc in SCHEMES},
            "p_agree_session_double_ci": [lo, hi],
            "p_agree_session_outer_mean": float(ag.mean()),
            "p_agree_session_outer_sd": float(ag.std(ddof=1)),
            "regret_mean": {sc: mc[sc]["arms"][l]["regret_mean"] for sc in SCHEMES},
            "regret_ci": {sc: mc[sc]["arms"][l]["regret_ci"] for sc in SCHEMES},
            "frozen_session": {k: f[k] for k in ("pick", "p_ref_winner_is_pick",
                                                 "regret_mean", "regret_ci")},
            "frozen_regret_mean_by_scheme": {sc: c9[sc]["matched"][l]["frozen"]["regret_mean"]
                                             for sc in SCHEMES}}
    ref = {sc: {"n_sessions": mc[sc]["human"]["n_sessions"], "winner": mc[sc]["human"]["top1"],
                "keep_rate": mc[sc]["human"]["p_keeps_own_top1"]} for sc in SCHEMES}

    hdr = (["arm", "status", "τ [95% CI]", "point pick (ref. rank)",
            "session [double-bootstrap 95%]"] + SCHEMES[1:]
           + ["regret, session [95%]", "frozen regret, session [95%]"])
    tab = []
    for l, r in rows.items():
        tab.append([l, r["status"], f"{C.fmt(r['tau'])} {K.ci_str(*r['tau_ci'])}",
                    f"{r['point_pick']} ({r['point_pick_reference_rank']})",
                    f"{f3(r['p_agree']['session'])} {K.rate_ci(*r['p_agree_session_double_ci'])}"]
                   + [f3(r["p_agree"][sc]) for sc in SCHEMES[1:]]
                   + [f"{f3(r['regret_mean']['session'])} {K.rate_ci(*r['regret_ci']['session'])}",
                      f"{f3(r['frozen_session']['regret_mean'])} "
                      f"{K.rate_ci(*r['frozen_session']['regret_ci'])}"])
    rtab = [[sc, v["n_sessions"], v["winner"], f3(v["keep_rate"])] for sc, v in ref.items()]
    regtab = [[l] + [f"{f3(r['regret_mean'][sc])} {K.rate_ci(*r['regret_ci'][sc])}"
                     for sc in SCHEMES] for l, r in rows.items()]
    n = rows[ARMS[0]]["n_sessions"]
    md = ["# C18 — main table on the matched cohort", "",
          f"All arms on the same **{n:,}** sessions (every non-clean evaluator scored them; "
          "c1's matched cohort). Winner agreement = share of paired bootstrap draws where the "
          "evaluator's top-1 equals the reference top-1 of the same draw. Point values: c1 "
          "(10,000 draws, seed 20260802). Frozen regret: c9 (copied).", "",
          "## Main table (matched cohort)", "",
          "Winner-agreement columns: resampling unit session / rater / site; reweighted "
          "targets site-equal / rater-equal; drop-dominant removes the dominant rater's "
          f"sessions ({mc['drop-dominant']['human']['n_sessions']:,} left). τ, point pick "
          "and regret use the session scheme. The session column's interval is the double "
          f"bootstrap ({res['n_outer']} outer × {res['n_inner']} inner). Regret = reference "
          "log-strength of the reference winner minus that of the evaluator's pick, same draw; "
          "frozen regret fixes the evaluator's pick at its whole-cohort point pick.", "",
          C.md_table(hdr, tab), "",
          "## Reference winner and keep-rate per scheme (matched cohort)", "",
          "Keep-rate = share of draws where the reference top-1 equals its own point top-1.", "",
          C.md_table(["scheme", "n", "reference winner", "keep-rate"], rtab), "",
          "## Regret (resampled) per scheme, mean [single-level 95%]", "",
          C.md_table(["arm"] + SCHEMES, regtab), "",
          "## Checks", "",
          f"- Single-level recomputation ({res['n_draws']:,} draws, c1 stream, fastbt) equals c1's "
          f"matched session p_agree for all {len(ARMS)} arms: "
          f"**{'EXACT' if checks['single_level_p_agree_equals_c1'] else 'NO'}**; regret mean "
          f"max |diff| {checks['single_level_regret_mean_max_abs_diff_vs_c1']:.1e}.",
          f"- Frozen regret (c9, copied) cross-check: {ex} c9 "
          f"{checks['frozen_c9_crosscheck']['c9_regret_mean']:.6f} vs recomputed "
          f"{checks['frozen_c9_crosscheck']['recomputed_regret_mean']:.6f}; all arms: same pick "
          f"{checks['frozen_c9_crosscheck']['all_arms_pick_same']}, P(ref winner = pick) exact "
          f"{checks['frozen_c9_crosscheck']['all_arms_p_ref_winner_is_pick_exact']}, max |regret diff| "
          f"{checks['frozen_c9_crosscheck']['max_abs_regret_mean_diff']:.1e}.",
          (f"- Double bootstrap: c11's matched arms {checks['c11_matched_arms_checked']} reproduce "
           f"c11's per-outer agreement: max |diff| "
           f"{checks['c11_matched_per_outer_agreement_max_abs_diff']} (**EXACT**)."
           if full else "- c11 reproduction: not checked at smoke size."),
          f"- Session-index groups on the matched cohort: {res['n_groups']} "
          f"(sizes {res['group_sizes']}); runtime {res['seconds']:.0f} s.", ""]
    payload = {"meta": {"n_matched": n, "arms": ARMS, "schemes": SCHEMES,
                        "n_outer": res["n_outer"], "n_inner": res["n_inner"],
                        "n_single_draws": res["n_draws"], "seed": C.SEED,
                        "seconds": res["seconds"], "sources": {
                            "p_agree, tau, pick, regret, reference": str(C11.C1_JSON.relative_to(REPO)),
                            "frozen regret": str(C9_JSON.relative_to(REPO))}},
               "checks": checks, "reference": ref, "arms": rows}
    (d / "c18_table.md").write_text("\n".join(md).rstrip() + "\n")
    (d / "c18.json").write_text(json.dumps(payload, indent=2, default=C._jsonable) + "\n")
    rjio.write_manifest(
        d, inputs=[rjio.file_input(p, root=REPO) for p in
                   (C.SESSIONS_PARQUET, C11.C1_JSON, C9_JSON, C11_MATCHED, d / "c18_parts.pkl")],
        config={"analysis": "c18", "seed": C.SEED, "n_outer": res["n_outer"],
                "n_inner": res["n_inner"], "n_single_draws": res["n_draws"],
                "ridge": C.RIDGE, "arms": ARMS, "schemes": SCHEMES,
                "script": "scripts/review5/c18_matched.py"},
        row_counts={"arms": len(ARMS), "matched_sessions": n})
    print("\n".join(md))


def main() -> None:
    smoke = "--smoke" in sys.argv
    o, i, nd = (3, 20, 200) if smoke else (C11.N_OUTER, C11.N_INNER, C.N_BOOTSTRAP)
    d = OUT / "_smoke" if smoke else OUT
    d.mkdir(parents=True, exist_ok=True)
    res = compute(o, i, nd)
    (d / "c18_parts.pkl").write_bytes(pickle.dumps(res))
    render(res, d, full=not smoke)


if __name__ == "__main__":
    main()
