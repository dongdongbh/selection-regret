#!/usr/bin/env python3
"""Regret with its uncertainty, extracted from the frozen review analyses (no new bootstrap).

Sources (read only):
  c9.json  : frozen-choice regret per target, 10,000 draws (review4-2026-09-24/c9)
  c18.json : matched-cohort main table, regret with intervals per scheme (review5-2026-09-24/c18)
  c19_diffs.csv : paired held-out regret differences, outer bootstrap (review5-2026-09-24/c19)
Writes readout_regret_noise.json.
"""
import csv, json, sys, datetime

import pathlib
REPO = pathlib.Path(__file__).resolve().parents[2]
C9 = REPO / "runs/review4-2026-09-24/c9/c9.json"
C18 = REPO / "runs/review5-2026-09-24/c18/c18.json"
C19 = REPO / "runs/review5-2026-09-24/c19/_sens_B1000/c19_diffs.csv"
OUT = sys.argv[1] if len(sys.argv) > 1 else "readout_regret_noise.json"

ARMS = ["roboreward_4b/video", "roboreward_8b/video", "cosmos_reason2_8b/video", "qwen25vl_7b/video",
        "internvl3_8b/video", "siglip2_b16/video", "qwen25vl_72b/video", "llmv_qwen35_9b/video", "HUMAN partial_success"]

c9 = json.load(open(C9))
# 1. frozen pick scored against each target, matched cohort: the evaluator keeps its pooled pick
fixed = {}
for target in ("site-equal-ref", "rater-equal-ref", "drop-dominant-ref"):
    fixed[target] = {}
    for arm, v in c9["fixed_selector"][target]["matched"].items():
        f = v.get("frozen", v)
        fixed[target][arm] = {"pick": f["pick"], "p_ref_winner_is_pick": f["p_ref_winner_is_pick"],
                              "regret_mean": round(f["regret_mean"], 3), "regret_95": [round(x, 3) for x in f["regret_ci"]],
                              "winprob_mean": round(f["winprob_mean"], 3), "p_regret_le": f["p_regret_le"]}
# 2. frozen pick under the session unit, matched cohort
session = {}
for arm, v in c9["frozen_choice"]["session"]["matched"].items():
    f = v["frozen"]
    session[arm] = {"pick": f["pick"], "human_rank_of_pick": v.get("point_human_rank_of_pick"),
                    "p_ref_winner_is_pick": f["p_ref_winner_is_pick"], "regret_mean": round(f["regret_mean"], 3),
                    "regret_95": [round(x, 3) for x in f["regret_ci"]], "winprob_mean": round(f["winprob_mean"], 3),
                    "p_regret_le": f["p_regret_le"],
                    "resampled_regret_mean": round(v["regret_mean"], 3), "resampled_regret_95": [round(x, 3) for x in v["regret_ci"]],
                    "resampled_winprob_mean": round(v["winprob_mean"], 3)}

# 3. paired held-out differences (outer bootstrap, 200 resamples; the paper's table uses the 1,000-resample rerun)
diffs = []
for r in csv.DictReader(open(C19)):
    if r["first"].startswith("llmv") and r["minus"] not in ("uniform random (expected)", "human preferences (same budget)"):
        diffs.append({"cohort": r["cohort"], "m": int(r["m"]), "first": r["first"], "minus": r["minus"],
                      "diff": round(float(r["point"]), 3), "lo": round(float(r["lo"]), 3), "hi": round(float(r["hi"]), 3),
                      "excludes_zero": not (float(r["lo"]) <= 0 <= float(r["hi"]))})

# 4. c18: regret per scheme with single-level intervals (if the json carries it)
c18 = json.load(open(C18))
c18_keys = list(c18.keys()) if isinstance(c18, dict) else []

out = {
    "sources": {k: str(v.relative_to(REPO)) for k, v in (("c9", C9), ("c18", C18), ("c19", C19))},
    "frozen_pick_session_matched": session,
    "frozen_pick_against_reweighted_reference_matched": fixed,
    "paired_heldout_differences_llmv_minus_other": diffs,
    "contrast_note": "Under equal-rater weighting P(pi0_fast beats pg_diffusion) = 0.606 [0.472, 0.729] (ICLR/appendix.tex tab:a3human): the contrast between the two frozen picks includes 0.5.",
    "c18_top_level_keys": c18_keys,
    "computed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}
json.dump(out, open(OUT, "w"), indent=1)
for arm in ARMS:
    s = session.get(arm)
    if not s:
        continue
    re_ = fixed["rater-equal-ref"].get(arm, {})
    se_ = fixed["site-equal-ref"].get(arm, {})
    dd_ = fixed["drop-dominant-ref"].get(arm, {})
    print(f"{arm:24s} pick={s['pick']:30s} frozen regret {s['regret_mean']:.3f} {s['regret_95']} P<=0.2={s['p_regret_le']['0.20']:.3f} | sites-equal {se_.get('regret_mean')} {se_.get('regret_95')} | raters-equal {re_.get('regret_mean')} {re_.get('regret_95')} | w/o dominant {dd_.get('regret_mean')} {dd_.get('regret_95')}")
print("paired held-out differences, LLMv minus other (negative = LLMv lower regret):")
for d in diffs:
    print(f"  {d['cohort']:5s} m={d['m']:4d} minus {d['minus']:24s} {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] excludes zero: {d['excludes_zero']}")
print("c18 keys:", c18_keys[:10])
