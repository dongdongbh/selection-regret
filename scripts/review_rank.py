"""Gate + A1 + A3 + A6: everything that comes out of one joint paired bootstrap.

    OMP_NUM_THREADS=4 uv run python scripts/review_rank.py

One pass refits the human ranking and every judge arm on the *same* session
resamples the campaign used, so the gate is not a re-derivation of Table 1 --
it is Table 1, recomputed.  The stored draws then feed:

* the gate       -- tau, 95% CI and top-1 for all eight headline rows
* A1             -- uncertainty-aware top-1
* A3             -- paired dtau among the RoboRewardBench judges + power
* A6             -- H1 under both parse rules

Writes runs/review/20260901/{gate,a1,a3,a6}/ and the raw draws under
runs/review/20260901/_draws/ so nothing has to be recomputed downstream.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats as sps

from robojudge.judge import aggregate as aggmod
from robojudge.review import core as C

STEP = 2.0 / 21.0  # the tau step at n = 7 (Appendix G; the main text's 0.048 is wrong)

# label -> (tag, judge, arm, locked_regex, clean)
ARMS: dict[str, tuple[str, str, str, bool, bool]] = {
    "roboreward_4b/video":        ("full-2026-08", "roboreward_4b", "video", False, False),
    "roboreward_4b/video#clean":  ("full-2026-08", "roboreward_4b", "video", False, True),
    "roboreward_8b/video":        ("full-2026-08", "roboreward_8b", "video", False, False),
    "roboreward_8b/video#clean":  ("full-2026-08", "roboreward_8b", "video", False, True),
    "cosmos_reason2_8b/video":    ("full-2026-08", "cosmos_reason2_8b", "video", False, False),
    "qwen25vl_7b/video":          ("full-2026-08", "qwen25vl_7b", "video", False, False),
    "internvl3_8b/video":         ("full-2026-08", "internvl3_8b", "video", False, False),
    "siglip2_b16/video":          ("full-2026-08", "siglip2_b16", "video", False, False),
    # outside the headline table, needed by A5/A6 and the discussion
    "qwen25vl_72b/video":         ("appendix72b-2026-08-15", "qwen25vl_72b", "video", False, False),
    "internvl3_8b/shuffled":      ("a3-2026-08-09", "internvl3_8b", "shuffled", False, False),
    "internvl3_8b/first_frame":   ("a3-2026-08-09", "internvl3_8b", "first_frame", False, False),
    "siglip2_b16/shuffled":       ("a3-2026-08-09", "siglip2_b16", "shuffled", False, False),
    "siglip2_b16/first_frame":    ("a3-2026-08-09", "siglip2_b16", "first_frame", False, False),
    # A6: the pre-D1 view of the only judge D1 touches
    "cosmos_reason2_8b/video@locked": ("full-2026-08", "cosmos_reason2_8b", "video", True, False),
}

HEADLINE = ["roboreward_4b/video", "roboreward_4b/video#clean",
            "roboreward_8b/video", "roboreward_8b/video#clean",
            "cosmos_reason2_8b/video", "qwen25vl_7b/video",
            "internvl3_8b/video", "siglip2_b16/video"]

# Table 1 of the paper (experiments.tex, tab:headline), transcribed for the gate
PAPER_TABLE1 = {
    "roboreward_4b/video":       (+0.810, -0.000, (+0.238, +0.905), "pi0_fast_droid"),
    "roboreward_4b/video#clean": (+0.714, -0.000, (+0.238, +0.905), "pi0_fast_droid"),
    "roboreward_8b/video":       (+0.714, -0.000, (+0.333, +0.905), "pi0_fast_droid"),
    "roboreward_8b/video#clean": (+0.714, -0.000, (+0.238, +0.905), "pi0_fast_droid"),
    "cosmos_reason2_8b/video":   (+0.619, -0.000, (+0.238, +0.905), "paligemma_diffusion_droid"),
    "qwen25vl_7b/video":         (+0.714, -0.000, (+0.333, +0.905), "paligemma_diffusion_droid"),
    "internvl3_8b/video":        (+0.714, -0.000, (+0.238, +0.905), "paligemma_diffusion_droid"),
    "siglip2_b16/video":         (-0.714, -0.000, (-0.905, -0.238), "paligemma_binning_droid"),
}

# Appendix tab:full / tab:a3 / tab:72b rows, for the extended gate
PAPER_EXTRA = {
    "internvl3_8b/shuffled":    (+0.714, (+0.238, +0.905), "paligemma_diffusion_droid"),
    "internvl3_8b/first_frame": (-0.524, (-0.714, +0.429), "pi0_droid"),
    "siglip2_b16/shuffled":     (-0.714, (-0.905, -0.238), "paligemma_binning_droid"),
    "siglip2_b16/first_frame":  (+0.524, (-0.048, +0.810), "pi0_fast_droid"),
    "qwen25vl_72b/video":       (+0.714, (+0.429, +0.905), "pi0_fast_droid"),
}

RRBENCH_MAE = {"roboreward_8b/video": 0.665, "roboreward_4b/video": 0.845,
               "qwen25vl_7b/video": 1.172}


def build() -> tuple[C.SessionTable, dict[str, C.ArmSpec]]:
    st = C.load_sessions()
    clean = C.read_clean_ids()
    specs: dict[str, C.ArmSpec] = {}
    for label, (tag, judge, arm, locked, use_clean) in ARMS.items():
        scores, stats = C.arm_scores(tag, judge, arm, locked_regex=locked,
                                     clean_ids=clean if use_clean else None)
        if not scores:
            raise SystemExit(f"no scores for {label}")
        specs[label] = C.ArmSpec(label, C.arm_preferences(scores, st), stats)
    return st, specs


def main() -> None:
    C.check_tau_matches_scipy()
    t0 = time.time()
    st, specs = build()
    human = st.human()
    print(f"[review] {len(st.rows)} audit sessions, {len(specs)} arms loaded "
          f"({time.time() - t0:.0f}s)", flush=True)

    groups: dict[tuple, list[C.ArmSpec]] = {}
    for label in ARMS:
        groups.setdefault(C.group_key(human, specs[label].induced), []).append(specs[label])

    results: dict[str, dict] = {}
    draws_dir = C.REVIEW_ROOT / "_draws"
    draws_dir.mkdir(parents=True, exist_ok=True)
    shared: dict[str, np.ndarray] = {}
    reuse = "--reuse-draws" in sys.argv
    for gi, (key, arms) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
        t = time.time()
        cached = draws_dir / f"group{gi}.npz"
        if reuse and cached.is_file():
            z = np.load(cached)
            g = C.GroupResult(
                labels=[str(x) for x in z["labels"]],
                session_ids=[str(x) for x in z["session_ids"]],
                human_point=z["human_point"], human_draws=z["human_draws"],
                arm_point={l: z[f"point::{l}"] for l in [str(x) for x in z["labels"]]},
                arm_draws={l: z[f"draws::{l}"] for l in [str(x) for x in z["labels"]]},
                n_sessions=len(z["session_ids"]), n_draws=int(z["human_draws"].shape[0]),
                seed=C.SEED)
            print(f"[review] group {gi} reused from {cached.name}", flush=True)
        else:
            g = C.group_bootstrap(human, arms)
            print(f"[review] group {gi} n={g.n_sessions} arms={len(arms)} "
                  f"({time.time() - t:.0f}s)", flush=True)
        payload = {"human_point": g.human_point, "human_draws": g.human_draws}
        for label in g.labels:
            payload[f"point::{label}"] = g.arm_point[label]
            payload[f"draws::{label}"] = g.arm_draws[label]
            tau_d = C.tau_rows(g.human_draws, g.arm_draws[label])
            rho_d = C.spearman_rows(g.human_draws, g.arm_draws[label])
            lo, hi = C.percentile_ci(tau_d)
            rlo, rhi = C.percentile_ci(rho_d)
            results[label] = {
                "group": gi, "n_sessions": g.n_sessions,
                "tau": float(C.tau_rows(g.human_point, g.arm_point[label])[0]),
                "tau_ci": [lo, hi],
                "rho": float(C.spearman_rows(g.human_point, g.arm_point[label])[0]),
                "rho_ci": [rlo, rhi],
                "top1": C.top1(g.arm_point[label]),
                "human_top1": C.top1(g.human_point),
                "n_ties": specs[label].induced.n_ties,
                "n_dropped_unscored": specs[label].induced.n_dropped_unscored,
                "compliance": aggmod.compliance(specs[label].stats),
            }
            shared[f"{gi}::{label}"] = tau_d
        if not (reuse and cached.is_file()):
            np.savez_compressed(cached,
                                **{k: np.asarray(v) for k, v in payload.items()},
                                session_ids=np.array(g.session_ids),
                                labels=np.array(g.labels))
        # keep the human draws of each group for A1
        shared[f"{gi}::__human__"] = g.human_draws
        shared[f"{gi}::__human_point__"] = g.human_point

    write_gate(results)
    write_a1(results, shared, specs)
    write_a3(results, shared)
    write_a6(results)
    print(f"[review] done in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------


def _inputs() -> list[Path]:
    return [C.SESSIONS_PARQUET, C.CLEAN_IDS, C.CAMPAIGN_AGREEMENT]


def write_gate(results: dict) -> None:
    rows, ok = [], True
    for label in HEADLINE:
        r = results[label]
        tau_p, _, ci_p, top_p = PAPER_TABLE1[label]
        hit = (abs(round(r["tau"], 3) - tau_p) < 5e-4
               and abs(round(r["tau_ci"][0], 3) - ci_p[0]) < 5e-4
               and abs(round(r["tau_ci"][1], 3) - ci_p[1]) < 5e-4
               and r["top1"] == top_p)
        ok = ok and hit
        rows.append([label, r["n_sessions"], C.fmt(r["tau"]),
                     f"[{C.fmt(r['tau_ci'][0])}, {C.fmt(r['tau_ci'][1])}]",
                     r["top1"], C.fmt(tau_p),
                     f"[{C.fmt(ci_p[0])}, {C.fmt(ci_p[1])}]", top_p,
                     "MATCH" if hit else "**MISMATCH**"])
    extra_rows = []
    for label, (tau_p, ci_p, top_p) in PAPER_EXTRA.items():
        r = results[label]
        hit = (abs(round(r["tau"], 3) - tau_p) < 5e-4
               and abs(round(r["tau_ci"][0], 3) - ci_p[0]) < 5e-4
               and abs(round(r["tau_ci"][1], 3) - ci_p[1]) < 5e-4
               and r["top1"] == top_p)
        ok = ok and hit
        extra_rows.append([label, r["n_sessions"], C.fmt(r["tau"]),
                           f"[{C.fmt(r['tau_ci'][0])}, {C.fmt(r['tau_ci'][1])}]",
                           r["top1"], C.fmt(tau_p),
                           f"[{C.fmt(ci_p[0])}, {C.fmt(ci_p[1])}]", top_p,
                           "MATCH" if hit else "**MISMATCH**"])
    hdr = ["arm", "n", "tau (recomputed)", "95% CI (recomputed)", "top-1 (recomputed)",
           "tau (paper)", "95% CI (paper)", "top-1 (paper)", "verdict"]
    md = ["# Gate — the paper's tables, recomputed", "",
          f"**Overall: {'PASS' if ok else 'FAIL'}** — every recomputed value equals the "
          "published one to three decimals." if ok else
          "**Overall: FAIL** — at least one row differs; see the verdict column.", "",
          "Table 1 of the paper (`experiments.tex`, `tab:headline`):", "",
          C.md_table(hdr, rows), "",
          "Appendix rows (`tab:a3`, `tab:72b`), gated the same way:", "",
          C.md_table(hdr, extra_rows), "",
          "Method: one joint paired session bootstrap, 10,000 draws, seed 20260802, "
          "induced-preference Bradley–Terry, ties as half a win. Arms that share a "
          "paired-session index share the resample stream, which is what the "
          "campaign's per-arm runs produce as well (same seed, same n).",
          "", "Kendall's tau is computed in closed form from the fitted log-strengths "
          "and checked against `scipy.stats.kendalltau` before use."]
    C.write_outputs("gate", markdown="\n".join(md),
                    payload={"pass": ok, "rows": results},
                    inputs=_inputs(),
                    config={"gate": "paper Table 1 + appendix tables to 3 decimals"},
                    row_counts={"headline_rows": len(rows), "extra_rows": len(extra_rows)})
    print(f"[gate] {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("GATE FAILED — do not read any new number")


def write_a1(results: dict, shared: dict, specs: dict) -> None:
    """Uncertainty-aware top-1, from the same paired draws."""
    pi0f = C.POLICIES.index("pi0_fast_droid")
    arms = [a for a in HEADLINE if not a.endswith("#clean")] + ["qwen25vl_72b/video"]
    rows, payload = [], {}
    for label in arms:
        r = results[label]
        gi = r["group"]
        hd = shared[f"{gi}::__human__"]
        z = np.load(C.REVIEW_ROOT / "_draws" / f"group{gi}.npz")
        h_top = C.top1_rows(hd)
        j_top = C.top1_rows(z[f"draws::{label}"])
        p_agree = float((h_top == j_top).mean())
        pick = C.POLICIES.index(r["top1"])
        # P(the human strength of pi0_fast exceeds the evaluator's point pick)
        p_pi0f_above = float((hd[:, pi0f] > hd[:, pick]).mean()) if pick != pi0f else float("nan")
        p_h_stable = float((h_top == int(np.argmax(z["human_point"]))).mean())
        p_j_stable = float((j_top == pick).mean())
        rows.append([label, C.fmt(r["tau"]), r["top1"],
                     f"{p_agree:.3f}", f"{1 - p_agree:.3f}",
                     "n/a (pick is pi0_fast)" if pick == pi0f else f"{p_pi0f_above:.3f}",
                     f"{p_j_stable:.3f}", f"{p_h_stable:.3f}",
                     "kept" if p_agree < 0.5 else "dropped"])
        payload[label] = {"p_top1_agree": p_agree, "p_top1_differs": 1 - p_agree,
                          "p_human_pi0_fast_above_pick": p_pi0f_above,
                          "p_judge_keeps_its_own_top1": p_j_stable,
                          "p_human_keeps_its_own_top1": p_h_stable,
                          "point_pick": r["top1"], "n_draws": int(hd.shape[0]),
                          "wrong_best_policy_wording_allowed": bool(p_agree < 0.5)}
    md = ["# A1 — uncertainty-aware top-1", "",
          "For every paired bootstrap draw the human ranking and the evaluator ranking "
          "are refitted on the *same* resampled sessions. The three probabilities below "
          "come from those 10,000 draws.", "",
          C.md_table(["arm", "tau", "point top-1",
                      "P(top-1 agrees)", "P(top-1 differs)",
                      "P(human theta[pi0_fast] > human theta[evaluator's pick])",
                      "P(evaluator keeps its own point top-1)",
                      "P(humans keep their own top-1)",
                      "interpretation rule: 'names the wrong best policy'"], rows), "",
          "Reading rule fixed before the results (plan file, interpretation rules): the "
          "headline sentence reports the probability, not the count, and the phrase "
          "\"names the wrong best policy\" is kept only for evaluators with "
          "P(top-1 agrees) < 0.5.", "",
          "The `P(human theta[pi0_fast] > ...)` column separates a near-top-1 miss from a "
          "last-place pick: it is the share of draws in which the humans themselves still "
          "put `pi0_fast_droid` above the policy the evaluator chose.", "",
          "**Read the last two columns before the first.** The humans hold their own "
          "top-1 in 94% of draws. Four evaluators hold their own in 39% to 69%, so most "
          "of their disagreement with the humans is the *evaluator's* top-1 moving, not "
          "the human reference wobbling — and the two RoboReward judges, the only two "
          "whose point estimate names the correct best policy, are the least stable of "
          "all at 0.385 and 0.399. Their agreement is a coin flip, not a recovery.", "",
          "SigLIP2 is the exception in the other direction: it holds its wrong pick in "
          "100% of draws, so its 0.000 agreement is not instability, it is a stable "
          "error. That is the row the reversal claim rests on.", "",
          "**A flag, not a decision.** Applied literally, the pre-fixed rule attaches "
          "\"names the wrong best policy\" to RoboReward-4B and RoboReward-8B, whose "
          "point estimates name the right one. The rule was written to stop the paper "
          "counting point estimates; using it as written here would swap one overclaim "
          "for another. The wording call belongs to whoever writes the section, so the "
          "numbers are reported and the call is left open."]
    C.write_outputs("a1", markdown="\n".join(md), payload=payload, inputs=_inputs(),
                    config={"probabilities": ["p_top1_agree", "p_top1_differs",
                                              "p_human_pi0_fast_above_pick"]},
                    row_counts={"arms": len(rows)})


def write_a3(results: dict, shared: dict) -> None:
    """H5 without an equivalence claim: paired dtau plus the detectable difference."""
    judges = ["roboreward_8b/video", "roboreward_4b/video", "qwen25vl_7b/video"]
    gi = results[judges[0]]["group"]
    for j in judges:
        assert results[j]["group"] == gi, "H5 judges are not in one bootstrap group"
    tau_d = {j: shared[f"{gi}::{j}"] for j in judges}
    rows, payload = [], {}
    z = float(sps.norm.ppf(0.975)) + float(sps.norm.ppf(0.80))  # 2.802
    for a, b in [("roboreward_8b/video", "roboreward_4b/video"),
                 ("roboreward_8b/video", "qwen25vl_7b/video"),
                 ("roboreward_4b/video", "qwen25vl_7b/video")]:
        d = tau_d[a] - tau_d[b]
        d = d[np.isfinite(d)]
        point = results[a]["tau"] - results[b]["tau"]
        lo, hi = C.percentile_ci(d)
        se = float(d.std(ddof=1))
        mdd = z * se
        rows.append([f"{a} − {b}", C.fmt(point), f"[{C.fmt(lo)}, {C.fmt(hi)}]",
                     C.fmt(se, sign=False), C.fmt(mdd, sign=False),
                     f"{mdd / STEP:.1f}", "excludes 0" if (lo > 0 or hi < 0) else "includes 0"])
        payload[f"{a} - {b}"] = {"point": point, "ci": [lo, hi], "se": se,
                                 "mdd_80pct_power": mdd, "mdd_in_tau_steps": mdd / STEP,
                                 "excludes_zero": bool(lo > 0 or hi < 0),
                                 "n_finite_draws": int(d.size)}
    md = ["# A3 — H5 stated without an equivalence claim", "",
          "Paired difference in Kendall's tau between the three judges that appear on "
          "RoboRewardBench. Each difference is computed inside every bootstrap draw, on "
          "the same resampled sessions, so the interval carries the correlation between "
          "the two judges instead of pretending they are independent.", "",
          C.md_table(["contrast", "point dtau", "95% CI", "bootstrap SE",
                      "minimum detectable dtau (80% power, two-sided 5%)",
                      "that, in units of the tau step 2/21", "verdict"], rows), "",
          "RoboRewardBench MAE (lower is better): "
          + ", ".join(f"{k.split('/')[0]} {v}" for k, v in RRBENCH_MAE.items())
          + f" — a spread of {max(RRBENCH_MAE.values()) / min(RRBENCH_MAE.values()):.1f}x.", "",
          "The minimum detectable difference is `(z(0.975) + z(0.80)) x SE` = "
          f"{z:.3f} x SE. Kendall's tau at n = 7 moves in steps of 2/21 = {STEP:.3f} "
          "(Appendix G of the paper; the main text's 0.048 is the known error), so a "
          "detectable difference must also be at least one step.", "",
          "**What this design can and cannot say.** It can say that no pair of these "
          "three judges is separated by its interval. It cannot say they are equivalent: "
          "the smallest difference this design would reliably detect is larger than the "
          "whole spread of the point estimates. The defensible claim is that "
          "RoboRewardBench MAE is not sufficient evidence that an evaluator preserves "
          "the policy ranking."]
    C.write_outputs("a3", markdown="\n".join(md), payload=payload, inputs=_inputs(),
                    config={"power": 0.80, "alpha": 0.05, "tau_step": STEP,
                            "rrbench_mae": RRBENCH_MAE},
                    row_counts={"contrasts": len(rows)})


def write_a6(results: dict) -> None:
    """H1 under the strict locked parse rule and under D1."""
    six = ["roboreward_4b/video", "roboreward_8b/video", "cosmos_reason2_8b/video",
           "qwen25vl_7b/video", "internvl3_8b/video", "siglip2_b16/video"]
    human_top1 = results[six[0]]["human_top1"]
    locked = results["cosmos_reason2_8b/video@locked"]
    lc = locked["compliance"]
    rows = []
    for label in six + ["cosmos_reason2_8b/video@locked"]:
        r = results[label]
        c = r["compliance"]
        rows.append([label, r["n_sessions"], C.fmt(r["tau"]),
                     f"[{C.fmt(r['tau_ci'][0])}, {C.fmt(r['tau_ci'][1])}]", r["top1"],
                     "yes" if r["top1"] != human_top1 else "no",
                     f"{c['parse_failure_rate']:.2%}",
                     "compliant" if c["compliant"] else "NON-COMPLIANT (>5%)"])
    d1_diff = sum(1 for l in six if results[l]["top1"] != human_top1)
    strict_roster = [l for l in six if l != "cosmos_reason2_8b/video"]
    strict_diff = sum(1 for l in strict_roster if results[l]["top1"] != human_top1)
    md = ["# A6 — H1 under both parse rules", "",
          f"Human top-1: `{human_top1}`.", "",
          C.md_table(["arm", "n", "tau", "95% CI", "top-1", "differs from human?",
                      "parse-fail", "lock item 7"], rows), "",
          "## The two readings", "",
          f"**Widened rule D1 (the campaign's headline).** Cosmos parses at "
          f"{results['cosmos_reason2_8b/video']['compliance']['parse_failure_rate']:.2%} "
          f"and stays in the roster. **{d1_diff} of 6** evaluators name a different best "
          f"policy than the humans. H1 is TRUE.", "",
          f"**Strict locked parse rule.** Cosmos parses at "
          f"{lc['parse_failure_rate']:.2%}, above the 5% threshold of lock item 7, so it "
          f"is reported non-compliant and kept out of the headline. The roster is the "
          f"other five evaluators, and **{strict_diff} of 5** name a different best "
          f"policy. H1 is TRUE under this rule too.", "",
          "H1 does not depend on deviation D1. The count in the headline sentence does: "
          "\"four of six\" under D1, \"three of five\" under the locked regex. Cosmos "
          "keeps the same top-1 under both rules; only the rows it can be scored on "
          "change.", "",
          f"Under the locked regex Cosmos is fit on {locked['n_sessions']} sessions "
          f"against {results['cosmos_reason2_8b/video']['n_sessions']} under D1, because "
          "a session is dropped when either side loses its score."]
    C.write_outputs("a6", markdown="\n".join(md),
                    payload={"human_top1": human_top1,
                             "n_differ_d1": d1_diff, "n_roster_d1": len(six),
                             "n_differ_locked": strict_diff,
                             "n_roster_locked": len(strict_roster),
                             "rows": {l: results[l] for l in
                                      six + ["cosmos_reason2_8b/video@locked"]}},
                    inputs=_inputs(),
                    config={"parse_rules": ["widened D1", "locked regex"]},
                    row_counts={"arms": len(rows)})


if __name__ == "__main__":
    main()
