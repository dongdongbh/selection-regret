"""Aggregate the LLM-as-a-Verifier appendix arm with the campaign's own code.

Unregistered seventh judge, appendix only, never in
the headline roster.

Why this script exists rather than `rj_aggregate_parallel.py`: that path drives
`robojudge.judge.cli aggregate`, which loops the roster in `configs/judges.yaml`
-- a file frozen at sha256 01afeded... by the lock.  Adding a judge to it would
change a frozen artefact.  The statistics themselves need no roster: they take a
plain ``episode_id -> score`` dict.  So this calls the same library functions,
with the same imported constants (SEED 20260802, 10,000 draws, ridge 1e-6), and
`configs/judges.yaml` stays byte-identical.  Same code, same seed, same draws.

    python scripts/llmv_aggregate.py [--tag llmv-2026-09-04]

Writes runs/judge/<tag>/agreement/appendix_llmv.json and prints the tables.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from robojudge.judge import aggregate as aggmod  # noqa: E402
from robojudge.review import core as C  # noqa: E402

JUDGE = "llmv_qwen35_9b"
ARM = "video"
# The comparator named in the outcome rule: the campaign's best judge, and one
# of only two that recover the human top-1.
BASELINE = ("full-2026-08", "roboreward_4b", "video")
W = {"A": 1.0, "TIE": 0.5, "B": 0.0}


def decisiveness(induced, sessions, rng):
    """A5, reproduced from scripts/review_a5.py lines 51-74 verbatim in effect."""
    human = dict(zip(sessions.session_ids,
                     [p for _, _, _, p in sessions.rows]))
    hj = np.array([W[human[s]] for s in induced.session_ids])
    jj = np.array([W[p] for p in induced.preference])
    n = hj.size
    credit = 1.0 - np.abs(hj - jj)
    judge_nontie = jj != 0.5
    both = judge_nontie & (hj != 0.5)
    boot = np.array([credit[rng.integers(0, n, n)].mean() for _ in range(2000)])
    return {
        "n_sessions": int(n),
        "non_tie_rate": float(judge_nontie.mean()),
        "non_tie_rate_ci": C.wilson_ci(int(judge_nontie.sum()), n),
        "accuracy_ties_half": float(credit.mean()),
        "accuracy_ties_half_ci": C.percentile_ci(boot),
        "accuracy_given_judge_non_tie":
            float(credit[judge_nontie].mean()) if judge_nontie.any() else float("nan"),
        "accuracy_both_non_tie":
            float((hj[both] == jj[both]).mean()) if both.any() else float("nan"),
        "accuracy_both_non_tie_ci":
            C.wilson_ci(float((hj[both] == jj[both]).sum()), int(both.sum()))
            if both.any() else (float("nan"), float("nan")),
        "n_both_non_tie": int(both.sum()),
    }


def repeat_readability(tag, judge, arm):
    """Parse rate at the level the framework actually fails at: the repeat.

    An episode's score is the mean over the repeats that produced a readable
    scale letter, so an episode counts as parsed if ANY of its K repeats did.
    That hides the real rate: a repeat can return no letter at all, and on the
    first episodes some did.  The campaign's `parse_failure_rate` is the
    episode-level rate and is reported as usual; this is the call-level one
    beside it, which is the honest denominator for a repeated-sampling judge.
    """
    base = (REPO / "runs" / "judge" / tag / judge / arm)
    n_ep = n_calls = n_readable = 0
    hist = {}
    n_multi = n_identical = 0
    spreads = []
    for shard in sorted(base.glob("shard-*")):
        if not (shard / "manifest.json").is_file():
            continue
        with open(shard / "scores.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                per = (r.get("extra") or {}).get("per_rep_scores")
                if per is None:
                    continue
                n_ep += 1
                n_calls += len(per)
                vals = [v for v in per if v is not None]
                n_readable += len(vals)
                hist[len(vals)] = hist.get(len(vals), 0) + 1
                # Does repeating the verification actually do anything here?
                # The score is the expectation at the answer position, which is
                # fixed once the generated prefix up to `<c1>` is fixed.  When
                # the model opens with the tag every time, all repeats return
                # the SAME number and K > 1 buys nothing.  Worth measuring,
                # because repeated evaluation is one of the paper's three
                # scaling axes.
                if len(vals) > 1:
                    n_multi += 1
                    spreads.append(max(vals) - min(vals))
                    if max(vals) - min(vals) == 0.0:
                        n_identical += 1
    spreads.sort()
    return {
        "episodes": n_ep,
        "verifier_calls": n_calls,
        "calls_with_a_readable_letter": n_readable,
        "call_level_parse_failure_rate":
            (1 - n_readable / n_calls) if n_calls else None,
        "episodes_by_readable_repeat_count": dict(sorted(hist.items())),
        "episodes_with_more_than_one_readable_repeat": n_multi,
        "of_those_all_repeats_identical": n_identical,
        "of_those_fraction_identical":
            (n_identical / n_multi) if n_multi else None,
        "repeat_spread_median": spreads[len(spreads) // 2] if spreads else None,
        "repeat_spread_max": spreads[-1] if spreads else None,
    }


def sdt(scores, index_dir, seed=20260901, n_boot=2000):
    """d' and criterion against `binary_success`.

    d_a follows our earlier signal-detection check: AUC by rank sum (Mann-
    Whitney with mid-ranks, so ties are handled), then d_a = sqrt(2)*z(AUC),
    with the CI carried through the same monotone transform.  Seed 20260901 and
    2,000 draws are that script's, NOT the campaign's 20260802/10,000 -- kept
    so this row is comparable with the six judges it already reported.

    CRITERION IS AN ADDITION.  That earlier check never computes one.  A criterion needs an
    operating point, and the only non-arbitrary one is each judge's own scale
    midpoint: 0.5 for a [0,1] progress score, 3 for a 1-5 progress label.  That
    is the point the published scale itself calls neutral, so it is comparable
    across judges without fitting anything to the labels.
    """
    from scipy.stats import norm, rankdata

    eps = {}
    with open(Path(index_dir) / "episodes.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                eps[r["episode_id"]] = (r["session_id"], r["binary_success"])

    ids = [e for e, v in scores.items()
           if v is not None and e in eps and eps[e][1] is not None]
    x = np.array([scores[e] for e in ids], dtype=float)
    y = np.array([eps[e][1] for e in ids], dtype=float)
    sess = np.array([eps[e][0] for e in ids])

    def auc_of(xx, yy):
        pos, neg = xx[yy > 0.5], xx[yy <= 0.5]
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        r = rankdata(np.concatenate([pos, neg]))
        return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                     / (len(pos) * len(neg)))

    a = auc_of(x, y)
    uniq = np.unique(sess)
    by = {s: np.where(sess == s)[0] for s in uniq}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = uniq[rng.integers(0, len(uniq), len(uniq))]
        sel = np.concatenate([by[s] for s in pick])
        draws.append(auc_of(x[sel], y[sel]))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])

    mid = 0.5 * (x.min() + x.max()) if x.max() > x.min() else x.max()
    hit = float((x[y > 0.5] > mid).mean()) if (y > 0.5).any() else float("nan")
    fa = float((x[y <= 0.5] > mid).mean()) if (y <= 0.5).any() else float("nan")

    def z(p):  # clamp so a 0 or 1 rate does not become infinite
        n = len(x)
        return float(norm.ppf(min(max(p, 1.0 / (2 * n)), 1 - 1.0 / (2 * n))))

    return {
        "n_episodes": len(ids),
        "n_success": int((y > 0.5).sum()),
        "auc": a,
        "auc_ci": [float(lo), float(hi)],
        "d_prime_da": math.sqrt(2) * float(norm.ppf(a)),
        "d_prime_ci": [math.sqrt(2) * float(norm.ppf(lo)),
                       math.sqrt(2) * float(norm.ppf(hi))],
        "criterion_operating_point": float(mid),
        "hit_rate": hit,
        "false_alarm_rate": fa,
        "criterion_c": -0.5 * (z(hit) + z(fa)),
        "seed": seed,
        "n_bootstrap": n_boot,
        "note": ("d_a and its CI follow our earlier signal-detection check exactly; the "
                 "criterion is an addition, taken at the judge's own scale "
                 "midpoint"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="llmv-2026-09-04")
    # --judge/--arm exist so this script can be pointed at a CAMPAIGN arm and
    # asked to reproduce a published number.  That is the check that the
    # statistics here really are the campaign's statistics.
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--arm", default=ARM)
    ap.add_argument("--n-draws", type=int, default=C.N_BOOTSTRAP)
    args = ap.parse_args()

    sessions = C.load_sessions()
    human = sessions.human()

    judge, arm = args.judge, args.arm
    scores, stats = C.arm_scores(args.tag, judge, arm)
    induced = C.arm_preferences(scores, sessions)
    comp = aggmod.compliance(stats)

    base_scores, base_stats = C.arm_scores(*BASELINE)
    base_ind = C.arm_preferences(base_scores, sessions)

    clean = C.read_clean_ids()
    clean_scores, clean_stats = C.arm_scores(args.tag, judge, arm,
                                             clean_ids=clean)
    clean_ind = C.arm_preferences(clean_scores, sessions)

    # Same resample stream, or the intervals are not comparable.  Checked.
    same_stream = C.group_key(human, induced) == C.group_key(human, base_ind)
    print(f"paired-session index identical to {BASELINE[1]}: {same_stream}")
    if not same_stream:
        print("  -> the two arms are NOT on one bootstrap stream; the paired "
              "difference below would be meaningless, so it is skipped")

    label = f"{judge}/{arm}"
    arms = [C.ArmSpec(label, induced, stats)]
    if same_stream and label != "roboreward_4b/video":
        arms.append(C.ArmSpec("roboreward_4b/video", base_ind, base_stats))
    g = C.group_bootstrap(human, arms, n_draws=args.n_draws)

    out = {"tag": args.tag, "judge": judge, "arm": arm,
           "n_draws": g.n_draws, "seed": g.seed,
           "n_sessions_paired": g.n_sessions,
           "same_resample_stream_as_roboreward_4b": same_stream,
           "compliance": comp, "collect_stats": stats}

    h_top = C.top1_rows(g.human_draws)
    h_point_top = int(np.argmax(g.human_point))
    for label in g.labels:
        d = g.arm_draws[label]
        p = g.arm_point[label]
        tau = C.tau_rows(g.human_draws, d)
        j_top = C.top1_rows(d)
        pick = C.POLICIES.index(C.top1(p))
        out[label] = {
            "tau_point": float(C.tau_rows(g.human_point[None, :], p[None, :])[0]),
            "tau_ci": C.percentile_ci(tau),
            "top1": C.top1(p),
            "p_top1_agree": float((h_top == j_top).mean()),
            "p_judge_keeps_its_own_top1": float((j_top == pick).mean()),
            "p_human_keeps_its_own_top1": float((h_top == h_point_top).mean()),
        }

    # ------------------------------------------------------------------
    # The outcome rule: a PAIRED interval on the difference in
    # P(agrees with human top-1), on the SAME draws for both arms.
    #
    # A paired interval needs both arms on one resample stream, and
    # `group_bootstrap` refuses to group them otherwise.  They will not share one
    # by default: this judge drops the few episodes where no repeat returned a
    # readable letter, roboreward_4b drops none, so the paired-session indices
    # differ.  The fix is to compare on the episodes BOTH arms scored -- restrict
    # both, then induce -- which is the honest common ground, reported with its
    # own n and with each arm's tau on that same subset.
    # ------------------------------------------------------------------
    if label != "roboreward_4b/video":
        common = {e for e, v in scores.items() if v is not None}
        common &= {e for e, v in base_scores.items() if v is not None}
        a_ind = C.arm_preferences(aggmod.restrict_scores(scores, common),
                                  sessions)
        b_ind = C.arm_preferences(aggmod.restrict_scores(base_scores, common),
                                  sessions)
        paired_ok = C.group_key(human, a_ind) == C.group_key(human, b_ind)
        out["outcome_rule"] = {
            "statistic": "P(agrees with human top-1), LLMV minus roboreward_4b",
            "restricted_to_episodes_both_arms_scored": len(common),
            "episodes_dropped_from_llmv":
                sum(1 for v in scores.values() if v is None),
            "episodes_dropped_from_roboreward_4b":
                sum(1 for v in base_scores.values() if v is None),
            "shares_one_resample_stream_after_restriction": bool(paired_ok),
        }
        if paired_ok:
            gp = C.group_bootstrap(
                human, [C.ArmSpec("llmv", a_ind, stats),
                        C.ArmSpec("rr4b", b_ind, base_stats)],
                n_draws=args.n_draws)
            ht = C.top1_rows(gp.human_draws)
            a = (C.top1_rows(gp.arm_draws["llmv"]) == ht).astype(float)
            b = (C.top1_rows(gp.arm_draws["rr4b"]) == ht).astype(float)
            lo, hi = C.percentile_ci(a - b)
            out["outcome_rule"].update({
                "n_sessions_paired": gp.n_sessions,
                "p_llmv": float(a.mean()),
                "p_roboreward_4b": float(b.mean()),
                "point": float(a.mean() - b.mean()),
                "ci": [lo, hi],
                "excludes_zero": bool(lo > 0 or hi < 0),
                "beats_roboreward_4b": bool(lo > 0),
                "tau_llmv_on_common": float(C.tau_rows(
                    gp.human_point[None, :], gp.arm_point["llmv"][None, :])[0]),
                "tau_roboreward_4b_on_common": float(C.tau_rows(
                    gp.human_point[None, :], gp.arm_point["rr4b"][None, :])[0]),
            })
            # The percentile interval on (a - b) is coarse by construction: per
            # draw the difference is -1, 0 or +1, so the 2.5/97.5 bounds are
            # -1 and +1 unless one arm wins in over 97.5% of draws.  The paired
            # information actually lives in the DISCORDANT draws -- the ones
            # where exactly one arm recovered the human top-1 -- so those are
            # counted directly, which is what makes the outcome rule decidable.
            both = float(((a == 1) & (b == 1)).mean())
            neither = float(((a == 0) & (b == 0)).mean())
            only_a = int(((a == 1) & (b == 0)).sum())
            only_b = int(((a == 0) & (b == 1)).sum())
            disc = only_a + only_b
            share = (only_a / disc) if disc else float("nan")
            lo_d, hi_d = (C.wilson_ci(only_a, disc) if disc
                          else (float("nan"), float("nan")))
            out["outcome_rule"]["paired_draws"] = {
                "both_recover_human_top1": both,
                "neither_recovers": neither,
                "only_llmv_recovers": only_a,
                "only_roboreward_4b_recovers": only_b,
                "discordant_draws": disc,
                "share_of_discordant_won_by_llmv": share,
                "share_ci": [lo_d, hi_d],
                "llmv_better_at_95pct": bool(disc and lo_d > 0.5),
                "roboreward_4b_better_at_95pct": bool(disc and hi_d < 0.5),
                "note": ("bootstrap draws are not independent observations, so "
                         "read this as the campaign reads its own paired "
                         "draws: a description of how often the two arms "
                         "disagree and which way, not a hypothesis test"),
            }

    rng = np.random.default_rng(C.SEED)
    out["decisiveness"] = decisiveness(induced, sessions, rng)
    out["decisiveness_roboreward_4b"] = decisiveness(base_ind, sessions,
                                                     np.random.default_rng(C.SEED))
    out["sdt"] = sdt(scores, C.INDEX_DIR)
    out["repeat_readability"] = repeat_readability(args.tag, judge, arm)

    cg = C.group_bootstrap(human, [C.ArmSpec("clean", clean_ind, clean_stats)],
                           n_draws=args.n_draws)
    ct = C.tau_rows(cg.human_draws, cg.arm_draws["clean"])
    out["clean_subset"] = {
        "n_sessions_paired": cg.n_sessions,
        "tau_point": float(C.tau_rows(cg.human_point[None, :],
                                      cg.arm_point["clean"][None, :])[0]),
        "tau_ci": C.percentile_ci(ct),
        "top1": C.top1(cg.arm_point["clean"]),
        "note": ("lock item 6 twin.  The clean split is defined by RoboReward's "
                 "training set and has no bearing on this framework, which "
                 "trains nothing; reported because the campaign reports it."),
    }

    d = REPO / "runs" / "judge" / args.tag / "agreement"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"appendix_{judge}_{arm}.json").write_text(json.dumps(out, indent=2,
                                                     sort_keys=True) + "\n")
    print(json.dumps(out, indent=2, sort_keys=True))
    print(f"\nwrote {d}/appendix_{judge}_{arm}.json")


if __name__ == "__main__":
    main()
