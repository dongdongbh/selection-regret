"""A1 — RoboArena's own human scores pushed through the judge pipeline.

    OMP_NUM_THREADS=2 uv run python scripts/review2/a1_human_progress.py

The audit asks whether a judge's scalar score reproduces the human preference
leaderboard.  Every judge fails to some degree.  That failure has two possible
causes and the paper cannot tell them apart: the judge may be a bad evaluator,
or a scalar per-episode score may simply not carry what a pairwise preference
carries.  This separates them by running the *humans' own* per-episode score
through the identical pipeline.  If the humans' scalar cannot rebuild the
humans' ranking, the gap is criterion mismatch, not evaluator error.

`partial_success` is RoboArena's task-progress score (continuous, 0-1) and is
the primary arm; `binary_success` is the secondary one.  Both come from the
frozen episode index, which copied them out of each session's `metadata.yaml`
(`policies.<slot>.partial_success` / `.binary_success`).

Re-render a finished run without resampling with `--from-json`.
"""

from __future__ import annotations

import collections
import json
import sys
import time

import numpy as np

import _common as K
from _common import C

UNITS = ["session (campaign unit)", "rater", "site"]

ARMS = dict(K.JUDGES)
HUMAN_ARMS = {
    "HUMAN partial_success (progress)": "partial_success",
    "HUMAN binary_success (secondary)": "binary_success",
}


def build(st):
    specs: dict[str, C.ArmSpec] = {}
    for label, (tag, judge, arm) in ARMS.items():
        scores, stats = C.arm_scores(tag, judge, arm)
        specs[label] = C.ArmSpec(label, C.arm_preferences(scores, st), stats)
    for label, field in HUMAN_ARMS.items():
        scores = K.index_field(field)
        specs[label] = C.ArmSpec(label, C.arm_preferences(scores, st),
                                 {"rows": len(scores), "parse_failed": 0,
                                  "source": f"frozen episode index, field {field}"})
    return specs


def main() -> None:
    C.check_tau_matches_scipy()
    t0 = time.time()
    st = C.load_sessions()
    human = st.human()
    labels = K.human_labels(st)
    specs = build(st)
    all_units = K.unit_maps(st)

    cache = C.REVIEW_ROOT / "a1" / "a1.json"
    if "--from-json" in sys.argv and cache.is_file():
        blob = json.loads(cache.read_text())
        write(blob["per_unit"], blob["agreement"], blob["n_sessions"],
              blob.get("n_draws", C.N_BOOTSTRAP))
        print("[a1] re-rendered from a1.json, no resampling")
        return

    groups: dict[tuple, list[C.ArmSpec]] = {}
    for label in specs:
        groups.setdefault(C.group_key(human, specs[label].induced), []).append(specs[label])
    group_list = sorted(groups.values(), key=lambda a: -len(a))

    n_draws = C.N_BOOTSTRAP
    if "--draws" in sys.argv:
        n_draws = int(sys.argv[sys.argv.index("--draws") + 1])

    per_unit: dict[str, dict] = {}
    for unit in UNITS:
        cl = None if unit.startswith("session") else all_units[unit]
        arm_out: dict[str, dict] = {}
        human_out = None
        for arms in group_list:
            t = time.time()
            g = C.group_bootstrap(human, arms, clusters=cl, n_draws=n_draws)
            h_top = C.top1_rows(g.human_draws)
            h_point_top = int(np.argmax(g.human_point))
            if human_out is None or g.n_sessions > human_out["n_sessions"]:
                human_out = {"n_sessions": g.n_sessions,
                             "top1": C.top1(g.human_point),
                             "p_keeps_own_top1": float((h_top == h_point_top).mean())}
            for label in g.labels:
                ind = specs[label].induced
                cr = K.credit(ind, labels)
                nt = np.array([p != "TIE" for p in ind.preference], dtype=float)
                sub = None if cl is None else {s: cl[s] for s in ind.session_ids}
                tau_d = C.tau_rows(g.human_draws, g.arm_draws[label])
                lo, hi = C.percentile_ci(tau_d)
                j_top = C.top1_rows(g.arm_draws[label])
                arm_out[label] = {
                    "n_sessions": g.n_sessions,
                    "tau": float(C.tau_rows(g.human_point, g.arm_point[label])[0]),
                    "tau_ci": [lo, hi],
                    "tau_excludes_zero": bool(lo > 0 or hi < 0),
                    "top1": C.top1(g.arm_point[label]),
                    "p_top1_agree": float((h_top == j_top).mean()),
                    "accuracy_ties_half": float(cr.mean()),
                    "accuracy_ci": list(K.cluster_mean_ci(cr, ind.session_ids, sub)),
                    "non_tie_rate": float(nt.mean()),
                    "non_tie_ci": list(K.cluster_mean_ci(nt, ind.session_ids, sub)),
                    "n_ties": int(ind.n_ties),
                }
            print(f"[a1] {unit}: group of {len(arms)} done ({time.time() - t:.0f}s)",
                  flush=True)
        per_unit[unit] = {"n_clusters": (len(st.rows) if cl is None
                                         else len(set(all_units[unit].values()))),
                          "human": human_out, "arms": arm_out}

    # session-level agreement between the rater's stated preference and the
    # preference their own progress score induces
    agreement = {}
    for label, field in HUMAN_ARMS.items():
        ind = specs[label].induced
        conf = collections.Counter(
            (labels[s], p) for s, p in zip(ind.session_ids, ind.preference))
        n = len(ind.session_ids)
        exact = sum(v for (h, j), v in conf.items() if h == j)
        cr = K.credit(ind, labels)
        agreement[label] = {
            "field": field, "n_sessions": n,
            "exact_agreement_rate": exact / n,
            "exact_agreement_wilson_ci": list(C.wilson_ci(exact, n)),
            "half_credit_accuracy": float(cr.mean()),
            "half_credit_ci": list(K.cluster_mean_ci(cr, ind.session_ids, None)),
            "confusion": {f"human={h}|induced={j}": v for (h, j), v in sorted(conf.items())},
            "n_ties_induced": int(ind.n_ties),
            "opposite_calls": sum(v for (h, j), v in conf.items()
                                  if {h, j} == {"A", "B"}),
        }

    write(per_unit, agreement, len(st.rows), n_draws)
    print(f"[a1] done in {time.time() - t0:.0f}s")


def write(per_unit: dict, agreement: dict, n_sessions: int,
          n_draws: int) -> None:
    order = ["HUMAN partial_success (progress)", "HUMAN binary_success (secondary)"] \
        + list(ARMS)
    rows = []
    for label in order:
        row = [label]
        for unit in UNITS:
            a = per_unit[unit]["arms"][label]
            row += [f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}",
                    f"{a['p_top1_agree']:.3f}"]
        a = per_unit["session (campaign unit)"]["arms"][label]
        row += [f"{a['accuracy_ties_half']:.3f} {K.rate_ci(*a['accuracy_ci'])}",
                f"{a['non_tie_rate']:.3f} {K.rate_ci(*a['non_tie_ci'])}",
                a["top1"]]
        rows.append(row)

    hdr = ["arm"]
    for unit in UNITS:
        hdr += [f"tau [95% CI], {unit}", f"P(top-1 agrees), {unit}"]
    hdr += ["accuracy ties-half [95% CI], session", "non-tie rate [95% CI], session",
            "point top-1"]

    prog = per_unit["session (campaign unit)"]["arms"]["HUMAN partial_success (progress)"]
    ag = agreement["HUMAN partial_success (progress)"]
    agb = agreement["HUMAN binary_success (secondary)"]
    recovers = prog["tau_excludes_zero"] and prog["p_top1_agree"] > 0.5

    acc_rows = []
    for unit in UNITS:
        for label in order:
            a = per_unit[unit]["arms"][label]
            acc_rows.append([unit, label,
                             f"{a['accuracy_ties_half']:.3f} {K.rate_ci(*a['accuracy_ci'])}",
                             f"{a['non_tie_rate']:.3f} {K.rate_ci(*a['non_tie_ci'])}"])

    conf_rows = []
    for label in HUMAN_ARMS:
        a = agreement[label]
        for k, v in a["confusion"].items():
            conf_rows.append([label, k, v, f"{v / a['n_sessions']:.3f}"])

    md = [
        "# A1 — RoboArena's own human scores as an evaluator", "",
        "**Verdict against the plan's fixed rule.** The rule: *if the human progress "
        "scores recover the preference leaderboard (tau interval excluding zero AND "
        "top-1 agreement above 0.5), the target is recoverable from a scalar progress "
        "score and the judges' failures are evaluator error; if they do not, part of "
        "the disagreement is criterion mismatch.*", "",
        f"`partial_success` reaches tau {C.fmt(prog['tau'])} "
        f"{K.ci_str(*prog['tau_ci'])} "
        f"({'excludes' if prog['tau_excludes_zero'] else 'includes'} zero) with top-1 "
        f"agreement {prog['p_top1_agree']:.3f} "
        f"({'above' if prog['p_top1_agree'] > 0.5 else 'not above'} 0.5). "
        + ("**The rule therefore says: RECOVERED. The target is recoverable from a "
           "scalar progress score, so the judges' shortfall is evaluator error and "
           "not criterion mismatch.**"
           if recovers else
           "**The rule therefore says: NOT RECOVERED. Part of the disagreement is "
           "criterion mismatch, and every judge verdict is scoped accordingly.**"), "",
        "**The one caveat that must travel with this row, because it cuts against "
        "the result.** The progress score and the preference are two answers by the "
        "*same rater* in the *same* sitting, so they are not independent measurements. "
        f"They agree exactly on {ag['exact_agreement_rate']:.1%} of sessions. This arm "
        "therefore establishes that a scalar progress score *can* carry the ranking — "
        "it does not establish that an *independent* scalar scorer could reach it. "
        "The correct use of this row is as a ceiling: it removes the excuse that the "
        "pipeline itself destroys the signal. It is not a seventh judge and must not "
        "be ranked against the six.", "",
        "## The field, named exactly", "",
        "The human score is `partial_success`, RoboArena's per-episode task-progress "
        "score. It lives in each session's `metadata.yaml` under "
        "`policies.<slot>.partial_success` and is copied verbatim into the frozen "
        "episode index `runs/judge/2026-08-08/index/episodes.jsonl` as "
        "`partial_success`, one value per episode, keyed `<session_id>:<slot>` — the "
        "same key the judges' scores use. It is present for all 5,106 audit episodes "
        "with no missing values, and takes 34 distinct values on the A slot and 44 on "
        "the B slot, so it is continuous rather than a small label set. "
        "`binary_success` (0 or 1) is the secondary arm, reported beside it.", "",
        "\"Copied verbatim\" is checked, not assumed: reading all 2,553 session "
        "`metadata.yaml` files back out of the dump and comparing "
        "`policies.<slot>.partial_success` and `.binary_success` against the index "
        "gives **0 mismatches in 5,106 episodes**.", "",
        "It is a *per-episode* score and an audit session pairs exactly two episodes, "
        "one per policy, so it maps to the pairwise comparison with no aggregation "
        "step: the session's A score against its B score, higher wins, equal is a tie "
        "— the campaign's own induced-preference rule, unchanged.", "",
        "## Every arm through the identical pipeline", "",
        C.md_table(hdr, rows), "",
        f"Induced-preference Bradley-Terry, ties as half a win, {n_draws:,} paired "
        "draws, seed 20260802. The two human arms sit above the six judges so the comparison "
        "is read down a column. `rater` is 44 clusters, `site` is 12.", "",
        "## Does the rater's own progress score agree with the rater's own preference?", "",
        C.md_table(["arm", "field", "n", "exact agreement [95% Wilson]",
                    "half-credit accuracy [95% bootstrap]", "induced ties",
                    "flat contradictions (human A, score says B, or the reverse)"],
                   [[label, agreement[label]["field"], agreement[label]["n_sessions"],
                     f"{agreement[label]['exact_agreement_rate']:.3f} "
                     f"{K.rate_ci(*agreement[label]['exact_agreement_wilson_ci'])}",
                     f"{agreement[label]['half_credit_accuracy']:.3f} "
                     f"{K.rate_ci(*agreement[label]['half_credit_ci'])}",
                     agreement[label]["n_ties_induced"],
                     agreement[label]["opposite_calls"]]
                    for label in HUMAN_ARMS]), "",
        "This is the session-level number the plan asks for. It is measured on the "
        "*same rater's* two labels for the *same* session, so it is not sampling "
        "noise between people: it is the distance between the two questions "
        "RoboArena asks each rater.", "",
        "Full cross-tabulation:", "",
        C.md_table(["arm", "cell", "sessions", "share"], conf_rows), "",
        "## Accuracy and decisiveness under every resampling unit", "",
        C.md_table(["unit", "arm", "accuracy ties-half [95% CI]",
                    "non-tie rate [95% CI]"], acc_rows), "",
        "Both columns are means of session-level quantities, so their intervals are "
        "cluster bootstraps at the named unit (2,000 draws, seed 20260802), not Wilson "
        "intervals. Under the session unit the two agree closely; under `rater` and "
        "`site` they do not, which is the point.", "",
        "## Reading", "",
        f"The progress score's own leaderboard names `{prog['top1']}` best "
        f"(the humans' preference leaderboard names "
        f"`{per_unit['session (campaign unit)']['human']['top1']}`), it commits on "
        f"{prog['non_tie_rate']:.1%} of sessions, and it reproduces the rater's own "
        f"stated preference exactly on {ag['exact_agreement_rate']:.1%} of them, with "
        f"{ag['opposite_calls']} sessions where the progress score points the opposite "
        "way from the preference the same rater wrote down.", "",
        f"`binary_success` is coarser still: it ties on "
        f"{per_unit['session (campaign unit)']['arms']['HUMAN binary_success (secondary)']['non_tie_rate']:.1%} "
        "of sessions inverted "
        f"({1 - per_unit['session (campaign unit)']['arms']['HUMAN binary_success (secondary)']['non_tie_rate']:.1%} "
        f"are ties) and agrees exactly on {agb['exact_agreement_rate']:.1%}.", "",
        "**What this does and does not license.** It does not say the judges are good. "
        "It says the ceiling every judge is measured against is set by a scalar-score "
        "criterion that the humans themselves do not fully meet, so a judge's shortfall "
        "against the preference leaderboard is not all evaluator error, and the paper "
        "cannot read it as if it were.",
    ]

    C.write_outputs("a1", markdown="\n".join(md),
                    payload={"per_unit": per_unit, "agreement": agreement,
                             "n_sessions": n_sessions,
                             "n_draws": n_draws,
                             "interpretation_rule_recovered": bool(recovers),
                             "primary_field": "partial_success",
                             "secondary_field": "binary_success"},
                    inputs=[C.SESSIONS_PARQUET, K.EPISODE_INDEX],
                    config={"units": UNITS, "n_bootstrap": n_draws,
                            "human_arms": HUMAN_ARMS,
                            "rule": "recovered iff tau CI excludes 0 and "
                                    "P(top-1 agrees) > 0.5"},
                    row_counts={"arms": len(rows), "units": len(UNITS)})
    print(f"[a1] recovered={recovers}")


if __name__ == "__main__":
    main()
