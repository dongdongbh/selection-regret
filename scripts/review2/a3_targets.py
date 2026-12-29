"""A3 — what each interval is an interval about, and what a wrong pick costs.

    OMP_NUM_THREADS=2 uv run python scripts/review2/a3_targets.py

Three things the reviewer asked for and the paper does not currently state.

1.  Every headline interval under five resampling schemes, with the inference
    target of each named in words.  A bootstrap over sessions and a bootstrap
    over raters answer different questions, and the paper prints one of them
    without saying which question it answered.
2.  The Bradley-Terry probability that the humans' best policy beats their
    second, which is the quantity a reader needs before treating "the human
    top-1" as a fact.
3.  Selection regret: if a judge picks the wrong policy, how much human
    strength was given up, where the pick sits in the human ranking, and how
    often the pick is the policy the humans put last.

Re-render a finished run with `--from-json`.
"""

from __future__ import annotations

import collections
import json
import sys
import time

import numpy as np

import _common as K
from _common import C

STEP = 2.0 / 21.0

ARMS: dict[str, tuple[str, str, str, bool]] = {
    "roboreward_4b/video":       ("full-2026-08", "roboreward_4b", "video", False),
    "roboreward_4b/video#clean": ("full-2026-08", "roboreward_4b", "video", True),
    "roboreward_8b/video":       ("full-2026-08", "roboreward_8b", "video", False),
    "roboreward_8b/video#clean": ("full-2026-08", "roboreward_8b", "video", True),
    "cosmos_reason2_8b/video":   ("full-2026-08", "cosmos_reason2_8b", "video", False),
    "qwen25vl_7b/video":         ("full-2026-08", "qwen25vl_7b", "video", False),
    "internvl3_8b/video":        ("full-2026-08", "internvl3_8b", "video", False),
    "siglip2_b16/video":         ("full-2026-08", "siglip2_b16", "video", False),
}
JUDGE_ARMS = [a for a in ARMS if not a.endswith("#clean")]

MAIN_UNITS = ["session (campaign unit)", "rater", "site"]

INFERENCE_TARGET = {
    "session (campaign unit)":
        "these raters, these sites, these tasks; a fresh random sample of "
        "comparison sessions drawn from the same pool. It assumes one session "
        "carries no information about the next, which is false whenever two "
        "sessions share a rater.",
    "rater":
        "a fresh sample of raters from the same population of raters, each "
        "bringing all of their own sessions. This is the target for any claim "
        "meant to hold for people other than the 44 who did the labelling.",
    "site":
        "a fresh sample of evaluation sites, each bringing all of its sessions. "
        "This is the target for any claim meant to hold at a laboratory that "
        "did not take part. With 12 sites, one holding over half the data, it "
        "is the coarsest unit this dataset can carry.",
    "leave-one-site-out":
        "the claim as it would read had that one site never participated. It is "
        "a sensitivity check on a single group, not a sampling target: the "
        "interval inside it is still a session bootstrap over what remains.",
    "drop-dominant-cluster":
        "the claim with the single group that supplies most of the data removed. "
        "It answers 'is this finding one rater's opinion?' and nothing wider.",
}


def subset(st: C.SessionTable, keep: set[str]) -> C.SessionTable:
    """The same session table with some sessions removed.

    `meta` is dropped because nothing downstream of here reads it; the rows are
    what `triples` and `human()` are built from.
    """
    return C.SessionTable(rows=[r for r in st.rows if r[0] in keep], meta={})


def load_scores() -> dict[str, dict[str, float | None]]:
    clean = C.read_clean_ids()
    out = {}
    for label, (tag, judge, arm, use_clean) in ARMS.items():
        scores, _ = C.arm_scores(tag, judge, arm,
                                 clean_ids=clean if use_clean else None)
        out[label] = scores
    return out


def one_config(st: C.SessionTable, scores: dict, clusters, n_draws: int,
               i1: int, i2: int) -> dict:
    """Every headline quantity under one resampling scheme."""
    human = st.human()
    specs = {label: C.ArmSpec(label, C.arm_preferences(s, st), {})
             for label, s in scores.items()}
    groups: dict[tuple, list[C.ArmSpec]] = {}
    for label in ARMS:
        groups.setdefault(C.group_key(human, specs[label].induced), []).append(specs[label])

    arms_out, human_out = {}, None
    for arms in sorted(groups.values(), key=lambda a: -len(a)):
        g = C.group_bootstrap(human, arms, clusters=clusters, n_draws=n_draws)
        h_top = C.top1_rows(g.human_draws)
        h_point_top = int(np.argmax(g.human_point))
        h_last = g.human_draws.argmin(axis=1)
        if human_out is None or g.n_sessions > human_out["n_sessions"]:
            win = 1.0 / (1.0 + np.exp(g.human_draws[:, i2] - g.human_draws[:, i1]))
            wlo, whi = C.percentile_ci(win)
            human_out = {
                "n_sessions": g.n_sessions,
                "top1": C.top1(g.human_point),
                "p_keeps_own_top1": float((h_top == h_point_top).mean()),
                "p_first_beats_second_point": float(
                    1.0 / (1.0 + np.exp(g.human_point[i2] - g.human_point[i1]))),
                "p_first_beats_second_ci": [wlo, whi],
                "theta": g.human_point.tolist(),
            }
        for label in g.labels:
            tau_d = C.tau_rows(g.human_draws, g.arm_draws[label])
            lo, hi = C.percentile_ci(tau_d)
            j_top = C.top1_rows(g.arm_draws[label])
            pick = C.POLICIES.index(C.top1(g.arm_point[label]))
            hrank = list(np.argsort(-g.human_point)).index(pick) + 1
            arms_out[label] = {
                "n_sessions": g.n_sessions,
                "tau": float(C.tau_rows(g.human_point, g.arm_point[label])[0]),
                "tau_ci": [lo, hi], "tau_width": hi - lo,
                "tau_excludes_zero": bool(lo > 0 or hi < 0),
                "top1": C.top1(g.arm_point[label]),
                "p_top1_agree": float((h_top == j_top).mean()),
                "p_judge_keeps_own_top1": float((j_top == pick).mean()),
                # --- selection regret -------------------------------------
                "human_theta_gap_winner_minus_pick": float(
                    g.human_point[h_point_top] - g.human_point[pick]),
                "human_rank_of_pick": int(hrank),
                "p_pick_is_human_last": float((h_last == pick).mean()),
                "pick_is_human_top1": bool(pick == h_point_top),
                "p_human_winner_above_pick": (
                    float("nan") if pick == h_point_top else float(
                        (g.human_draws[:, h_point_top] > g.human_draws[:, pick]).mean())),
                "n_undefined_tau_draws": int(np.isnan(tau_d).sum()),
            }
    return {"human": human_out, "arms": arms_out}


def main() -> None:
    C.check_tau_matches_scipy()
    t0 = time.time()
    n_draws = (int(sys.argv[sys.argv.index("--draws") + 1])
               if "--draws" in sys.argv else C.N_BOOTSTRAP)

    st = C.load_sessions()
    scores = load_scores()
    units = K.unit_maps(st)
    site_of = units["site"]
    rater_of = units["rater"]

    # the two policies the claim is about, fixed once from the frozen human
    # ranking so every scheme estimates the same quantity
    theta0 = C.group_bootstrap(st.human(), [C.ArmSpec(
        "roboreward_4b/video",
        C.arm_preferences(scores["roboreward_4b/video"], st), {})],
        n_draws=1).human_point
    order0 = np.argsort(-theta0)
    i1, i2 = int(order0[0]), int(order0[1])
    print(f"[a3] human #1 {C.POLICIES[i1]}, #2 {C.POLICIES[i2]}", flush=True)

    site_sizes = collections.Counter(site_of.values())
    rater_sizes = collections.Counter(rater_of.values())
    dom_site, dom_site_n = site_sizes.most_common(1)[0]
    dom_rater, dom_rater_n = rater_sizes.most_common(1)[0]

    cache = C.REVIEW_ROOT / "a3" / "a3.json"
    if "--from-json" in sys.argv and cache.is_file():
        b = json.loads(cache.read_text())
        write(b["configs"], b["meta"])
        print("[a3] re-rendered from a3.json, no resampling")
        return

    all_ids = set(st.session_ids)
    plan: list[tuple[str, str, C.SessionTable, dict | None]] = []
    for u in MAIN_UNITS:
        plan.append((u, u, st, None if u.startswith("session") else units[u]))
    for site, n in sorted(site_sizes.items(), key=lambda kv: -kv[1]):
        keep = {s for s in all_ids if site_of[s] != site}
        plan.append((f"leave-out site: {site} (−{n} sessions)",
                     "leave-one-site-out", subset(st, keep), None))
    keep = {s for s in all_ids if rater_of[s] != dom_rater}
    plan.append((f"drop dominant rater ({dom_rater_n} sessions, "
                 f"{dom_rater_n / len(all_ids):.1%})",
                 "drop-dominant-cluster", subset(st, keep), None))

    configs: dict[str, dict] = {}
    for name, kind, table, cl in plan:
        t = time.time()
        sub_scores = scores
        if len(table.rows) != len(st.rows):
            keep_eps = {f"{s}:{slot}" for s, _, _, _ in table.rows for slot in "AB"}
            sub_scores = {l: {e: v for e, v in s.items() if e in keep_eps}
                          for l, s in scores.items()}
        cl_sub = None if cl is None else {s: cl[s] for s, _, _, _ in table.rows}
        r = one_config(table, sub_scores, cl_sub, n_draws, i1, i2)
        r["kind"] = kind
        r["inference_target"] = INFERENCE_TARGET[kind]
        r["n_sessions_available"] = len(table.rows)
        configs[name] = r
        print(f"[a3] {name}: n={len(table.rows)} ({time.time() - t:.0f}s)", flush=True)

    meta = {
        "human_first": C.POLICIES[i1], "human_second": C.POLICIES[i2],
        "dominant_site": dom_site, "dominant_site_sessions": dom_site_n,
        "dominant_rater_sessions": dom_rater_n,
        "dominant_rater_is_inside_dominant_site": bool(
            len({site_of[s] for s in st.session_ids if rater_of[s] == dom_rater}) == 1),
        "dominant_rater_and_dominant_site_are_the_same_sessions": bool(
            {s for s in st.session_ids if rater_of[s] == dom_rater}
            == {s for s in st.session_ids if site_of[s] == dom_site}),
        "n_sites": len(site_sizes), "n_raters": len(rater_sizes),
        "site_sizes": dict(site_sizes.most_common()),
        "n_draws": n_draws, "n_sessions": len(st.rows),
        "loso_threshold": "none — all 12 sites are reported; the smallest leaves "
                          "2,552 of 2,553 sessions and the largest leaves 1,183, "
                          "so every site is feasible and none is omitted",
    }
    write(configs, meta)
    print(f"[a3] done in {time.time() - t0:.0f}s")


def write(configs: dict, meta: dict) -> None:
    main_names = [n for n, c in configs.items()
                  if c["kind"] in ("session (campaign unit)", "rater", "site",
                                   "drop-dominant-cluster")]
    loso_names = [n for n, c in configs.items() if c["kind"] == "leave-one-site-out"]

    def tau_table(names):
        rows = []
        for label in ARMS:
            row = [label]
            for n in names:
                a = configs[n]["arms"][label]
                row.append(f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}"
                           + ("" if a["tau_excludes_zero"] else " **0**"))
            rows.append(row)
        return C.md_table(["arm"] + names, rows)

    def top1_table(names):
        rows = []
        for label in ARMS:
            rows.append([label] + [f"{configs[n]['arms'][label]['p_top1_agree']:.3f}"
                                   for n in names])
        return C.md_table(["arm"] + names, rows)

    human_rows = []
    for n, c in configs.items():
        h = c["human"]
        human_rows.append([n, c["kind"], h["n_sessions"], h["top1"],
                           f"{h['p_keeps_own_top1']:.3f}",
                           f"{h['p_first_beats_second_point']:.3f} "
                           f"{K.rate_ci(*h['p_first_beats_second_ci'])}"])

    # widest unit per arm, over the three sampling units the plan names
    widest_rows, crossers = [], []
    for label in ARMS:
        w = {u: configs[u]["arms"][label]["tau_width"] for u in MAIN_UNITS}
        best = max(w, key=lambda u: w[u])
        a = configs[best]["arms"][label]
        excl = {u: configs[u]["arms"][label]["tau_excludes_zero"] for u in MAIN_UNITS}
        split = len(set(excl.values())) > 1
        if split:
            crossers.append(label)
        widest_rows.append([label, best, f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}",
                            f"{a['tau_width']:.3f}",
                            "excludes 0" if a["tau_excludes_zero"] else "includes 0",
                            "**yes — the sign of the claim depends on the unit**"
                            if split else "no"])

    regret_rows = []
    for label in JUDGE_ARMS:
        a = configs["session (campaign unit)"]["arms"][label]
        ar = configs["rater"]["arms"][label]
        regret_rows.append([
            label, a["top1"], a["human_rank_of_pick"],
            C.fmt(a["human_theta_gap_winner_minus_pick"]),
            ("n/a (the pick is the human top-1)" if a.get("pick_is_human_top1")
             else f"{a['p_human_winner_above_pick']:.3f}"),
            f"{a['p_pick_is_human_last']:.3f}",
            f"{ar['p_pick_is_human_last']:.3f}"])

    loso_span = []
    for label in ARMS:
        taus = [configs[n]["arms"][label]["tau"] for n in loso_names]
        los = [configs[n]["arms"][label]["tau_ci"][0] for n in loso_names]
        his = [configs[n]["arms"][label]["tau_ci"][1] for n in loso_names]
        flips = [n for n in loso_names
                 if not configs[n]["arms"][label]["tau_excludes_zero"]]
        loso_span.append([label, f"{C.fmt(min(taus))} to {C.fmt(max(taus))}",
                          f"{C.fmt(min(los))} to {C.fmt(max(his))}",
                          len(flips),
                          ", ".join(n.split(":")[1].split("(")[0].strip()
                                    for n in flips) or "none"])

    dom = [n for n, c in configs.items() if c["kind"] == "drop-dominant-cluster"][0]
    sess = configs["session (campaign unit)"]

    md = [
        "# A3 — inference target, human separation, and selection regret", "",
        "**Verdict against the plan's fixed rule.** The rule: *the headline table "
        "reports the widest of the resampling units for each claim and names the "
        "inference target; any claim that is significant under one unit and not "
        "another is stated that way in the abstract.*", "",
        (f"**{len(crossers)} headline claim(s) change status between units: "
         + ", ".join(f"`{c}`" for c in crossers) + ". Those must be stated as "
         "unit-dependent in the abstract.**") if crossers else
        "**No headline claim changes status between the three sampling units.**", "",
        f"The human ranking's own top-1 survives "
        f"{sess['human']['p_keeps_own_top1']:.3f} of session draws, "
        f"{configs['rater']['human']['p_keeps_own_top1']:.3f} of rater draws and "
        f"{configs['site']['human']['p_keeps_own_top1']:.3f} of site draws. The "
        f"Bradley-Terry probability that the humans' best policy "
        f"(`{meta['human_first']}`) beats their second (`{meta['human_second']}`) is "
        f"**{sess['human']['p_first_beats_second_point']:.3f}** "
        f"{K.rate_ci(*sess['human']['p_first_beats_second_ci'])} under the session "
        f"unit and {configs['rater']['human']['p_first_beats_second_point']:.3f} "
        f"{K.rate_ci(*configs['rater']['human']['p_first_beats_second_ci'])} under the "
        "rater unit. A coin flip is 0.5. The human leaderboard's first place is close "
        "to a tie, and every judge in the paper is scored against it.", "",
        (("**The loudest result here is about the humans, not the judges. Remove the "
          "dominant cluster and the human reference names a different best policy.** "
          f"With those {meta['dominant_site_sessions']} sessions gone the human top-1 "
          f"is `{configs[dom]['human']['top1']}`, not `{sess['human']['top1']}`, and "
          f"it survives only {configs[dom]['human']['p_keeps_own_top1']:.3f} of draws "
          f"against {sess['human']['p_keeps_own_top1']:.3f} on the full set. Every "
          "judge in this paper is scored against a first place that one person at one "
          "site decides. That belongs in the limitations section in those words.")
         if configs[dom]["human"]["top1"] != sess["human"]["top1"] else
         ("Removing the dominant cluster leaves the human top-1 unchanged at "
          f"`{sess['human']['top1']}`.")), "",
        "## What each resampling unit is an interval about", "",
        C.md_table(["scheme", "inference target"],
                   [[k, v] for k, v in INFERENCE_TARGET.items()]), "",
        f"Sites: {meta['n_sites']}. Raters: {meta['n_raters']}. The largest site "
        f"(`{meta['dominant_site']}`) holds {meta['dominant_site_sessions']} of "
        f"{meta['n_sessions']} sessions "
        f"({meta['dominant_site_sessions'] / meta['n_sessions']:.1%}); the largest "
        f"rater holds {meta['dominant_rater_sessions']} "
        f"({meta['dominant_rater_sessions'] / meta['n_sessions']:.1%}). "
        + ("**The dominant rater and the dominant site are the same 1,370 sessions**: "
           "one person at one site did 53.7% of the audit's comparisons, so "
           "'leave out `site_04`' and 'drop the dominant rater' are the same "
           "experiment, and the paper should say so rather than presenting two "
           "checks."
           if meta.get("dominant_rater_and_dominant_site_are_the_same_sessions")
           else ("That rater works entirely inside the dominant site, so the two "
                 "checks remove overlapping but not identical data."
                 if meta["dominant_rater_is_inside_dominant_site"]
                 else "That rater works across more than one site.")), "",
        f"**Leave-one-site-out threshold: {meta['loso_threshold']}.**", "",
        "## Kendall tau under every scheme", "",
        "### The three sampling units and the dominant-cluster check", "",
        tau_table(main_names), "",
        "**0** marks an interval that includes zero.", "",
        "### Leave-one-site-out, all 12 sites", "",
        tau_table(loso_names), "",
        "Summarised:", "",
        C.md_table(["arm", "tau range over the 12 fits",
                    "widest interval seen", "fits whose interval includes zero",
                    "which sites"], loso_span), "",
        "## P(top-1 agrees with the human top-1) under every scheme", "",
        top1_table(main_names), "",
        "## The human reference itself, under every scheme", "",
        C.md_table(["scheme", "kind", "n sessions", "human top-1",
                    "P(keeps own top-1)", "P(#1 beats #2) [95% CI]"], human_rows), "",
        "`P(#1 beats #2)` is the Bradley-Terry win probability implied by the fitted "
        f"log-strengths, `1 / (1 + exp(theta[{meta['human_second']}] - "
        f"theta[{meta['human_first']}]))`. The two policies are fixed from the frozen "
        "human ranking before any resampling, so every row estimates the same "
        "quantity rather than whichever pair happened to come out on top.", "",
        "## Which unit is the headline, per claim", "",
        C.md_table(["arm", "widest of the three sampling units", "tau [95% CI] there",
                    "width", "verdict there", "status changes between units?"],
                   widest_rows), "",
        "## Selection regret", "",
        C.md_table(["judge", "its point-estimate best policy",
                    "that policy's rank in the human ranking",
                    "human log-strength given up (winner − pick)",
                    "P(humans put the winner above the pick)",
                    "P(the pick is the humans' last place), session",
                    "same, rater"], regret_rows), "",
        "Regret is measured in the humans' own currency: the difference in fitted "
        "human log-strength between the policy the humans rank first and the policy "
        "the judge would have shipped. The last two columns are the failure mode that "
        "matters for a leaderboard — how often the judge's pick is the policy the "
        "humans put last.", "",
        "**The two failure sizes are not the same and the paper must not report them "
        "in one sentence.** A judge that promotes the humans' second-place policy "
        "gives up a small strength gap; a judge that promotes the humans' last-place "
        "policy gives up the whole range. Both currently read as 'names a different "
        "best policy'.", "",
        "## Draws in which tau is undefined", "",
        "Kendall's tau is undefined when two policies tie exactly in the fitted "
        "log-strengths, which a Bradley-Terry fit can produce when a resample leaves a "
        "policy with too few comparisons. Those draws are excluded from the percentile "
        "intervals rather than silently counted, and here is how many there were:", "",
        (C.md_table(["scheme", "arm", "undefined draws", "of"],
                    sorted(([n, label, a["n_undefined_tau_draws"], meta["n_draws"]]
                            for n, c in configs.items()
                            for label, a in c["arms"].items()
                            if a["n_undefined_tau_draws"] > 0),
                           key=lambda r: -r[2]))
         if any(a["n_undefined_tau_draws"] > 0
                for c in configs.values() for a in c["arms"].values())
         else "**None. Every one of the "
              f"{len(configs) * len(ARMS) * meta['n_draws']:,} arm-draws produced a "
              "defined tau, so no interval below is thinned by dropped draws.**"), "",
        "## What is fixed and what is resampled", "",
        f"All intervals: {meta['n_draws']:,} paired draws, seed 20260802, "
        "induced-preference Bradley-Terry with ties as half a win, human and judge "
        "refitted on the same resample inside every draw. Under leave-one-site-out "
        "and drop-dominant-cluster the removed sessions are gone before any draw, and "
        "the unit inside is the session; those two schemes are sensitivity checks, "
        "not sampling targets, and the table above says so.",
    ]

    C.write_outputs("a3", markdown="\n".join(md),
                    payload={"configs": configs, "meta": meta,
                             "claims_changing_status_between_units": crossers},
                    inputs=[C.SESSIONS_PARQUET, C.CLEAN_IDS],
                    config={"schemes": list(INFERENCE_TARGET),
                            "n_bootstrap": meta["n_draws"],
                            "n_configs": len(configs),
                            "human_pair": [meta["human_first"], meta["human_second"]]},
                    row_counts={"arms": len(ARMS), "configs": len(configs)})
    print(f"[a3] claims changing status between units: {crossers}")


if __name__ == "__main__":
    main()
