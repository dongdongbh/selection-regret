"""Report card: run one evaluator's per-episode scores through the paper's audit.

    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/report_card.py \\
        --scores runs/judge/full-2026-08/roboreward_4b/video --name roboreward_4b/video \\
        [--clean-ids runs/judge/2026-08-08/contamination/clean_episode_ids.txt] \\
        [--rerun-scores <second-config scores>] [--draws 10000] --out <dir>

`--scores` is a jsonl file of `{"episode_id": "<session_id>:<A|B>", "score": x}`
rows, or a directory of `shard-*/scores.jsonl` in the campaign format (a shard
without `manifest.json` is skipped, as in the campaign).  Writes `<name>.md`
and `<name>.json` (name with `/`, `#` and spaces replaced by `_`).

Nothing statistical is new here.  The six reference targets, the paired
bootstrap and every per-draw statistic come from `scripts/review3/c1_selection.py`
(its `arm_stats`, `weighted_group_bootstrap`, `A3.subset`), the mean-score
aggregation and the exact permutation null from `scripts/review3/c6_meanscore.py`,
and the pairwise credit from `scripts/review2/_common.py`.  Run on the campaign's
RoboReward-4B shards it reproduces c1 and c6 exactly
(`scripts/review3/test_report_card.py`).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import time
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "review3"))
sys.path.insert(0, str(REPO / "scripts"))

import c1_selection as C1               # noqa: E402  (also puts review2 on the path)
import c6_meanscore as C6               # noqa: E402
from review_rerun_aggregate import read_flat_run  # noqa: E402
from _common import C                   # noqa: E402
import _common as K                     # noqa: E402
from robojudge import ranking as rankmod        # noqa: E402
from robojudge.judge import aggregate as aggmod  # noqa: E402

SCHEMES = C1.SCHEMES
MEAN_SCHEMES = ["session", "rater", "site", "drop-dominant"]  # unweighted only
DELTAS = [0.05, 0.10, 0.20, 0.30, 0.50]
FROZEN_CSV = REPO / "runs/ranking_freeze/2026-08-02/bt_scores.csv"


def read_scores(path: Path) -> dict[str, float | None]:
    if path.is_dir():
        scores, _ = read_flat_run(path)
        return scores
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["episode_id"]] = r.get("score")
    return out


def frozen_theta() -> np.ndarray:
    rows = [ln.split(",") for ln in FROZEN_CSV.read_text().splitlines()
            if ln and not ln.startswith(("#", "rank"))]
    th = {r[1]: float(r[8]) for r in rows}
    return np.array([th[p] for p in C.POLICIES])


# ---------------------------------------------------------------------------
# one cohort of one arm
# ---------------------------------------------------------------------------


def mean_score_block(g, scores, pol_of, clusters, human) -> dict:
    """c6's mean-score ranking on the resample stream `g` was drawn from."""
    ms = C6.MeanScore(g.session_ids, pol_of, scores)
    m_draws = np.empty((g.n_draws, C.N_POLICIES))
    keep = set(g.session_ids)
    h_cmp = rankmod.build_comparisons(
        *zip(*[(a, b, p) for s, a, b, p in zip(human.session_ids, human.policy_a,
                                               human.policy_b, human.preference)
               if s in keep]), C.POLICIES)
    for d, sel in enumerate(C6.sel_stream(g.session_ids, clusters, g.n_draws)):
        if d < 3:   # the regenerated stream must be the one the bootstrap used
            th = rankmod.bt_log_strengths(rankmod.win_matrix(h_cmp, sel),
                                          ridge=C.RIDGE, init=g.human_point)
            assert np.abs(th - g.human_draws[d]).max() < 1e-9, "stream diverges"
        m_draws[d] = ms(ms.counts(sel))
    return C6.stats_block(g.human_draws, m_draws, g.human_point, ms(np.ones(ms.n)))


def cohort_card(scores, st, units, dom_rater, n_draws) -> dict:
    """Every scheme for one arm on the sessions it scored (c1's `own` cohort)."""
    pol_of = {s: (a, b) for s, a, b, _ in st.rows}
    induced = C.arm_preferences(scores, st)
    ids = induced.session_ids
    labels = K.human_labels(st)
    cr = K.credit(induced, labels)
    tie = K.credit(types.SimpleNamespace(session_ids=ids, preference=["TIE"] * len(ids)),
                   labels)
    out = {"n_sessions": len(ids), "n_dropped_unscored": induced.n_dropped_unscored,
           "tie_rate": induced.n_ties / len(ids) if ids else float("nan"),
           "accuracy_ties_half": float(cr.mean()),
           "accuracy_ci": list(K.cluster_mean_ci(cr, ids, None)),
           "always_tie_accuracy": float(tie.mean()),
           "always_tie_ci": list(K.cluster_mean_ci(tie, ids, None)),
           "dominant_rater_share": float(np.mean([units["rater"][s] == dom_rater
                                                  for s in ids])),
           "schemes": {}, "mean_score": {}}
    for sc in SCHEMES:
        t = time.time()
        tab = st
        if sc == "drop-dominant":
            tab = C1.A3.subset(st, {s for s in st.session_ids
                                    if units["rater"][s] != dom_rater})
        unit = {"rater": "rater", "site": "site", "site-equal": "site",
                "rater-equal": "rater"}.get(sc)
        human = tab.human()
        cl = None if unit is None else {s: units[unit][s] for s, *_ in tab.rows}
        spec = C.ArmSpec("arm", C.arm_preferences(scores, tab), {})
        if sc.endswith("-equal"):
            g = C1.weighted_group_bootstrap(human, [spec], weight_unit=cl, clusters=cl,
                                            n_draws=n_draws)
        else:
            g = C.group_bootstrap(human, [spec], clusters=cl, n_draws=n_draws)
        a = C1.arm_stats(g, "arm")
        a.pop("pair_order_probability")
        out["schemes"][sc] = a
        if sc in MEAN_SCHEMES:
            out["mean_score"][sc] = mean_score_block(g, scores, pol_of, cl, human)
        print(f"[card] {sc} n={g.n_sessions} {time.time() - t:.0f}s", flush=True)
    s = out["schemes"]["session"]
    null = C6.permutation_null()["numerators"]
    out["tau_perm_p_one_sided"] = C6.perm_p(null, s["tau"])
    if "session" in out["mean_score"]:
        out["mean_score"]["session"]["tau_perm_p_one_sided"] = C6.perm_p(
            null, out["mean_score"]["session"]["tau"])
    return out


def rerun_block(a: dict, b: dict, st) -> dict:
    """What a second configuration changes, from episode scores to the pick."""
    present = [e for e in a if e in b]
    both = [e for e in present if a[e] is not None and b[e] is not None]
    # an episode that turns unscored counts as changed; the denominator stays the
    # both-scored set (the convention of review_rerun_aggregate.py and the paper)
    n_changed = sum(a[e] != b[e] for e in present)
    ia, ib = C.arm_preferences(a, st), C.arm_preferences(b, st)
    pa, pb = dict(zip(ia.session_ids, ia.preference)), dict(zip(ib.session_ids, ib.preference))
    common = [s for s in pa if s in pb]
    flips = [s for s in common if pa[s] != pb[s]]
    tab = C1.A3.subset(st, set(common))
    specs = [C.ArmSpec(l, C.arm_preferences(x, tab), {}) for l, x in (("first", a), ("second", b))]
    g = C.group_bootstrap(tab.human(), specs, n_draws=0)   # points only
    ta, tb = g.arm_point["first"], g.arm_point["second"]
    ra = [C.POLICIES[i] for i in np.argsort(-ta)]
    rb = [C.POLICIES[i] for i in np.argsort(-tb)]
    disc = [(p, q) for i, p in enumerate(ra) for q in ra[i + 1:]
            if rb.index(p) > rb.index(q)]
    return {
        "n_episodes_both_scored": len(both),
        "n_episode_scores_changed": n_changed,
        "n_changed_to_or_from_unscored": sum((a[e] is None) != (b[e] is None) for e in present),
        "share_episode_scores_changed": n_changed / len(both),
        "n_sessions_both": len(common),
        "n_outcomes_changed": len(flips),
        "n_tie_formed": sum(pa[s] != "TIE" and pb[s] == "TIE" for s in flips),
        "n_tie_broken": sum(pa[s] == "TIE" and pb[s] != "TIE" for s in flips),
        "n_a_b_reversal": sum("TIE" not in (pa[s], pb[s]) for s in flips),
        "ranking_first": ra, "ranking_second": rb,
        # Kendall distance = the fewest adjacent rank exchanges between the two
        "n_adjacent_rank_exchanges": len(disc), "discordant_pairs": disc,
        "tau_first_vs_second": float(C.tau_rows(ta, tb)[0]),
        "tau_vs_human_first": float(C.tau_rows(g.human_point, ta)[0]),
        "tau_vs_human_second": float(C.tau_rows(g.human_point, tb)[0]),
        "pick_first": ra[0], "pick_second": rb[0], "pick_changed": ra[0] != rb[0],
    }


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def render_cohort(title: str, c: dict) -> list[str]:
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    s = c["schemes"]["session"]
    md = [f"## {title}", "",
          f"Sessions with both episodes scored: **{c['n_sessions']:,}** "
          f"({c['n_dropped_unscored']} dropped as unscored). Share from the most "
          f"prolific rater: {c['dominant_rater_share']:.3f}.", "",
          "### 1. Rank agreement", "",
          f"- τ vs the human reference refit on these sessions: **{C.fmt(s['tau'])}** "
          f"{K.ci_str(*s['tau_ci'])} (95% paired session bootstrap).",
          f"- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; "
          f"ignores the reference's own noise): **{c['tau_perm_p_one_sided']:.4f}**.",
          f"- Point τ vs the frozen full-data ranking: {C.fmt(c['tau_vs_frozen_point'])}.",
          "", "### 2. Selection", "",
          f"- Pick: **{s['point_top1']}**, rank **{s['point_human_rank_of_pick']}** of 7 "
          f"in the human reference (human log-strength gap {s['point_human_gap']:.3f}).", "",
          C.md_table(["target", "n", "τ [95% CI]", "winner agreement", "keeps own pick",
                      "mean regret [95% CI]"] + [f"P(regret≤{d})" for d in DELTAS],
                     [[sc, a["n_sessions"], f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}",
                       f3(a["p_agree"]), f3(a["p_keep"]),
                       f"{a['regret_mean']:.3f} {K.rate_ci(*a['regret_ci'])}"]
                      + [f3(a["p_regret_le"][f"{d:.2f}"]) for d in DELTAS]
                      for sc, a in c["schemes"].items()]), "",
          "### 3. Ties and pairwise accuracy", "",
          f"- Induced tie rate: **{c['tie_rate']:.3f}**.",
          f"- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): "
          f"**{c['accuracy_ties_half']:.3f}** {K.rate_ci(*c['accuracy_ci'])}; "
          f"always-tie baseline on the same sessions {c['always_tie_accuracy']:.3f} "
          f"{K.rate_ci(*c['always_tie_ci'])} (2,000 session draws).", "",
          "### 4. Decision rule: mean score per policy instead of induced-preference BT", "",
          C.md_table(["target", "τ [95% CI]", "pick (human rank)", "winner agreement",
                      "keeps own pick", "mean regret [95% CI]"],
                     [[sc, f"{C.fmt(m['tau'])} {K.ci_str(*m['tau_ci'])}",
                       f"{m['point_top1']} ({m['point_human_rank_of_pick']})",
                       f3(m["p_top1_agree"]), f3(m["p_keeps_own_top1"]),
                       f"{m['regret_mean']:.3f} {K.rate_ci(*m['regret_ci'])}"]
                      for sc, m in c["mean_score"].items()]), ""]
    if "tau_perm_p_one_sided" in c["mean_score"].get("session", {}):
        md += [f"Mean-score τ permutation p: "
               f"{c['mean_score']['session']['tau_perm_p_one_sided']:.4f}. The equal-weight "
               "targets are not computed for mean score.", ""]
    return md


def render(name: str, card: dict) -> str:
    md = [f"# Report card — `{name}`", "",
          f"{card['meta']['n_draws']:,} paired draws per target, seed {C.SEED}. The human "
          "reference and the evaluator are refit on the same resample in every draw.", "",
          "Targets: `session` resamples sessions; `rater` and `site` resample whole "
          "raters or sites; `drop-dominant` removes the most prolific rater; "
          "`site-equal` and `rater-equal` weight every site or rater equally. "
          "Regret is the human log-strength the pick gives up against the human winner "
          "of the same draw (0 when they agree).", ""]
    md += render_cohort("Own cohort (all episodes)", card["own"])
    if "clean" in card:
        md += render_cohort("Clean cohort (`--clean-ids` episodes only)", card["clean"])
    if "rerun" in card:
        r = card["rerun"]
        md += ["## 6. Second configuration (`--rerun-scores`)", "",
               f"- Episode scores changed: **{r['n_episode_scores_changed']:,} / "
               f"{r['n_episodes_both_scored']:,} = {r['share_episode_scores_changed']:.3f}**.",
               f"- Session outcomes changed: **{r['n_outcomes_changed']} / "
               f"{r['n_sessions_both']:,}**: tie formed {r['n_tie_formed']}, tie broken "
               f"{r['n_tie_broken']}, A-B reversal {r['n_a_b_reversal']}.",
               f"- Adjacent rank exchanges between the two point rankings: "
               f"**{r['n_adjacent_rank_exchanges']}** {r['discordant_pairs']} "
               f"(τ between them {C.fmt(r['tau_first_vs_second'])}; τ vs human "
               f"{C.fmt(r['tau_vs_human_first'])} → {C.fmt(r['tau_vs_human_second'])}).",
               f"- Pick changed: **{'yes' if r['pick_changed'] else 'no'}** "
               f"({r['pick_first']} → {r['pick_second']}).", ""]
    return "\n".join(md)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    files = sorted(p.glob("shard-*/scores.jsonl")) if p.is_dir() else [p]
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--clean-ids", type=Path)
    ap.add_argument("--rerun-scores", type=Path)
    ap.add_argument("--draws", type=int, default=C.N_BOOTSTRAP)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    C.check_tau_matches_scipy()
    t0 = time.time()

    st = C.load_sessions()
    units = K.unit_maps(st)
    dom_rater, _ = collections.Counter(units["rater"].values()).most_common(1)[0]
    scores = read_scores(args.scores)
    th0 = frozen_theta()

    def cohort(sc):
        c = cohort_card(sc, st, units, dom_rater, args.draws)
        p = aggmod.induce_preferences(sc, st.triples)
        g = C.group_bootstrap(st.human(), [C.ArmSpec("x", p, {})], n_draws=0)
        c["tau_vs_frozen_point"] = float(C.tau_rows(th0, g.arm_point["x"])[0])
        return c

    card = {"meta": {"name": args.name, "n_draws": args.draws, "seed": C.SEED,
                     "schemes": SCHEMES, "mean_score_schemes": MEAN_SCHEMES,
                     "deltas": C1.DELTAS,
                     "inputs": {"scores": str(args.scores), "scores_sha256": sha256(args.scores)}},
            "own": cohort(scores)}
    if args.clean_ids:
        card["meta"]["inputs"]["clean_ids_sha256"] = sha256(args.clean_ids)
        card["clean"] = cohort(aggmod.restrict_scores(scores, C.read_clean_ids(args.clean_ids)))
    if args.rerun_scores:
        card["meta"]["inputs"]["rerun_sha256"] = sha256(args.rerun_scores)
        card["rerun"] = rerun_block(scores, read_scores(args.rerun_scores), st)
    card["meta"]["seconds"] = time.time() - t0

    args.out.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.name)
    (args.out / f"{stem}.json").write_text(json.dumps(card, indent=1, default=C._jsonable) + "\n")
    (args.out / f"{stem}.md").write_text(render(args.name, card) + "\n")
    print(f"[card] wrote {args.out / stem}.{{md,json}} in {card['meta']['seconds']:.0f}s")


if __name__ == "__main__":
    main()
