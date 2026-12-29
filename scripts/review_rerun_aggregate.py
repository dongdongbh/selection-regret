"""Propagate a configuration rerun through the campaign's own aggregation.

    python scripts/review_rerun_aggregate.py \
        --campaign-runs runs --campaign-tag full-2026-08 --campaign-judge internvl3_8b \
        --rerun-dir runs/review/20260901/rerun_internvl3_8b_attention \
        --label attention --out runs/review/20260901/rerun_internvl3_8b_attention/aggregate

Written for analysis A2c.  The
question is not "do some episode scores change" -- that is already measured --
but "does the leaderboard the judge induces change".

Everything statistical here is the campaign's own code: the induced-preference
rule and the Bradley-Terry fit come from ``robojudge.judge.aggregate``, the
estimator and the session-level bootstrap from ``robojudge.ranking``.  Nothing
is reimplemented.

The one thing this file adds is a THREE-way paired bootstrap.  The campaign's
``paired_bootstrap_agreement`` resamples sessions once and refits two rankings
(human and judge) on that resample, so its interval carries the correlation
between them.  A rerun needs three fits on each resample -- human, campaign
configuration, rerun configuration -- because the quantity of interest is the
DIFFERENCE of two taus that share both the human side and most of the judge's
scores.  Bootstrapping the two taus separately and subtracting would treat them
as independent and inflate the interval enormously.

Both sides are restricted to the sessions BOTH configurations scored, so the
three rankings are always fit on identical rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from robojudge import io as rjio  # noqa: E402
from robojudge import ranking as rankmod  # noqa: E402
from robojudge.judge import aggregate as aggmod  # noqa: E402
from robojudge.judge import episodes as epmod  # noqa: E402
from robojudge.judge import runner as runmod  # noqa: E402


def read_flat_run(d: Path) -> tuple[dict[str, float | None], dict]:
    """Scores from a ``<dir>/shard-*/`` tree.  A shard without a manifest is an
    unfinished attempt and is not evidence, so it is skipped -- the same rule
    ``runner.collect_scores`` applies to the campaign directories."""
    scores: dict[str, float | None] = {}
    stats = {"shards_found": 0, "shards_complete": 0, "rows": 0,
             "parse_failed": 0, "exceptions": 0,
             "parse_ok_locked_regex": 0, "parse_ok_tag_bare": 0}
    for sd in sorted(d.glob("shard-*")):
        stats["shards_found"] += 1
        if not (sd / rjio.MANIFEST_NAME).is_file():
            continue
        stats["shards_complete"] += 1
        with open(sd / "scores.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                stats["rows"] += 1
                st = r.get("parse_status")
                if st == "exception":
                    stats["exceptions"] += 1
                elif st == "ok":
                    stats["parse_ok_locked_regex"] += 1
                elif st == "ok_tag_bare":
                    stats["parse_ok_tag_bare"] += 1
                if r.get("score") is None:
                    stats["parse_failed"] += 1
                scores[r["episode_id"]] = r.get("score")
    return scores, stats


def three_way_paired_bootstrap(human, camp, rerun, policies, *,
                               n_draws=aggmod.N_BOOTSTRAP,
                               seed=aggmod.SEED, ridge=aggmod.RIDGE,
                               level=aggmod.CI_LEVEL):
    """One session resample, three refits.  Mirrors
    ``aggregate.paired_bootstrap_agreement`` exactly, extended to a third side."""
    common = set(camp.session_ids) & set(rerun.session_ids)
    idx = [i for i, s in enumerate(human.session_ids) if s in common]
    if not idx:
        raise ValueError("no session is scored by the humans and both configurations")
    oc = {s: i for i, s in enumerate(camp.session_ids)}
    orr = {s: i for i, s in enumerate(rerun.session_ids)}

    def build(pref, order=None):
        if order is None:
            return rankmod.build_comparisons(
                [pref.policy_a[i] for i in idx], [pref.policy_b[i] for i in idx],
                [pref.preference[i] for i in idx], policies)
        j = [order[human.session_ids[i]] for i in idx]
        return rankmod.build_comparisons(
            [pref.policy_a[i] for i in j], [pref.policy_b[i] for i in j],
            [pref.preference[i] for i in j], policies)

    h, c, r = build(human), build(camp, oc), build(rerun, orr)
    hp = rankmod.bt_log_strengths(rankmod.win_matrix(h), ridge=ridge)
    cp = rankmod.bt_log_strengths(rankmod.win_matrix(c), ridge=ridge)
    rp = rankmod.bt_log_strengths(rankmod.win_matrix(r), ridge=ridge)

    point = {
        "tau_campaign": aggmod.agreement(hp, cp)["kendall_tau"],
        "tau_rerun": aggmod.agreement(hp, rp)["kendall_tau"],
        "top1_campaign": policies[int(np.argmax(cp))],
        "top1_rerun": policies[int(np.argmax(rp))],
        "top1_human": policies[int(np.argmax(hp))],
        "ranking_campaign": [policies[i] for i in np.argsort(-cp)],
        "ranking_rerun": [policies[i] for i in np.argsort(-rp)],
        "theta_campaign": cp.tolist(),
        "theta_rerun": rp.tolist(),
        # tau between the two judge leaderboards themselves, which is the
        # sharpest single number: 1.0 means the configuration change did not
        # reorder the policies at all.
        "tau_campaign_vs_rerun": aggmod.agreement(cp, rp)["kendall_tau"],
    }
    point["delta_tau"] = point["tau_rerun"] - point["tau_campaign"]

    rng = np.random.default_rng(seed)
    n = h.n_sessions
    dt, tc, tr, same_top1, same_order = [], [], [], [], []
    for _ in range(n_draws):
        sel = rng.integers(0, n, size=n)
        ht = rankmod.bt_log_strengths(rankmod.win_matrix(h, sel), ridge=ridge, init=hp)
        ct = rankmod.bt_log_strengths(rankmod.win_matrix(c, sel), ridge=ridge, init=cp)
        rt = rankmod.bt_log_strengths(rankmod.win_matrix(r, sel), ridge=ridge, init=rp)
        a = aggmod.agreement(ht, ct)["kendall_tau"]
        b = aggmod.agreement(ht, rt)["kendall_tau"]
        tc.append(a)
        tr.append(b)
        dt.append(b - a)
        same_top1.append(float(np.argmax(ct) == np.argmax(rt)))
        same_order.append(float(np.array_equal(np.argsort(-ct), np.argsort(-rt))))

    lo_q = 100.0 * (1.0 - level) / 2.0

    def ci(vals):
        a = np.asarray(vals, float)
        a = a[np.isfinite(a)]
        return {"lo": float(np.percentile(a, lo_q)),
                "hi": float(np.percentile(a, 100 - lo_q)),
                "median": float(np.median(a)), "n_finite_draws": int(a.size)}

    return {
        "n_sessions_paired": int(n), "n_draws": int(n_draws), "seed": int(seed),
        "ci_level": float(level), "ridge": float(ridge),
        "point": point,
        "ci": {"delta_tau": ci(dt), "tau_campaign": ci(tc), "tau_rerun": ci(tr)},
        "share_of_draws_same_top1": float(np.mean(same_top1)),
        "share_of_draws_same_full_order": float(np.mean(same_order)),
        "note": "one session resample refits the human, campaign and rerun "
                "rankings; delta_tau is differenced WITHIN a draw",
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--campaign-runs", default="runs")
    p.add_argument("--campaign-tag", default="full-2026-08")
    p.add_argument("--campaign-judge", required=True)
    p.add_argument("--campaign-arm", default="video")
    p.add_argument("--rerun-dir", required=True)
    p.add_argument("--index", default="runs/judge/2026-08-08/index")
    p.add_argument("--sessions", default="runs/parse/dev/sessions.parquet")
    p.add_argument("--label", required=True, help="which axis was varied")
    p.add_argument("--n-bootstrap", type=int, default=aggmod.N_BOOTSTRAP)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    eps, _ = epmod.read_index(a.index)
    policies = list(epmod.PRIMARY_POLICIES)
    t = pq.read_table(a.sessions)
    col = {n: t.column(n).to_pylist()
           for n in ("session_id", "policy_a", "policy_b", "preference")}
    keep = {e.session_id for e in eps}
    rows = [(s, x, y, pr) for s, x, y, pr in zip(
        col["session_id"], col["policy_a"], col["policy_b"], col["preference"])
        if s in keep]
    human = aggmod.human_preferences_from_sessions(rows)
    triples = [(s, x, y) for s, x, y, _ in rows]

    camp_scores, camp_stats = runmod.collect_scores(
        a.campaign_runs, a.campaign_tag, a.campaign_judge, a.campaign_arm)
    rerun_scores, rerun_stats = read_flat_run(Path(a.rerun_dir))

    # A rerun on a subset must be compared against the campaign on that same
    # subset, or the difference would be part sample and part configuration.
    common_eps = sorted(set(camp_scores) & set(rerun_scores))
    camp_r = {k: camp_scores[k] for k in common_eps}
    rerun_r = {k: rerun_scores[k] for k in common_eps}

    camp_pref = aggmod.induce_preferences(camp_r, triples)
    rerun_pref = aggmod.induce_preferences(rerun_r, triples)

    # Per-session winner flips, on sessions where both configurations produced
    # a preference at all.
    cp = dict(zip(camp_pref.session_ids, camp_pref.preference))
    rp = dict(zip(rerun_pref.session_ids, rerun_pref.preference))
    both = sorted(set(cp) & set(rp))
    flips = [s for s in both if cp[s] != rp[s]]
    strict = [s for s in both
              if {cp[s], rp[s]} == {"A", "B"}]           # a real side swap
    tie_moves = [s for s in flips if "TIE" in (cp[s], rp[s])]

    boot = three_way_paired_bootstrap(human, camp_pref, rerun_pref, policies,
                                      n_draws=a.n_bootstrap)

    res = {
        "axis": a.label,
        "campaign": {"tag": a.campaign_tag, "judge": a.campaign_judge,
                     "arm": a.campaign_arm, "collect_stats": camp_stats,
                     "compliance": aggmod.compliance(camp_stats),
                     "induced": camp_pref.counts()},
        "rerun": {"dir": a.rerun_dir, "collect_stats": rerun_stats,
                  "compliance": aggmod.compliance(rerun_stats),
                  "induced": rerun_pref.counts()},
        "episode_set": {
            "n_campaign_episodes": len(camp_scores),
            "n_rerun_episodes": len(rerun_scores),
            "n_compared_episodes": len(common_eps),
            "is_subset": len(common_eps) < len(camp_scores),
        },
        "episode_level": {
            "n_both_scored": sum(1 for k in common_eps
                                 if camp_r[k] is not None and rerun_r[k] is not None),
            "n_score_changed": sum(1 for k in common_eps if camp_r[k] != rerun_r[k]),
        },
        "session_winner_flips": {
            "n_sessions_both_configs": len(both),
            "n_flips_any": len(flips),
            "share_flips_any": (len(flips) / len(both)) if both else float("nan"),
            "n_flips_a_vs_b": len(strict),
            "share_flips_a_vs_b": (len(strict) / len(both)) if both else float("nan"),
            "n_flips_involving_tie": len(tie_moves),
            "definition": "the induced winner of a session is A, B or TIE; a "
                          "flip is any session whose induced winner differs "
                          "between the two configurations",
        },
        "paired_bootstrap": boot,
    }

    out = Path(a.out)
    with rjio.staged_out_dir(out, force=True) as staged:
        (staged / "rerun_agreement.json").write_text(
            json.dumps(res, indent=2, default=float) + "\n")
        rjio.write_manifest(
            staged,
            inputs=[rjio.file_input(a.sessions)],
            config={"command": "review_rerun_aggregate", "axis": a.label,
                    "campaign_tag": a.campaign_tag,
                    "campaign_judge": a.campaign_judge,
                    "rerun_dir": a.rerun_dir, "index": a.index,
                    "n_bootstrap": a.n_bootstrap, "seed": aggmod.SEED,
                    "ridge": aggmod.RIDGE, "policies": policies,
                    "aggregation_rule": "the campaign's own induced-preference "
                                        "Bradley-Terry rule and session-level "
                                        "paired bootstrap, unmodified"},
            row_counts={"compared_episodes": len(common_eps),
                        "sessions_both_configs": len(both),
                        "session_winner_flips": len(flips)},
        )

    b = boot["point"]
    print(f"axis                     : {a.label}")
    print(f"episodes compared        : {len(common_eps)}")
    print(f"episode scores changed   : {res['episode_level']['n_score_changed']}")
    print(f"sessions both configs    : {len(both)}")
    print(f"session winners flipped  : {len(flips)} "
          f"({100 * len(flips) / max(len(both), 1):.2f}%), "
          f"A<->B only {len(strict)}")
    print(f"top-1 campaign           : {b['top1_campaign']}")
    print(f"top-1 rerun              : {b['top1_rerun']}")
    print(f"tau vs human, campaign   : {b['tau_campaign']:+.4f}")
    print(f"tau vs human, rerun      : {b['tau_rerun']:+.4f}")
    d = boot["ci"]["delta_tau"]
    print(f"delta tau                : {b['delta_tau']:+.4f} "
          f"[{d['lo']:+.4f}, {d['hi']:+.4f}]")
    print(f"tau between the two judge leaderboards: "
          f"{b['tau_campaign_vs_rerun']:+.4f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
