"""C7 — every headline at three inclusion thresholds (review 3, part 2).

    # one worker per threshold (3 processes), then render
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review3/c7_thresholds.py --threshold ge600
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review3/c7_thresholds.py --threshold ge300
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review3/c7_thresholds.py --threshold all
    uv run python scripts/review3/c7_thresholds.py --render

Threshold T keeps the policies with >= T episodes in the ranking freeze's own
count (`runs/ranking_freeze/2026-08-02`, episode = a policy slot in a session's
metadata): ge600 -> 7, ge300 -> 8 (adds pi05_droid), all -> 15.  Sessions =
those comparing two kept policies.  Judge scores = campaign `full-2026-08`
video arms plus `thresh-2026-09-22` (the 731 sessions the campaign skipped).

The bootstrap is `core.group_bootstrap` with the policy list as a parameter
(`core` hard-codes the 7), same seed, same ridge (1e-6; for 15 policies this is
the freeze's penalised BT, as `bt_scores_all.csv` states).  Checks, asserted:
the full-set human BT reproduces `bt_scores.csv` / `bt_scores_all.csv` and the
freeze's bootstrap draws; ge600 reproduces the campaign tau point and CI.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review2"))

import _common as K                      # noqa: E402
from _common import C                    # noqa: E402
from robojudge import ranking as rankmod         # noqa: E402
from robojudge import io as rjio                 # noqa: E402
from robojudge.judge import aggregate as aggmod  # noqa: E402

OUT = REPO / "runs/review3-2026-09-22/c7"
FREEZE = REPO / "runs/ranking_freeze/2026-08-02"
THRESH_TAG = "thresh-2026-09-22"
THRESHOLDS = {"ge600": 600, "ge300": 300, "all": 0}
JUDGES = list(K.JUDGES)          # the six registered video arms


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def policy_sets():
    cols = rankmod.load_sessions(C.SESSIONS_PARQUET)
    counts = rankmod.episode_counts(cols["episode_policies"])
    order = rankmod.order_policies(counts)
    sets = {t: [p for p in order if counts[p] >= m] for t, m in THRESHOLDS.items()}
    assert set(sets["ge600"]) == set(C.POLICIES) and len(sets["ge300"]) == 8
    assert len(sets["all"]) == 15
    return cols, counts, sets


def session_rows(cols, policies):
    keep = set(policies)
    return [(s, a, b, p) for s, a, b, p in zip(cols["session_id"], cols["policy_a"],
                                               cols["policy_b"], cols["preference"])
            if a in keep and b in keep]


def judge_scores(label):
    tag, judge, arm = K.JUDGES[label]
    s, st = C.arm_scores(tag, judge, arm)
    t, tt = C.arm_scores(THRESH_TAG, judge, arm)
    assert not set(s) & set(t), "campaign and thresh episodes overlap"
    return {**s, **t}, {"campaign": st, "thresh": tt}


# ---------------------------------------------------------------------------
# core.group_bootstrap with the policy list as a parameter
# ---------------------------------------------------------------------------


def group_bootstrap(human, arms, policies, *, n_draws, seed=C.SEED, ridge=C.RIDGE):
    keys = {a.label: C.group_key(human, a.induced) for a in arms}
    assert all(k == keys[arms[0].label] for k in keys.values())
    idx, _ = C._aligned(human, arms[0].induced)
    h = rankmod.build_comparisons([human.policy_a[i] for i in idx],
                                  [human.policy_b[i] for i in idx],
                                  [human.preference[i] for i in idx], policies)
    j_cmp = {}
    for a in arms:
        _, j = C._aligned(human, a.induced)
        j_cmp[a.label] = rankmod.build_comparisons(
            [a.induced.policy_a[i] for i in j], [a.induced.policy_b[i] for i in j],
            [a.induced.preference[i] for i in j], policies)
    k = len(policies)
    hp = rankmod.bt_log_strengths(rankmod.win_matrix(h), ridge=ridge)
    jp = {l: rankmod.bt_log_strengths(rankmod.win_matrix(c), ridge=ridge)
          for l, c in j_cmp.items()}
    hd = np.full((n_draws, k), np.nan)
    ad = {l: np.full((n_draws, k), np.nan) for l in j_cmp}
    rng = np.random.default_rng(seed)
    n = h.n_sessions
    for d in range(n_draws):
        sel = rng.integers(0, n, size=n)
        hd[d] = rankmod.bt_log_strengths(rankmod.win_matrix(h, sel), ridge=ridge, init=hp)
        for l, c in j_cmp.items():
            ad[l][d] = rankmod.bt_log_strengths(rankmod.win_matrix(c, sel),
                                                ridge=ridge, init=jp[l])
    return C.GroupResult(labels=[a.label for a in arms],
                         session_ids=[human.session_ids[i] for i in idx],
                         human_point=hp, human_draws=hd, arm_point=jp, arm_draws=ad,
                         n_sessions=n, n_draws=n_draws, seed=seed)


def arm_stats(g, label, policies):
    k = len(policies)
    hd, ad, hp, ap = g.human_draws, g.arm_draws[label], g.human_point, g.arm_point[label]
    H, E = hd.argmax(axis=1), ad.argmax(axis=1)
    pick, htop = int(np.argmax(ap)), int(np.argmax(hp))
    r = np.arange(hd.shape[0])
    regret = hd[r, H] - hd[r, E]
    tau_d = C.tau_rows(hd, ad, n_policies=k)
    return {"n_sessions": g.n_sessions,
            "tau": float(C.tau_rows(hp, ap, n_policies=k)[0]),
            "tau_ci": list(C.percentile_ci(tau_d)),
            "n_undefined_tau_draws": int(np.isnan(tau_d).sum()),
            "winner_agrees_point": pick == htop,
            "p_agree": float((E == H).mean()),
            "p_keep": float((E == pick).mean()),
            "regret_mean": float(regret.mean()),
            "regret_ci": list(C.percentile_ci(regret)),
            "judge_top1": policies[pick], "paired_human_top1": policies[htop],
            "paired_human_p_keep": float((H == htop).mean()),
            "judge_max_abs_theta": float(np.abs(ap).max()),
            "judge_draws_separated": int((np.abs(ad).max(axis=1) > 5.0).sum())}


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------


def run(threshold: str, n_draws: int) -> dict:
    t0 = time.time()
    cols, counts, sets = policy_sets()
    pols = sets[threshold]
    rows = session_rows(cols, pols)
    human = aggmod.human_preferences_from_sessions(rows)

    # full-set human reference (all sessions of T), the freeze's own bootstrap
    cmp = rankmod.build_comparisons(cols["policy_a"], cols["policy_b"],
                                    cols["preference"], pols)
    assert cmp.n_sessions == len(rows)
    full = rankmod.bootstrap_bt(cmp, n_draws=n_draws, seed=C.SEED, ridge=C.RIDGE)
    checks = {}
    if threshold in ("ge600", "all"):
        name = "bt_scores.csv" if threshold == "ge600" else "bt_scores_all.csv"
        ref = {r["policy"]: float(r["bt_log_strength"]) for r in csv.DictReader(
            ln for ln in open(FREEZE / name) if not ln.startswith("#"))}
        dmax = max(abs(ref[p] - full.point[i]) for i, p in enumerate(pols))
        assert dmax < 5e-6, (name, dmax)
        npz = np.load(FREEZE / "bootstrap_draws.npz")
        key = "primary" if threshold == "ge600" else "all"
        fp = [str(p) for p in npz[f"{key}_policies"]]
        perm = [fp.index(p) for p in pols]
        fd = npz[f"{key}_draws"][:n_draws][:, perm]
        ddraw = float(np.abs(fd - full.draws).max())
        assert ddraw < 1e-4, (key, ddraw)
        checks["freeze_reproduced"] = {"file": name, "max_abs_point_diff": dmax,
                                       "max_abs_draw_diff": ddraw}
    htop = int(np.argmax(full.point))
    human_full = {"n_sessions": len(rows), "top1": pols[htop],
                  "p_keeps_top1": float((full.draws.argmax(axis=1) == htop).mean()),
                  "second": pols[int(np.argsort(-full.point)[1])],
                  "theta": dict(zip(pols, full.point.tolist())),
                  "n_draws_separated": int(full.separated.sum())}
    print(f"[c7:{threshold}] {len(pols)} policies, {len(rows)} sessions, human top1 "
          f"{human_full['top1']} keep {human_full['p_keeps_top1']:.3f} "
          f"{time.time() - t0:.0f}s", flush=True)

    specs, sstats = {}, {}
    for l in JUDGES:
        sc, sstats[l] = judge_scores(l)
        specs[l] = C.ArmSpec(l, aggmod.induce_preferences(sc, [r[:3] for r in rows]), {})
    groups: dict = {}
    for l in JUDGES:
        groups.setdefault(C.group_key(human, specs[l].induced), []).append(specs[l])
    arms = {}
    for grp in groups.values():
        g = group_bootstrap(human, grp, pols, n_draws=n_draws)
        for l in g.labels:
            arms[l] = arm_stats(g, l, pols)
            arms[l]["tie_rate"] = specs[l].induced.n_ties / max(len(specs[l].induced.session_ids), 1)
            arms[l]["sessions_dropped"] = specs[l].induced.n_dropped_unscored
        print(f"[c7:{threshold}] n={g.n_sessions} {g.labels} {time.time() - t0:.0f}s",
              flush=True)

    if threshold == "ge600":
        camp = json.loads(C.CAMPAIGN_AGREEMENT.read_text())
        for l in JUDGES:
            a = camp[l]["agreement"]
            want = (a["point"]["kendall_tau"], a["ci"]["kendall_tau"]["lo"],
                    a["ci"]["kendall_tau"]["hi"])
            got = (arms[l]["tau"], *arms[l]["tau_ci"])
            if n_draws == C.N_BOOTSTRAP:
                assert np.allclose(got, want, atol=1e-12), (l, got, want)
            else:
                assert abs(got[0] - want[0]) < 1e-12, (l, got, want)
        checks["campaign_tau_reproduced"] = {"n_draws": n_draws, "judges": JUDGES,
                                             "ci_checked": n_draws == C.N_BOOTSTRAP}
    return {"threshold": threshold, "min_episodes": THRESHOLDS[threshold],
            "policies": pols, "episodes": {p: counts[p] for p in pols},
            "n_draws": n_draws, "human_full": human_full, "arms": arms,
            "score_stats": sstats, "checks": checks,
            "seconds": time.time() - t0}


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def render(sub: str) -> None:
    d = OUT / sub if sub else OUT
    res = {t: json.loads((d / f"c7_{t}.json").read_text()) for t in THRESHOLDS
           if (d / f"c7_{t}.json").is_file()}
    f3 = lambda x: C.fmt(x, sign=False)   # noqa: E731
    lines = ["# C7 — inclusion-threshold sensitivity", "",
             "Policies with at least T episodes in the ranking freeze's count; "
             "sessions comparing two kept policies. Paired session bootstrap, "
             f"{next(iter(res.values()))['n_draws']} draws, seed {C.SEED}. "
             "Human reference = the full-set BT on all sessions of T.", ""]
    hrows = [[t, len(r["policies"]), r["human_full"]["n_sessions"],
              r["human_full"]["top1"], f3(r["human_full"]["p_keeps_top1"]),
              r["human_full"]["second"], r["human_full"]["n_draws_separated"]]
             for t, r in res.items()]
    lines += ["## Human reference", "", C.md_table(
        ["T", "policies", "sessions", "human top-1", "P(top-1 kept)", "second",
         "draws separated"], hrows), ""]
    rows = []
    for t, r in res.items():
        for l in JUDGES:
            a = r["arms"][l]
            rows.append([t, l.split("/")[0], a["n_sessions"],
                         f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}",
                         "yes" if a["winner_agrees_point"] else "no",
                         f3(a["p_agree"]), f3(a["p_keep"]),
                         f"{f3(a['regret_mean'])} {K.rate_ci(*a['regret_ci'])}",
                         a["judge_top1"], a["paired_human_top1"], f3(a["tie_rate"])])
    lines += ["## Judges", "", C.md_table(
        ["T", "judge", "paired sessions", "tau [95%]", "winner agrees (point)",
         "P(winner agrees)", "P(own winner kept)", "mean regret [95%]",
         "judge top-1", "paired human top-1", "tie rate"], rows), "",
        "- tau, winner agreement and regret use the human BT refit on the judge's "
        "paired sessions in the same draw (the campaign's convention).",
        "- regret: human log-strength of the human top-1 minus that of the judge's "
        "top-1, same draw.", ""]
    for t, r in res.items():
        if r["checks"]:
            lines.append(f"- checks {t}: `{json.dumps(r['checks'])}`")
    (d / "c7.md").write_text("\n".join(lines) + "\n")
    inputs = [d / f"c7_{t}.json" for t in res] + [C.SESSIONS_PARQUET,
                                                  FREEZE / "bt_scores_all.csv"]
    rjio.write_manifest(d, inputs=[rjio.file_input(p) for p in inputs],
                        config={"analysis": "c7", "seed": C.SEED, "ridge": C.RIDGE,
                                "thresholds": THRESHOLDS, "thresh_tag": THRESH_TAG,
                                "judges": JUDGES},
                        row_counts={t: r["human_full"]["n_sessions"] for t, r in res.items()})
    print((d / "c7.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", choices=list(THRESHOLDS))
    ap.add_argument("--draws", type=int, default=C.N_BOOTSTRAP)
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    sub = "" if a.draws == C.N_BOOTSTRAP else "_smoke"
    if a.render:
        render(sub)
        return
    d = OUT / sub if sub else OUT
    d.mkdir(parents=True, exist_ok=True)
    res = run(a.threshold, a.draws)
    (d / f"c7_{a.threshold}.json").write_text(json.dumps(res, indent=1, default=C._jsonable))


if __name__ == "__main__":
    main()
