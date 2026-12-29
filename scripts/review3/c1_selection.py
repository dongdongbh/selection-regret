"""C1 — decision-level selection statistics for every evaluator configuration.

    # one worker per scheme (at most 6 at once), then render
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review3/c1_selection.py --scheme session
    ...
    uv run python scripts/review3/c1_selection.py --render

Schemes: session, rater, site, drop-dominant, site-equal, rater-equal.
Add `--draws N` to both steps for a smoke run (outputs go under `c1/_smoke/`).

For each (arm, cohort, scheme) the human reference and the arm are refit on the
SAME resample in every draw.  The unweighted schemes call
`core.group_bootstrap` unchanged, so their numbers are the campaign's stream.
The two equal-weight schemes need a weighted Bradley-Terry fit; that lives in
`weighted_group_bootstrap` below, which is `core.group_bootstrap` with a session
weight multiplied into the win counts.  With all-ones weights it must reproduce
`core.group_bootstrap` to 1e-6; `check_weighted_equals_unweighted` asserts it.
"""

from __future__ import annotations

import collections
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review2"))

import _common as K                     # noqa: E402  (review2 helpers)
import a3_targets as A3                 # noqa: E402  (subset, a3 arm labels)
from _common import C                   # noqa: E402
from robojudge import ranking as rankmod        # noqa: E402
from robojudge.judge import aggregate as aggmod  # noqa: E402

ROOT = REPO / "runs/review3-2026-09-22"
C.REVIEW_ROOT = ROOT
A3_JSON = REPO / "runs/review2-2026-09-07/a3/a3.json"

SCHEMES = ["session", "rater", "site", "drop-dominant", "site-equal", "rater-equal"]
A3_NAME = {"session": "session (campaign unit)", "rater": "rater", "site": "site"}
DELTAS = [0.05, 0.10, 0.20, 0.30, 0.50, 1.00]

# label -> (status, source, args)
ARMS: dict[str, tuple[str, str, tuple]] = {
    "roboreward_4b/video":       ("registered", "judge", ("full-2026-08", "roboreward_4b", "video", False)),
    "roboreward_8b/video":       ("registered", "judge", ("full-2026-08", "roboreward_8b", "video", False)),
    "cosmos_reason2_8b/video":   ("registered", "judge", ("full-2026-08", "cosmos_reason2_8b", "video", False)),
    "qwen25vl_7b/video":         ("registered", "judge", ("full-2026-08", "qwen25vl_7b", "video", False)),
    "internvl3_8b/video":        ("registered", "judge", ("full-2026-08", "internvl3_8b", "video", False)),
    "siglip2_b16/video":         ("registered", "judge", ("full-2026-08", "siglip2_b16", "video", False)),
    "roboreward_4b/video#clean": ("registered", "judge", ("full-2026-08", "roboreward_4b", "video", True)),
    "roboreward_8b/video#clean": ("registered", "judge", ("full-2026-08", "roboreward_8b", "video", True)),
    "qwen25vl_72b/video":        ("exploratory", "judge", ("appendix72b-2026-08-15", "qwen25vl_72b", "video", False)),
    "llmv_qwen35_9b/video":      ("exploratory", "judge", ("llmv-2026-09-04", "llmv_qwen35_9b", "video", False)),
    "HUMAN partial_success":     ("human-ceiling", "index", ("partial_success",)),
    "HUMAN binary_success":      ("human-ceiling", "index", ("binary_success",)),
}
MATCHED_ARMS = [a for a in ARMS if not a.endswith("#clean")]


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def load_scores() -> dict[str, dict]:
    clean = C.read_clean_ids()
    out = {}
    for label, (_, src, args) in ARMS.items():
        if src == "judge":
            tag, judge, arm, use_clean = args
            out[label], _ = C.arm_scores(tag, judge, arm,
                                         clean_ids=clean if use_clean else None)
        else:
            out[label] = K.index_field(args[0])
    return out


def matched_sessions(st: C.SessionTable, scores: dict) -> tuple[set[str], dict]:
    """Sessions every non-clean arm scored, plus who limits the intersection."""
    own = {l: set(C.arm_preferences(scores[l], st).session_ids) for l in MATCHED_ARMS}
    inter = set.intersection(*own.values())
    info = {}
    for l in MATCHED_ARMS:
        others = set.intersection(*(own[o] for o in MATCHED_ARMS if o != l))
        info[l] = {"n_own": len(own[l]),
                   "n_lost_only_because_of_this_arm": len(others - own[l])}
    return inter, info


# ---------------------------------------------------------------------------
# weighted Bradley-Terry bootstrap (core.group_bootstrap + session weights)
# ---------------------------------------------------------------------------


def _weighted(cmp: rankmod.Comparisons, w: np.ndarray) -> rankmod.Comparisons:
    """The same comparisons with each session's win credit multiplied by w."""
    assert cmp.n_sessions == w.size
    return rankmod.Comparisons(cmp.policies, cmp.a_idx, cmp.b_idx,
                               cmp.w_ab * w, cmp.w_ba * w)


def equal_weights(paired_ids: list[str], unit: dict) -> np.ndarray:
    """Every cluster carries equal total weight; weights sum to N."""
    n_c = collections.Counter(unit[s] for s in paired_ids)
    n, k = len(paired_ids), len(n_c)
    return np.array([n / (k * n_c[unit[s]]) for s in paired_ids])


def weighted_group_bootstrap(human, arms, *, weight_unit: dict | None,
                             clusters: dict | None, n_draws: int,
                             seed: int = C.SEED, ridge: float = C.RIDGE,
                             ones: bool = False) -> C.GroupResult:
    """`core.group_bootstrap` with session weights in the win-count accumulation.

    Weights are fixed from the cohort (1/n_cluster, rescaled to sum to N); a
    resampled cluster brings its sessions with their weights, so every drawn
    cluster copy carries equal weight.  `ones=True` uses all-ones weights (the
    equality check).
    """
    keys = {a.label: C.group_key(human, a.induced) for a in arms}
    ref = keys[arms[0].label]
    assert all(k == ref for k in keys.values()), "arms do not share a session index"
    idx, _ = C._aligned(human, arms[0].induced)
    paired_ids = [human.session_ids[i] for i in idx]
    w = np.ones(len(idx)) if ones else equal_weights(paired_ids, weight_unit)

    h = _weighted(rankmod.build_comparisons(
        [human.policy_a[i] for i in idx], [human.policy_b[i] for i in idx],
        [human.preference[i] for i in idx], C.POLICIES), w)
    j_cmp = {}
    for a in arms:
        _, j_idx = C._aligned(human, a.induced)
        j_cmp[a.label] = _weighted(rankmod.build_comparisons(
            [a.induced.policy_a[i] for i in j_idx], [a.induced.policy_b[i] for i in j_idx],
            [a.induced.preference[i] for i in j_idx], C.POLICIES), w)

    h_point = rankmod.bt_log_strengths(rankmod.win_matrix(h), ridge=ridge)
    j_point = {k: rankmod.bt_log_strengths(rankmod.win_matrix(v), ridge=ridge)
               for k, v in j_cmp.items()}
    h_draws = np.full((n_draws, C.N_POLICIES), np.nan)
    a_draws = {k: np.full((n_draws, C.N_POLICIES), np.nan) for k in j_cmp}

    rng = np.random.default_rng(seed)
    n = h.n_sessions
    flat = None
    if clusters is not None:
        by: dict = {}
        for pos, sid in enumerate(paired_ids):
            by.setdefault(clusters[sid], []).append(pos)
        groups_ = [v for _, v in sorted(by.items(), key=lambda kv: str(kv[0]))]
        n_cl = len(groups_)
        flat = np.concatenate([np.asarray(g, dtype=np.int64) for g in groups_])
        lens = np.array([len(g) for g in groups_], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    for d in range(n_draws):
        if flat is None:
            sel = rng.integers(0, n, size=n)
        else:
            pick = rng.integers(0, n_cl, size=n_cl)
            L = lens[pick]
            out_start = np.concatenate([[0], np.cumsum(L)[:-1]])
            which = np.repeat(np.arange(pick.size), L)
            sel = flat[starts[pick][which] + (np.arange(int(L.sum())) - out_start[which])]
        h_draws[d] = rankmod.bt_log_strengths(rankmod.win_matrix(h, sel),
                                              ridge=ridge, init=h_point)
        for k, cmpk in j_cmp.items():
            a_draws[k][d] = rankmod.bt_log_strengths(
                rankmod.win_matrix(cmpk, sel), ridge=ridge, init=j_point[k])
    return C.GroupResult(labels=[a.label for a in arms], session_ids=paired_ids,
                         human_point=h_point, human_draws=h_draws,
                         arm_point=j_point, arm_draws=a_draws,
                         n_sessions=n, n_draws=n_draws, seed=seed)


def check_weighted_equals_unweighted(st, specs, units) -> dict:
    """All-ones weights reproduce the unweighted fit (point and 20 site draws)."""
    human = st.human()
    arm = specs["roboreward_4b/video"]
    a = weighted_group_bootstrap(human, [arm], weight_unit=None, clusters=units["site"],
                                 n_draws=20, ones=True)
    b = C.group_bootstrap(human, [arm], clusters=units["site"], n_draws=20)
    d_point = max(np.abs(a.human_point - b.human_point).max(),
                  np.abs(a.arm_point[arm.label] - b.arm_point[arm.label]).max())
    d_draws = max(np.abs(a.human_draws - b.human_draws).max(),
                  np.abs(a.arm_draws[arm.label] - b.arm_draws[arm.label]).max())
    assert d_point <= 1e-6 and d_draws <= 1e-6, (d_point, d_draws)
    return {"max_abs_diff_point_full_data": float(d_point),
            "max_abs_diff_20_site_draws": float(d_draws), "tol": 1e-6, "passed": True}


# ---------------------------------------------------------------------------
# per-group statistics
# ---------------------------------------------------------------------------


def human_stats(g, i1: int, i2: int) -> dict:
    hd, hp = g.human_draws, g.human_point
    top = int(np.argmax(hp))
    order = np.argsort(-hp)
    o1, o2 = int(order[0]), int(order[1])

    def pwin(a, b):
        wd = 1.0 / (1.0 + np.exp(hd[:, b] - hd[:, a]))
        return (float(1.0 / (1.0 + np.exp(hp[b] - hp[a]))), list(C.percentile_ci(wd)))

    p12, ci12 = pwin(i1, i2)
    q12, qci = pwin(o1, o2)
    return {"n_sessions": g.n_sessions, "top1": C.POLICIES[top],
            "second": C.POLICIES[o2], "theta": hp.tolist(),
            "p_keeps_own_top1": float((C.top1_rows(hd) == top).mean()),
            "p_frozen1_beats_frozen2_point": p12, "p_frozen1_beats_frozen2_ci": ci12,
            "p_own1_beats_own2_point": q12, "p_own1_beats_own2_ci": qci}


def arm_stats(g, label: str) -> dict:
    hd, ad = g.human_draws, g.arm_draws[label]
    hp, ap = g.human_point, g.arm_point[label]
    H, E = C.top1_rows(hd), C.top1_rows(ad)
    pick, htop = int(np.argmax(ap)), int(np.argmax(hp))
    r = np.arange(hd.shape[0])
    regret = hd[r, H] - hd[r, E]
    winp = 1.0 / (1.0 + np.exp(-regret))
    tau_d = C.tau_rows(hd, ad)
    return {
        "n_sessions": g.n_sessions,
        "tau": float(C.tau_rows(hp, ap)[0]), "tau_ci": list(C.percentile_ci(tau_d)),
        "n_undefined_tau_draws": int(np.isnan(tau_d).sum()),
        "p_agree": float((E == H).mean()),
        "p_keep": float((E == pick).mean()),
        "regret_mean": float(regret.mean()), "regret_median": float(np.median(regret)),
        "regret_ci": list(C.percentile_ci(regret)),
        "p_regret_le": {f"{d:.2f}": float((regret <= d).mean()) for d in DELTAS},
        "winprob_mean": float(winp.mean()), "winprob_ci": list(C.percentile_ci(winp)),
        "point_top1": C.POLICIES[pick],
        "point_human_top1": C.POLICIES[htop],
        "point_human_rank_of_pick": int(list(np.argsort(-hp)).index(pick) + 1),
        "point_human_gap": float(hp[htop] - hp[pick]),
        "p_pick_is_human_last": float((hd.argmin(axis=1) == pick).mean()),
        "human_p_keeps_own_top1_on_cohort": float((H == htop).mean()),
        "pair_order_probability": {
            "policies": C.POLICIES,
            "human": (hd[:, :, None] > hd[:, None, :]).mean(axis=0).tolist(),
            "judge": (ad[:, :, None] > ad[:, None, :]).mean(axis=0).tolist()},
    }


# ---------------------------------------------------------------------------
# one scheme, both cohorts  (a worker)
# ---------------------------------------------------------------------------


def run_scheme(scheme: str, n_draws: int) -> dict:
    t0 = time.time()
    st = C.load_sessions()
    scores = load_scores()
    units = K.unit_maps(st)
    rater_of = units["rater"]
    dom_rater, dom_n = collections.Counter(rater_of.values()).most_common(1)[0]
    theta0 = C.group_bootstrap(st.human(), [C.ArmSpec(
        "x", C.arm_preferences(scores["roboreward_4b/video"], st), {})],
        n_draws=1).human_point
    order0 = np.argsort(-theta0)
    i1, i2 = int(order0[0]), int(order0[1])
    matched, _ = matched_sessions(st, scores)

    table = st
    if scheme == "drop-dominant":
        table = A3.subset(st, {s for s in st.session_ids if rater_of[s] != dom_rater})
    unit = {"rater": "rater", "site": "site", "site-equal": "site",
            "rater-equal": "rater"}.get(scheme)
    weighted = scheme.endswith("-equal")

    extra = {}
    if scheme == "session":
        specs0 = {l: C.ArmSpec(l, C.arm_preferences(scores[l], st), {}) for l in ARMS}
        extra["weighted_all_ones_check"] = check_weighted_equals_unweighted(st, specs0, units)
        print(f"[c1:{scheme}] weighted all-ones check passed "
              f"{extra['weighted_all_ones_check']}", flush=True)

    def run_cohort(tab, labels):
        human = tab.human()
        cl = None if unit is None else {s: units[unit][s] for s, *_ in tab.rows}
        specs = {l: C.ArmSpec(l, C.arm_preferences(scores[l], tab), {}) for l in labels}
        groups: dict = {}
        for l in labels:
            groups.setdefault(C.group_key(human, specs[l].induced), []).append(specs[l])
        arms_out, human_out = {}, None
        for arms in sorted(groups.values(), key=lambda a: -len(a)):
            t = time.time()
            if weighted:
                g = weighted_group_bootstrap(human, arms, weight_unit=cl, clusters=cl,
                                             n_draws=n_draws)
            else:
                g = C.group_bootstrap(human, arms, clusters=cl, n_draws=n_draws)
            hs = human_stats(g, i1, i2)
            if human_out is None or g.n_sessions > human_out["n_sessions"]:
                human_out = hs
            for l in g.labels:
                arms_out[l] = arm_stats(g, l)
            print(f"[c1:{scheme}] n={g.n_sessions} {len(arms)} arm(s) "
                  f"{[a.label for a in arms]} {time.time() - t:.0f}s", flush=True)
        return {"human": human_out, "arms": arms_out}

    own = run_cohort(table, list(ARMS))
    mt = A3.subset(table, matched & set(table.session_ids))
    mat = run_cohort(mt, MATCHED_ARMS)

    if scheme == "session":
        # LLMv's published 0.827: LLMv and RR-4B restricted to episodes both scored
        a_sc, b_sc = scores["llmv_qwen35_9b/video"], scores["roboreward_4b/video"]
        common = ({e for e, v in a_sc.items() if v is not None}
                  & {e for e, v in b_sc.items() if v is not None})
        sp = [C.ArmSpec("llmv_qwen35_9b/video", C.arm_preferences(
                  aggmod.restrict_scores(a_sc, common), st), {}),
              C.ArmSpec("roboreward_4b/video", C.arm_preferences(
                  aggmod.restrict_scores(b_sc, common), st), {})]
        g = C.group_bootstrap(st.human(), sp, n_draws=n_draws)
        extra["llmv_rr4b_common"] = {l: arm_stats(g, l) for l in g.labels}
        extra["llmv_rr4b_common"]["n_sessions"] = g.n_sessions

    return {"scheme": scheme, "n_draws": n_draws, "seconds": time.time() - t0,
            "n_sessions_available": len(table.rows),
            "dominant_rater_sessions": dom_n,
            "frozen_pair": [C.POLICIES[i1], C.POLICIES[i2]],
            "own": own, "matched": mat, "extra": extra}


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def c3_baselines(st) -> dict:
    labels = K.human_labels(st)
    ids = st.session_ids
    out = {"n_sessions": len(ids),
           "human_label_counts": dict(collections.Counter(labels.values()))}
    for name, pref in (("always_tie", "TIE"), ("always_A", "A")):
        ind = types.SimpleNamespace(session_ids=ids, preference=[pref] * len(ids))
        cr = K.credit(ind, labels)
        out[name] = {"accuracy_ties_half": float(cr.mean()),
                     "session_bootstrap_ci": list(K.cluster_mean_ci(cr, ids, None))}
    return out


def overconfidence(parts) -> dict:
    out = {}
    arms = parts["session"]["own"]["arms"]
    for l in ARMS:
        a = arms[l]
        u = aggmod.uncertainty_where_humans_are(
            {"pair_order_probability": a["pair_order_probability"]})
        out[l] = {"n_over": u["n_judge_over_confident"],
                  "n_uncertain": u["n_human_uncertain_pairs"],
                  "n_sessions": a["n_sessions"]}
    return out


def reproduction(parts) -> dict:
    a3 = json.loads(A3_JSON.read_text())["configs"]
    dd = [k for k in a3 if k.startswith("drop dominant")][0]
    names = dict(A3_NAME, **{"drop-dominant": dd})
    rows, ok = [], True
    for sc, a3n in names.items():
        for l, ref in a3[a3n]["arms"].items():
            mine = parts[sc]["own"]["arms"][l]
            same = (mine["p_agree"] == ref["p_top1_agree"]
                    and mine["p_keep"] == ref["p_judge_keeps_own_top1"]
                    and abs(mine["tau"] - ref["tau"]) < 1e-12
                    and np.allclose(mine["tau_ci"], ref["tau_ci"], atol=1e-12, rtol=0))
            ok &= same
            rows.append({"scheme": sc, "arm": l, "exact": bool(same),
                         "p_agree": [mine["p_agree"], ref["p_top1_agree"]],
                         "p_keep": [mine["p_keep"], ref["p_judge_keeps_own_top1"]],
                         "tau": [mine["tau"], ref["tau"]],
                         "tau_ci": [mine["tau_ci"], ref["tau_ci"]]})
        h, rh = parts[sc]["own"]["human"], a3[a3n]["human"]
        hsame = (h["p_keeps_own_top1"] == rh["p_keeps_own_top1"] and h["top1"] == rh["top1"])
        ok &= hsame
        rows.append({"scheme": sc, "arm": "HUMAN reference", "exact": bool(hsame),
                     "p_keeps_own_top1": [h["p_keeps_own_top1"], rh["p_keeps_own_top1"]]})
    s = parts["session"]
    return {"a3_exact": bool(ok), "rows": rows,
            "qwen25vl_72b_session_own_p_agree": s["own"]["arms"]["qwen25vl_72b/video"]["p_agree"],
            "llmv_session_own_p_agree": s["own"]["arms"]["llmv_qwen35_9b/video"]["p_agree"],
            "llmv_session_own_n": s["own"]["arms"]["llmv_qwen35_9b/video"]["n_sessions"],
            "llmv_session_rr4b_common_p_agree":
                s["extra"]["llmv_rr4b_common"]["llmv_qwen35_9b/video"]["p_agree"],
            "llmv_session_rr4b_common_n": s["extra"]["llmv_rr4b_common"]["n_sessions"],
            "rr4b_on_llmv_common_p_agree":
                s["extra"]["llmv_rr4b_common"]["roboreward_4b/video"]["p_agree"]}


def f3(x):
    return f"{x:.3f}"


def render(n_draws: int, smoke: bool) -> None:
    partdir = ROOT / "c1" / "_parts" / f"d{n_draws}"
    parts = {s: json.loads((partdir / f"{s}.json").read_text()) for s in SCHEMES}
    st = C.load_sessions()
    scores = load_scores()
    matched, limit = matched_sessions(st, scores)
    c3 = c3_baselines(st)
    oc = overconfidence(parts)
    rep = reproduction(parts)
    if smoke:
        C.REVIEW_ROOT = ROOT / "c1" / "_smoke"

    status_order = ["registered", "exploratory", "human-ceiling"]

    def arm_rows(cohort, sc):
        rows = []
        for stt in status_order:
            for l, (s_, _, _) in ARMS.items():
                a = parts[sc][cohort]["arms"].get(l)
                if s_ != stt or a is None:
                    continue
                rows.append([l, stt, a["n_sessions"],
                             f"{a['point_top1']} (h-rank {a['point_human_rank_of_pick']}, "
                             f"gap {a['point_human_gap']:.3f})",
                             f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}",
                             f3(a["p_agree"]), f3(a["p_keep"]),
                             f"{a['regret_mean']:.3f} {K.rate_ci(*a['regret_ci'])}",
                             f"{a['winprob_mean']:.3f} {K.rate_ci(*a['winprob_ci'])}"]
                            + [f3(a["p_regret_le"][f"{d:.2f}"]) for d in DELTAS])
        return rows

    hdr = (["arm", "status", "n", "point pick (human rank, human θ gap)", "tau [95% CI]",
            "p_agree", "p_keep", "mean regret [95%]", "win-prob [95%]"]
           + [f"P(regret≤{d:.2f})" for d in DELTAS])

    def summary(cohort, key):
        rows = []
        for l, (s_, _, _) in ARMS.items():
            if l not in parts["session"][cohort]["arms"]:
                continue
            rows.append([l, s_] + [f3(parts[sc][cohort]["arms"][l][key]) for sc in SCHEMES])
        return C.md_table(["arm", "status"] + SCHEMES, rows)

    human_rows = []
    for sc in SCHEMES:
        for co in ("own", "matched"):
            h = parts[sc][co]["human"]
            human_rows.append([sc, co, h["n_sessions"], h["top1"], h["second"],
                               f3(h["p_keeps_own_top1"]),
                               f"{h['p_frozen1_beats_frozen2_point']:.3f} "
                               f"{K.rate_ci(*h['p_frozen1_beats_frozen2_ci'])}",
                               f"{h['p_own1_beats_own2_point']:.3f} "
                               f"{K.rate_ci(*h['p_own1_beats_own2_ci'])}"])

    fp = parts["session"]["frozen_pair"]
    md = [
        "# C1 — decision-level selection under six human-reference targets", "",
        f"{n_draws:,} paired draws per scheme, seed {C.SEED}. Human reference and arm "
        "refit on the same resample in every draw.", "",
        "## Reproduction checks", "",
        f"- a3.json (session, rater, site, drop-dominant; 8 registered arms; tau, tau CI, "
        f"p_agree, p_keep, human keep): **{'EXACT' if rep['a3_exact'] else 'NOT EXACT'}**"
        + ("" if n_draws == C.N_BOOTSTRAP else " (smoke run: a3 used 10,000 draws, so "
           "only the point tau can match)"),
        f"- weighted BT with all-ones weights vs unweighted: max |diff| "
        f"{parts['session']['extra']['weighted_all_ones_check']['max_abs_diff_point_full_data']:.1e} "
        f"(full-data point), "
        f"{parts['session']['extra']['weighted_all_ones_check']['max_abs_diff_20_site_draws']:.1e} "
        "(20 site draws); tolerance 1e-6: **passed**",
        f"- qwen25vl_72b session own-cohort p_agree: **{rep['qwen25vl_72b_session_own_p_agree']:.4f}** "
        "(registered 0.591)",
        f"- LLM-as-a-Verifier session p_agree: own cohort (n={rep['llmv_session_own_n']}) "
        f"**{rep['llmv_session_own_p_agree']:.4f}**; on the episodes shared with RR-4B "
        f"(n={rep['llmv_session_rr4b_common_n']}) **{rep['llmv_session_rr4b_common_p_agree']:.4f}** "
        f"(published 0.827; RR-4B there {rep['rr4b_on_llmv_common_p_agree']:.4f}, published 0.337)",
        "",
        "## Definitions", "",
        "- `p_agree`: share of draws where the arm's top-1 equals the human top-1 of the same draw.",
        "- `p_keep`: share of draws where the arm's top-1 equals its own point top-1.",
        "- `regret`: human log-strength of the human top-1 minus that of the arm's top-1, in the same draw (0 when they agree).",
        "- `win-prob`: sigmoid(regret) — human-model probability that the human winner beats the arm's pick (0.5 when they agree).",
        "- `P(regret≤δ)`: the regret curve; no single δ is primary.",
        "- `site-equal` / `rater-equal`: each session weighted 1/n_cluster (rescaled to sum to N) in both BT fits; clusters resampled.",
        "- Point pick columns use the scheme's point human θ (weighted for the equal-weight schemes).", "",
        "## Cohorts", "",
        f"- **own**: each arm on the sessions it scored. **matched**: the {len(matched):,} "
        "sessions scored by all 10 non-clean arms. Clean twins appear only in own.",
        "", C.md_table(["arm", "sessions scored (own)", "matched sessions lost only because of this arm"],
                       [[l, v["n_own"], v["n_lost_only_because_of_this_arm"]]
                        for l, v in limit.items()]), "",
        "## Summary: p_agree across schemes", "", "### own cohort", "",
        summary("own", "p_agree"), "", "### matched cohort", "",
        summary("matched", "p_agree"), "",
        "## Summary: mean regret across schemes", "", "### own cohort", "",
        summary("own", "regret_mean"), "", "### matched cohort", "",
        summary("matched", "regret_mean"), "",
        "## Human reference per scheme", "",
        f"`frozen #1 vs #2` is `{fp[0]}` vs `{fp[1]}` fixed from the frozen ranking; "
        "`own #1 vs #2` is the scheme's own point top-2.", "",
        C.md_table(["scheme", "cohort", "n", "human top-1", "human #2", "P(keeps own top-1)",
                    "P(frozen #1 beats frozen #2) [95%]", "P(own #1 beats own #2) [95%]"],
                   human_rows), "",
    ]
    for sc in SCHEMES:
        md += [f"## Scheme `{sc}`", "",
               f"n sessions available: {parts[sc]['n_sessions_available']:,}", "",
               "### own cohort", "", C.md_table(hdr, arm_rows("own", sc)), "",
               "### matched cohort", "", C.md_table(hdr, arm_rows("matched", sc)), ""]
    lc = c3["human_label_counts"]
    md += ["## C3 — trivial evaluators, pairwise half-credit accuracy", "",
           f"Human labels on {c3['n_sessions']:,} sessions: {lc}. Scoring: match 1, "
           "call vs tie 0.5, opposite 0.", "",
           C.md_table(["evaluator", "accuracy", "95% session bootstrap (2,000 draws)"],
                      [[k, f3(c3[k]["accuracy_ties_half"]),
                        K.rate_ci(*c3[k]["session_bootstrap_ci"])]
                       for k in ("always_tie", "always_A")]), "",
           "## Over-confidence on human-ambiguous pairs (session scheme, own cohort)", "",
           "Pairs with human bootstrap P(i above j) in [0.2, 0.8]; the arm is over-confident "
           "when it orders the pair in ≥95% of the same draws (mute pairs excluded, as in "
           "`aggregate.uncertainty_where_humans_are`).", "",
           C.md_table(["arm", "n", "over-confident / ambiguous"],
                      [[l, v["n_sessions"], f"{v['n_over']} / {v['n_uncertain']}"]
                       for l, v in oc.items()]), ""]

    payload = {"meta": {"n_draws": n_draws, "seed": C.SEED, "schemes": SCHEMES,
                        "deltas": DELTAS, "arms": {l: v[0] for l, v in ARMS.items()},
                        "n_matched": len(matched), "matched_limits": limit,
                        "worker_seconds": {s: parts[s]["seconds"] for s in SCHEMES}},
               "reproduction": rep, "c3": c3, "overconfidence": oc,
               "schemes": {s: {k: v for k, v in parts[s].items()} for s in SCHEMES}}
    # the per-draw pair matrices are bulky and only feed the over-confidence table
    for s in SCHEMES:
        for co in ("own", "matched"):
            for a in payload["schemes"][s][co]["arms"].values():
                a.pop("pair_order_probability", None)
    d = C.write_outputs("c1", markdown="\n".join(md), payload=payload,
                        inputs=[C.SESSIONS_PARQUET, C.CLEAN_IDS, K.EPISODE_INDEX, A3_JSON]
                        + [partdir / f"{s}.json" for s in SCHEMES],
                        config={"n_bootstrap": n_draws, "schemes": SCHEMES,
                                "deltas": DELTAS, "arms": list(ARMS)},
                        row_counts={"arms": len(ARMS), "schemes": len(SCHEMES),
                                    "matched_sessions": len(matched)})
    print(f"[c1] wrote {d}; a3 exact: {rep['a3_exact']}")


def main() -> None:
    C.check_tau_matches_scipy()
    n_draws = (int(sys.argv[sys.argv.index("--draws") + 1])
               if "--draws" in sys.argv else C.N_BOOTSTRAP)
    if "--render" in sys.argv:
        render(n_draws, smoke=n_draws != C.N_BOOTSTRAP)
        return
    scheme = sys.argv[sys.argv.index("--scheme") + 1]
    assert scheme in SCHEMES, scheme
    out = run_scheme(scheme, n_draws)
    p = ROOT / "c1" / "_parts" / f"d{n_draws}" / f"{scheme}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, default=K.C._jsonable) + "\n")
    print(f"[c1:{scheme}] done in {out['seconds']:.0f}s -> {p}", flush=True)


if __name__ == "__main__":
    main()
