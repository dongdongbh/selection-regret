"""C6 — mean-score-per-policy aggregation beside induced-preference Bradley-Terry.

    # one worker per scheme (3 at most), then render
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review3/c6_meanscore.py --scheme session
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review3/c6_meanscore.py --scheme rater
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review3/c6_meanscore.py --scheme site
    uv run python scripts/review3/c6_meanscore.py --render
Add `--draws N` to every step for a smoke run (outputs go under `c6/_smoke/`).

For each arm and scheme, two rankings are built on the SAME resample:
  * BT-induced (the locked rule): `core.group_bootstrap`, unchanged, so these
    numbers are the campaign stream (checked against a3.json at render time);
  * mean score: per policy, the mean episode score over the arm's paired
    sessions in the resample.  The resample index `sel` is regenerated with the
    exact generator `core.group_bootstrap` uses (checked: the regenerated `sel`
    refits the human draws to 1e-9).
The human reference is always the human Bradley-Terry fit on that resample.
Mean score throws away which policy each episode faced; BT-induced keeps it.

The session worker also runs the jackknifes (over sessions and over raters)
that give the BCa acceleration for tau.
"""

from __future__ import annotations

import collections
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats as sps

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review2"))

import _common as K                     # noqa: E402
from _common import C                   # noqa: E402
from robojudge import ranking as rankmod  # noqa: E402

ROOT = REPO / "runs/review3-2026-09-22"
A3_JSON = REPO / "runs/review2-2026-09-07/a3/a3.json"
SCHEMES = ["session", "rater", "site"]
A3_NAME = {"session": "session (campaign unit)", "rater": "rater", "site": "site"}
AGGS = ["bt", "mean"]

# label -> (source, args)
ARMS: dict[str, tuple[str, tuple]] = {
    "roboreward_4b/video":       ("judge", ("full-2026-08", "roboreward_4b", "video", False)),
    "roboreward_8b/video":       ("judge", ("full-2026-08", "roboreward_8b", "video", False)),
    "cosmos_reason2_8b/video":   ("judge", ("full-2026-08", "cosmos_reason2_8b", "video", False)),
    "qwen25vl_7b/video":         ("judge", ("full-2026-08", "qwen25vl_7b", "video", False)),
    "internvl3_8b/video":        ("judge", ("full-2026-08", "internvl3_8b", "video", False)),
    "siglip2_b16/video":         ("judge", ("full-2026-08", "siglip2_b16", "video", False)),
    "roboreward_4b/video#clean": ("judge", ("full-2026-08", "roboreward_4b", "video", True)),
    "roboreward_8b/video#clean": ("judge", ("full-2026-08", "roboreward_8b", "video", True)),
    "qwen25vl_72b/video":        ("judge", ("appendix72b-2026-08-15", "qwen25vl_72b", "video", False)),
    "llmv_qwen35_9b/video":      ("judge", ("llmv-2026-09-04", "llmv_qwen35_9b", "video", False)),
    "HUMAN partial_success":     ("index", ("partial_success",)),
}
REGISTERED = list(ARMS)[:8]


def load_scores() -> dict[str, dict]:
    clean = C.read_clean_ids()
    out = {}
    for label, (src, args) in ARMS.items():
        if src == "judge":
            tag, judge, arm, use_clean = args
            out[label], _ = C.arm_scores(tag, judge, arm,
                                         clean_ids=clean if use_clean else None)
        else:
            out[label] = K.index_field(args[0])
    return out


# ---------------------------------------------------------------------------
# the resample stream, regenerated exactly as core.group_bootstrap draws it
# ---------------------------------------------------------------------------


def sel_stream(paired_ids: list[str], clusters: dict | None, n_draws: int,
               seed: int = C.SEED):
    rng = np.random.default_rng(seed)
    n = len(paired_ids)
    if clusters is None:
        for _ in range(n_draws):
            yield rng.integers(0, n, size=n)
        return
    by: dict = {}
    for pos, sid in enumerate(paired_ids):
        by.setdefault(clusters[sid], []).append(pos)
    groups_ = [v for _, v in sorted(by.items(), key=lambda kv: str(kv[0]))]
    k = len(groups_)
    flat = np.concatenate([np.asarray(g, dtype=np.int64) for g in groups_])
    lens = np.array([len(g) for g in groups_], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    for _ in range(n_draws):
        pick = rng.integers(0, k, size=k)
        L = lens[pick]
        out_start = np.concatenate([[0], np.cumsum(L)[:-1]])
        which = np.repeat(np.arange(pick.size), L)
        yield flat[starts[pick][which] + (np.arange(int(L.sum())) - out_start[which])]


class MeanScore:
    """Per-policy mean episode score over a weighted set of paired sessions."""

    def __init__(self, paired_ids, pol_of, scores):
        P = {p: i for i, p in enumerate(C.POLICIES)}
        self.pa = np.array([P[pol_of[s][0]] for s in paired_ids])
        self.pb = np.array([P[pol_of[s][1]] for s in paired_ids])
        self.sa = np.array([scores[f"{s}:A"] for s in paired_ids], dtype=float)
        self.sb = np.array([scores[f"{s}:B"] for s in paired_ids], dtype=float)
        self.n = len(paired_ids)

    def __call__(self, c: np.ndarray) -> np.ndarray:
        """`c` = how many times each paired session appears (weights)."""
        k = C.N_POLICIES
        num = (np.bincount(self.pa, c * self.sa, k) + np.bincount(self.pb, c * self.sb, k))
        den = np.bincount(self.pa, c, k) + np.bincount(self.pb, c, k)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den  # NaN for a policy absent from the resample

    def counts(self, sel: np.ndarray) -> np.ndarray:
        return np.bincount(sel, minlength=self.n).astype(float)


def top1_rows_nan(d: np.ndarray) -> np.ndarray:
    """argmax per row; a row with a NaN (absent policy) returns -1."""
    out = np.where(np.isnan(d), -np.inf, d).argmax(axis=1)
    out[np.isnan(d).any(axis=1)] = -1
    return out


def stats_block(hd, ad, hp, ap) -> dict:
    """Headline quantities for one arm and one aggregation, on shared draws."""
    H, E = C.top1_rows(hd), top1_rows_nan(ad)
    pick, htop = int(np.argmax(ap)), int(np.argmax(hp))
    r = np.arange(hd.shape[0])
    ok = E >= 0
    regret = np.full(hd.shape[0], np.nan)
    regret[ok] = hd[r[ok], H[ok]] - hd[r[ok], E[ok]]
    tau_d = C.tau_rows(hd, ad)
    return {
        "tau": float(C.tau_rows(hp, ap)[0]), "tau_ci": list(C.percentile_ci(tau_d)),
        "n_undefined_tau_draws": int(np.isnan(tau_d).sum()),
        "n_draws_policy_absent": int((~ok).sum()),
        "p_top1_agree": float((E == H).mean()),
        "p_keeps_own_top1": float((E == pick).mean()),
        "regret_mean": float(np.nanmean(regret)),
        "regret_ci": list(C.percentile_ci(regret)),
        "point_top1": C.POLICIES[pick],
        "point_human_rank_of_pick": int(list(np.argsort(-hp)).index(pick) + 1),
        "point_regret": float(hp[htop] - hp[pick]),
        "point_strengths": [float(x) for x in ap],
    }


# ---------------------------------------------------------------------------
# BCa
# ---------------------------------------------------------------------------


def bca_ci(draws: np.ndarray, point: float, jack: np.ndarray,
           level: float = C.CI_LEVEL) -> dict:
    """BCa percentile interval (Efron 1987).

    z0 uses the mid-rank count P(t* < t) + 0.5 P(t* = t) because tau is
    discrete (a multiple of 1/21) and many draws equal the point value.
    Acceleration from the jackknife; a = 0 when every jackknife value is equal.
    """
    v = draws[np.isfinite(draws)]
    eps = 1e-12
    p0 = ((v < point - eps).sum() + 0.5 * (np.abs(v - point) <= eps).sum()) / v.size
    p0 = min(max(p0, 1.0 / (2 * v.size)), 1 - 1.0 / (2 * v.size))
    z0 = float(sps.norm.ppf(p0))
    j = jack[np.isfinite(jack)]
    d = j.mean() - j
    ss = float((d ** 2).sum())
    a = 0.0 if ss == 0 else float((d ** 3).sum() / (6.0 * ss ** 1.5))
    za = sps.norm.ppf([(1 - level) / 2, 1 - (1 - level) / 2])
    adj = sps.norm.cdf(z0 + (z0 + za) / (1 - a * (z0 + za)))
    lo, hi = np.percentile(v, 100 * adj)
    return {"ci": [float(lo), float(hi)], "z0": z0, "a": a,
            "adjusted_levels": [float(x) for x in adj],
            "n_jack": int(j.size), "n_jack_distinct_values": int(np.unique(np.round(j, 12)).size),
            "n_jack_differing_from_point": int((np.abs(j - point) > eps).sum())}


# ---------------------------------------------------------------------------
# a worker
# ---------------------------------------------------------------------------


def run_scheme(scheme: str, n_draws: int) -> dict:
    t0 = time.time()
    st = C.load_sessions()
    assert all(a in C.POLICIES and b in C.POLICIES for _, a, b, _ in st.rows)
    pol_of = {s: (a, b) for s, a, b, _ in st.rows}
    scores = load_scores()
    units = K.unit_maps(st)
    rater_of = units["rater"]
    cl = None if scheme == "session" else units[scheme]
    human = st.human()
    specs = {l: C.ArmSpec(l, C.arm_preferences(scores[l], st), {}) for l in ARMS}
    groups: dict = {}
    for l in ARMS:
        groups.setdefault(C.group_key(human, specs[l].induced), []).append(specs[l])

    out: dict = {"scheme": scheme, "n_draws": n_draws, "arms": {}, "checks": {}}
    for arms in sorted(groups.values(), key=lambda a: -len(a)):
        t = time.time()
        g = C.group_bootstrap(human, arms, clusters=cl, n_draws=n_draws)
        ids = g.session_ids
        ms = {a.label: MeanScore(ids, pol_of, scores[a.label]) for a in arms}
        m_point = {l: m(np.ones(m.n)) for l, m in ms.items()}
        m_draws = {l: np.empty((n_draws, C.N_POLICIES)) for l in ms}

        # the regenerated stream must be the one group_bootstrap used
        idx, _ = C._aligned(human, arms[0].induced)
        h_cmp = rankmod.build_comparisons([human.policy_a[i] for i in idx],
                                          [human.policy_b[i] for i in idx],
                                          [human.preference[i] for i in idx], C.POLICIES)
        max_dev = 0.0
        for d, sel in enumerate(sel_stream(ids, cl, n_draws)):
            if d < 3:
                th = rankmod.bt_log_strengths(rankmod.win_matrix(h_cmp, sel),
                                              ridge=C.RIDGE, init=g.human_point)
                max_dev = max(max_dev, float(np.abs(th - g.human_draws[d]).max()))
            cnt = ms[arms[0].label].counts(sel)
            for l, m in ms.items():
                m_draws[l][d] = m(cnt)
        assert max_dev < 1e-9, f"regenerated stream diverges ({max_dev})"
        out["checks"][f"stream_n{g.n_sessions}"] = max_dev

        for l in g.labels:
            n_ties = specs[l].induced.n_ties
            out["arms"][l] = {
                "n_sessions": g.n_sessions, "n_induced_ties": int(n_ties),
                "induced_tie_rate": n_ties / g.n_sessions,
                "human_top1": C.top1(g.human_point),
                "human_p_keeps_own_top1": float(
                    (C.top1_rows(g.human_draws) == np.argmax(g.human_point)).mean()),
                "bt": stats_block(g.human_draws, g.arm_draws[l], g.human_point, g.arm_point[l]),
                "mean": stats_block(g.human_draws, m_draws[l], g.human_point, m_point[l]),
            }

        if scheme == "session":
            jack = jackknife(human, arms, ms, g, rater_of)
            for l in g.labels:
                for agg in AGGS:
                    tau_d = C.tau_rows(g.human_draws,
                                       g.arm_draws[l] if agg == "bt" else m_draws[l])
                    pt = out["arms"][l][agg]["tau"]
                    out["arms"][l][agg]["bca_session_jackknife"] = bca_ci(
                        tau_d, pt, jack["session"][l][agg])
                    out["arms"][l][agg]["bca_rater_jackknife"] = bca_ci(
                        tau_d, pt, jack["rater"][l][agg])
        print(f"[c6:{scheme}] n={g.n_sessions} {g.labels} {time.time() - t:.0f}s", flush=True)
    out["seconds"] = time.time() - t0
    return out


def jackknife(human, arms, ms, g, rater_of) -> dict:
    """Leave-one-out tau for every arm and aggregation: over sessions, over raters."""
    idx, _ = C._aligned(human, arms[0].induced)
    h_cmp = rankmod.build_comparisons([human.policy_a[i] for i in idx],
                                      [human.policy_b[i] for i in idx],
                                      [human.preference[i] for i in idx], C.POLICIES)
    j_cmp = {}
    for a in arms:
        _, j_idx = C._aligned(human, a.induced)
        j_cmp[a.label] = rankmod.build_comparisons(
            [a.induced.policy_a[i] for i in j_idx], [a.induced.policy_b[i] for i in j_idx],
            [a.induced.preference[i] for i in j_idx], C.POLICIES)
    n = len(g.session_ids)
    by_rater: dict = collections.defaultdict(list)
    for pos, s in enumerate(g.session_ids):
        by_rater[rater_of[s]].append(pos)
    leave = {"session": [np.array([i]) for i in range(n)],
             "rater": [np.array(v) for _, v in sorted(by_rater.items(), key=lambda kv: str(kv[0]))]}
    res = {}
    for kind, outs in leave.items():
        r = {a.label: {agg: np.empty(len(outs)) for agg in AGGS} for a in arms}
        for i, drop in enumerate(outs):
            keep = np.setdiff1d(np.arange(n), drop)
            hth = rankmod.bt_log_strengths(rankmod.win_matrix(h_cmp, keep),
                                           ridge=C.RIDGE, init=g.human_point)
            cnt = np.ones(n)
            cnt[drop] = 0.0
            for a in arms:
                l = a.label
                ath = rankmod.bt_log_strengths(rankmod.win_matrix(j_cmp[l], keep),
                                               ridge=C.RIDGE, init=g.arm_point[l])
                r[l]["bt"][i] = C.tau_rows(hth, ath)[0]
                r[l]["mean"][i] = C.tau_rows(hth, ms[l](cnt))[0]
        res[kind] = r
    return res


# ---------------------------------------------------------------------------
# exact permutation null for tau at n = 7
# ---------------------------------------------------------------------------


def permutation_null() -> dict:
    """Kendall tau of every permutation of 7 against the identity (5,040)."""
    k = C.N_POLICIES
    ident = np.arange(k, dtype=float)
    perms = np.array(list(itertools.permutations(range(k))), dtype=float)
    tau = C.tau_rows(np.tile(ident, (perms.shape[0], 1)), perms)
    s = np.rint(tau * C.N_PAIRS).astype(int)   # integer numerator, no float ties
    vals, cnt = np.unique(s, return_counts=True)
    return {"n_perm": int(perms.shape[0]), "numerators": s,
            "distribution": {f"{v}/21": int(c) for v, c in zip(vals, cnt)}}


def perm_p(null_s: np.ndarray, tau: float) -> float:
    t = int(round(tau * C.N_PAIRS))
    return float((null_s >= t).mean() if t >= 0 else (null_s <= t).mean())


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def render(parts_dir: Path, n_draws: int) -> None:
    parts = {s: json.loads((parts_dir / f"{s}.json").read_text()) for s in SCHEMES}
    null = permutation_null()
    ns = null.pop("numerators")
    crit = min(t for t in range(-21, 22, 2) if (ns >= t).mean() <= 0.05)

    # the BT-induced numbers must reproduce a3 exactly (full run only)
    a3_check = {}
    if n_draws == C.N_BOOTSTRAP:
        a3 = json.loads(A3_JSON.read_text())["configs"]
        for s in SCHEMES:
            for l in REGISTERED:
                a, b = a3[A3_NAME[s]]["arms"][l], parts[s]["arms"][l]["bt"]
                diffs = [abs(a["tau"] - b["tau"]),
                         *(abs(x - y) for x, y in zip(a["tau_ci"], b["tau_ci"])),
                         abs(a["p_top1_agree"] - b["p_top1_agree"]),
                         abs(a["p_judge_keeps_own_top1"] - b["p_keeps_own_top1"]),
                         abs(a["human_theta_gap_winner_minus_pick"] - b["point_regret"])]
                a3_check[f"{s}|{l}"] = max(diffs)
        worst = max(a3_check.values())
        assert worst < 1e-9, f"BT-induced does not reproduce a3.json ({worst})"

    f, ci = C.fmt, K.ci_str
    md = ["# C6 — mean score per policy beside induced-preference Bradley-Terry", ""]
    md += ["## What the pre-registration says about the mean score", "",
           "The lock header of the registered protocol (not released; "
           "the paper's appendix gives the registered rules) reads: *\"(4) aggregation = induced-preference Bradley–Terry (the "
           "validated layer), never mean score\"*. The current page "
           "(the revised protocol, not released) reads: *\"Aggregation: use "
           "induced-preference Bradley–Terry, which is the layer we validated. Never use "
           "the mean score.\"* The only reason given is that the BT layer is the validated "
           "one (it reproduces the frozen human ranking to 5e-07 when fed human "
           "preferences). The lock-meeting brief (not released) adds only: "
           "*\"keep the induced-preference rule as the single pre-stated rule; mean score "
           "is computed nowhere.\"* No statistical argument against the mean score is "
           "stated anywhere.", ""]
    md += ["## How to read this", "",
           "Both rankings are built on the same resample. The reference is always the "
           "human Bradley-Terry fit on that resample. **Mean score ignores the pairing**: "
           "it averages each policy's episode scores without regard to which policy the "
           "episode was compared against, so an easy or hard set of opponents is not "
           "corrected for. Mean score uses the same paired sessions as BT-induced (both "
           "sides scored), so the two columns differ only in the aggregation.", "",
           "Columns: tau [95% percentile CI]; P(agree) = P(arm top-1 = human top-1); "
           "P(keep) = P(arm keeps its own point top-1); regret = human log-strength given "
           "up by the arm's pick, averaged over draws [95% CI]; top-1 = point pick "
           "(its human rank).", ""]
    for s in SCHEMES:
        rows = []
        for l in ARMS:
            a = parts[s]["arms"][l]
            row = [l, a["n_sessions"], f"{a['induced_tie_rate']:.3f}"]
            for agg in AGGS:
                b = a[agg]
                row += [f"{f(b['tau'])} {ci(*b['tau_ci'])}", f"{b['p_top1_agree']:.3f}",
                        f"{b['p_keeps_own_top1']:.3f}",
                        f"{b['regret_mean']:.3f} {K.rate_ci(*b['regret_ci'])}",
                        f"{b['point_top1']} ({b['point_human_rank_of_pick']})"]
            rows.append(row)
        h = parts[s]["arms"][REGISTERED[0]]
        md += [f"### {A3_NAME[s]} resampling", "",
               f"Human top-1 `{h['human_top1']}`, kept in "
               f"{h['human_p_keeps_own_top1']:.3f} of draws (full-index group).", "",
               C.md_table(["arm", "n", "induced tie rate",
                           "BT τ", "BT P(agree)", "BT P(keep)", "BT regret", "BT top-1",
                           "mean τ", "mean P(agree)", "mean P(keep)", "mean regret",
                           "mean top-1"], rows), ""]
        bad = [(l, agg, parts[s]["arms"][l][agg]["n_undefined_tau_draws"],
                parts[s]["arms"][l][agg]["n_draws_policy_absent"])
               for l in ARMS for agg in AGGS
               if parts[s]["arms"][l][agg]["n_undefined_tau_draws"]]
        if bad:
            md += ["Draws with undefined tau (tie or absent policy), excluded from the "
                   "intervals: " + "; ".join(f"`{l}` {agg}: {u} (absent {p})"
                                              for l, agg, u, p in bad), ""]

    md += ["## Exact permutation reference for τ at n = 7", "",
           f"All {null['n_perm']:,} permutations of 7 policies against a fixed ranking. "
           "The one-sided p is P(τ_null ≥ τ) for τ ≥ 0 and P(τ_null ≤ τ) for τ < 0. "
           f"The smallest τ with one-sided p ≤ 0.05 is **{crit}/21 = {crit / 21:+.3f}**. "
           "This null treats the human ranking as fixed and ignores its sampling noise.", "",
           "Null distribution (τ numerator over 21: count): "
           + ", ".join(f"{k}: {v}" for k, v in null["distribution"].items()), ""]
    rows = []
    for l in ARMS:
        a = parts["session"]["arms"][l]
        row = [l]
        for agg in AGGS:
            b = a[agg]
            bs, br = b["bca_session_jackknife"], b["bca_rater_jackknife"]
            row += [f(b["tau"]), f"{perm_p(ns, b['tau']):.4f}", ci(*b["tau_ci"]),
                    f"{ci(*bs['ci'])} (a={bs['a']:+.3f}, z0={bs['z0']:+.2f})",
                    f"{ci(*br['ci'])} (a={br['a']:+.3f})"]
        rows.append(row)
    md += ["## Permutation p and BCa vs percentile intervals (session bootstrap)", "",
           C.md_table(["arm",
                       "BT τ", "BT perm p", "BT percentile", "BT BCa, session jackknife",
                       "BT BCa, rater jackknife",
                       "mean τ", "mean perm p", "mean percentile",
                       "mean BCa, session jackknife", "mean BCa, rater jackknife"], rows), "",
           "BCa: bias correction z0 from the bootstrap draws (mid-rank count, because τ is "
           "discrete); acceleration a from a leave-one-out jackknife. With one session "
           "removed out of ~2,500 the point τ almost never moves, so the session "
           "jackknife often gives a = 0 and BCa reduces to bias-corrected percentile; the "
           "rater jackknife (leave one of 44 raters out) is shown beside it. Jackknife "
           "value counts are in c6.json.", ""]
    md += ["## Checks", "",
           "- The regenerated resample stream refits the human draws of "
           "`core.group_bootstrap` to within "
           f"{max(v for p in parts.values() for v in p['checks'].values()):.1e}.",
           ("- BT-induced numbers for the 8 registered arms reproduce "
            "`runs/review2-2026-09-07/a3/a3.json` (τ, τ CI, P(agree), P(keep), point "
            f"regret) to {max(a3_check.values()):.1e} in all three schemes."
            if a3_check else "- a3 cross-check skipped (smoke run)."),
           f"- {n_draws:,} draws, seed {C.SEED}, ridge {C.RIDGE}.", ""]

    payload = {"parts": parts, "permutation_null": {**null, "crit_numerator_p05": crit},
               "permutation_p": {l: {agg: perm_p(ns, parts["session"]["arms"][l][agg]["tau"])
                                     for agg in AGGS} for l in ARMS},
               "a3_crosscheck_max_abs_diff": a3_check, "n_draws": n_draws}
    C.write_outputs("c6", markdown="\n".join(md), payload=payload,
                    inputs=[C.SESSIONS_PARQUET, C.CLEAN_IDS, K.EPISODE_INDEX, A3_JSON],
                    config={"schemes": SCHEMES, "aggregations": AGGS, "arms": list(ARMS),
                            "n_draws_used": n_draws,
                            "mean_score_sessions": "paired sessions (both sides scored), "
                                                   "same set as BT-induced",
                            "bca_z0": "mid-rank", "bca_jackknife": ["session", "rater"]},
                    row_counts={"arms": len(ARMS), "schemes": len(SCHEMES)})
    print("[c6] rendered")


def main() -> None:
    C.check_tau_matches_scipy()
    n_draws = (int(sys.argv[sys.argv.index("--draws") + 1])
               if "--draws" in sys.argv else C.N_BOOTSTRAP)
    smoke = n_draws != C.N_BOOTSTRAP
    C.REVIEW_ROOT = ROOT / "c6" / "_smoke" if smoke else ROOT
    parts_dir = ROOT / "c6" / ("_smoke" if smoke else "") / "_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    if "--render" in sys.argv:
        render(parts_dir, n_draws)
        return
    scheme = sys.argv[sys.argv.index("--scheme") + 1]
    assert scheme in SCHEMES
    r = run_scheme(scheme, n_draws)
    (parts_dir / f"{scheme}.json").write_text(json.dumps(r, indent=1, default=C._jsonable))
    print(f"[c6:{scheme}] done in {r['seconds']:.0f}s")


if __name__ == "__main__":
    main()
