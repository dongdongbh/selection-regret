"""THE aggregation rule: per-episode judge scores -> one policy ranking.

There is exactly one rule, fixed before any model ran, and it is this:

1. A judge gives every episode a score.
2. For each evaluation session the humans judged, the judge's two scores for
   that session's A and B rollouts induce a preference: **A** if A scored
   higher, **B** if B scored higher, **TIE** if the two scores are equal.
3. Those induced preferences go into the *same* Bradley-Terry estimator the
   frozen human ranking used -- same tie rule (a tie is half a win to each
   side), same identifiability (mean log-strength = 0), same ridge, same
   session-level bootstrap, same seed.
4. The judge's policy ranking is its Bradley-Terry log-strengths, best first.

Using the identical estimator on both sides is the whole point: any difference
between the judge's leaderboard and the human leaderboard is then a difference
in the *scores*, not in how the scores were turned into a ranking.

Why not "mean score per policy": a mean is on the judge's own 1-5 scale, and a
judge that is uniformly generous or uniformly stingy would move it without
disagreeing with a single human comparison.  The induced-preference rule is
invariant to any increasing rescaling of a judge's scores, so it isolates the
disagreement the audit is about.  This alternative is NOT computed for any
hypothesis; it is lock question Q4.

Nothing in the RoboReward paper, the model cards or RoboRewardBench states a
rule for turning episode scores into a policy comparison (checked 2026-08-08),
so this layer is new work, not a reproduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import stats as _stats

from .. import ranking as rankmod

#: pinned bootstrap settings -- identical to the frozen human ranking
N_BOOTSTRAP = rankmod.DEFAULT_N_BOOTSTRAP
SEED = rankmod.DEFAULT_SEED
RIDGE = rankmod.DEFAULT_RIDGE
CI_LEVEL = rankmod.CI_LEVEL

PREF_A, PREF_B, PREF_TIE = "A", "B", "TIE"


@dataclass
class InducedPreferences:
    session_ids: list[str]
    policy_a: list[str]
    policy_b: list[str]
    preference: list[str]
    #: sessions dropped because at least one side had no usable score
    n_dropped_unscored: int
    n_dropped_reasons: dict[str, int]
    n_ties: int

    def counts(self) -> dict[str, int]:
        return {
            "n_sessions_used": len(self.session_ids),
            "n_dropped_unscored": self.n_dropped_unscored,
            "n_ties": self.n_ties,
            "dropped_reasons": dict(self.n_dropped_reasons),
        }


def induce_preferences(scores: Mapping[str, float | None],
                       sessions: Iterable[tuple[str, str, str]]) -> InducedPreferences:
    """Step 2 of the rule.

    ``scores`` maps ``"<session_id>:<slot>"`` to the judge's score or ``None``.
    ``sessions`` yields ``(session_id, policy_a, policy_b)``.
    """
    sids: list[str] = []
    pas: list[str] = []
    pbs: list[str] = []
    prefs: list[str] = []
    dropped = 0
    reasons: dict[str, int] = {}
    ties = 0
    for sid, pa, pb in sessions:
        sa = scores.get(f"{sid}:A")
        sb = scores.get(f"{sid}:B")
        if sa is None or sb is None:
            dropped += 1
            key = ("both_sides_unscored" if sa is None and sb is None
                   else "a_unscored" if sa is None else "b_unscored")
            reasons[key] = reasons.get(key, 0) + 1
            continue
        if sa > sb:
            pref = PREF_A
        elif sb > sa:
            pref = PREF_B
        else:
            pref = PREF_TIE
            ties += 1
        sids.append(sid)
        pas.append(pa)
        pbs.append(pb)
        prefs.append(pref)
    return InducedPreferences(sids, pas, pbs, prefs, dropped, reasons, ties)


def fit_ranking(induced: InducedPreferences, policies: Sequence[str], *,
                n_draws: int = N_BOOTSTRAP, seed: int = SEED,
                ridge: float = RIDGE) -> dict[str, Any]:
    """Steps 3-4: the judge's Bradley-Terry ranking with bootstrap CIs."""
    cmp = rankmod.build_comparisons(induced.policy_a, induced.policy_b,
                                    induced.preference, policies)
    res = rankmod.bootstrap_bt(cmp, n_draws=n_draws, seed=seed, ridge=ridge)
    lo, hi = rankmod.strength_cis(res.draws)
    diag = rankmod.bootstrap_diagnostics(res.draws, converged=res.converged,
                                         grad_max=res.grad_max)
    order = np.argsort(-res.point)
    return {
        "policies": list(policies),
        "theta": res.point,
        "draws": res.draws,
        "ci_lo": lo,
        "ci_hi": hi,
        "ranking": [policies[i] for i in order],
        "top1": policies[int(order[0])],
        "diagnostics": diag,
        "ci_estimand": rankmod.estimand_label(diag, ridge),
        "n_sessions": cmp.n_sessions,
    }


# ---------------------------------------------------------------------------
# agreement with the frozen human ranking
# ---------------------------------------------------------------------------


def _kendall(a: np.ndarray, b: np.ndarray) -> float:
    return float(_stats.kendalltau(a, b).statistic)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(_stats.spearmanr(a, b).statistic)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(_stats.pearsonr(a, b).statistic)


AGREEMENT_STATS = {"kendall_tau": _kendall, "spearman_rho": _spearman,
                   "pearson_r": _pearson}


def agreement(human_theta: np.ndarray, judge_theta: np.ndarray) -> dict[str, float]:
    return {name: fn(np.asarray(human_theta, float), np.asarray(judge_theta, float))
            for name, fn in AGREEMENT_STATS.items()}


def paired_bootstrap_agreement(human_pref: InducedPreferences,
                               judge_pref: InducedPreferences,
                               policies: Sequence[str], *,
                               n_draws: int = N_BOOTSTRAP, seed: int = SEED,
                               ridge: float = RIDGE,
                               level: float = CI_LEVEL) -> dict[str, Any]:
    """Session-level PAIRED bootstrap of the agreement statistics.

    One resample of the sessions is used to refit *both* the human ranking and
    the judge ranking, so the interval carries the correlation between the two
    sides instead of pretending they are independent.  Only sessions that both
    sides scored take part, so the two rankings are always fit on the same
    rows.
    """
    keep = set(judge_pref.session_ids)
    idx = [i for i, s in enumerate(human_pref.session_ids) if s in keep]
    if not idx:
        raise ValueError("no session is scored by both the humans and the judge")
    order = {s: i for i, s in enumerate(judge_pref.session_ids)}

    h = rankmod.build_comparisons(
        [human_pref.policy_a[i] for i in idx],
        [human_pref.policy_b[i] for i in idx],
        [human_pref.preference[i] for i in idx], policies)
    j_idx = [order[human_pref.session_ids[i]] for i in idx]
    j = rankmod.build_comparisons(
        [judge_pref.policy_a[i] for i in j_idx],
        [judge_pref.policy_b[i] for i in j_idx],
        [judge_pref.preference[i] for i in j_idx], policies)

    h_point = rankmod.bt_log_strengths(rankmod.win_matrix(h), ridge=ridge)
    j_point = rankmod.bt_log_strengths(rankmod.win_matrix(j), ridge=ridge)
    point = agreement(h_point, j_point)
    point["top1_agrees"] = float(
        policies[int(np.argmax(h_point))] == policies[int(np.argmax(j_point))])

    rng = np.random.default_rng(seed)
    n = h.n_sessions
    draws: dict[str, list[float]] = {k: [] for k in list(AGREEMENT_STATS) + ["top1_agrees"]}
    # per-pair "is i ranked above j" counts, on the SAME resamples, so the
    # human and judge probabilities below are directly comparable
    np_ = len(policies)
    pair_h = np.zeros((np_, np_), dtype=float)
    pair_j = np.zeros((np_, np_), dtype=float)
    for _ in range(n_draws):
        sel = rng.integers(0, n, size=n)
        ht = rankmod.bt_log_strengths(rankmod.win_matrix(h, sel), ridge=ridge,
                                      init=h_point)
        jt = rankmod.bt_log_strengths(rankmod.win_matrix(j, sel), ridge=ridge,
                                      init=j_point)
        for k, v in agreement(ht, jt).items():
            draws[k].append(v)
        draws["top1_agrees"].append(
            float(policies[int(np.argmax(ht))] == policies[int(np.argmax(jt))]))
        pair_h += (ht[:, None] > ht[None, :])
        pair_j += (jt[:, None] > jt[None, :])
    pair_h /= max(n_draws, 1)
    pair_j /= max(n_draws, 1)

    lo_q = 100.0 * (1.0 - level) / 2.0
    out: dict[str, Any] = {
        "n_sessions_paired": int(n),
        "n_draws": int(n_draws),
        "seed": int(seed),
        "ci_level": float(level),
        "point": point,
        "ci": {},
        "note": "one session resample refits BOTH rankings (paired bootstrap)",
    }
    for k, vals in draws.items():
        a = np.asarray(vals, dtype=float)
        a = a[np.isfinite(a)]
        out["ci"][k] = {
            "lo": float(np.percentile(a, lo_q)) if a.size else float("nan"),
            "hi": float(np.percentile(a, 100 - lo_q)) if a.size else float("nan"),
            "median": float(np.median(a)) if a.size else float("nan"),
            "n_finite_draws": int(a.size),
        }
    out["pair_order_probability"] = {
        "policies": list(policies),
        "human": pair_h.tolist(),
        "judge": pair_j.tolist(),
        "note": "entry [i][j] is the share of paired bootstrap draws in which "
                "policy i outranks policy j; both sides come from the SAME "
                "resamples",
    }
    return out


# ---------------------------------------------------------------------------
# the three reporting rules the lock states but the estimator above does not
# ---------------------------------------------------------------------------

#: prereg lock item (7): an arm with more than this share of unparseable
#: replies is reported non-compliant and kept out of the headline
MAX_PARSE_FAILURE_RATE = 0.05

#: a human pair this close to a coin flip is one the frozen human ranking
#: cannot separate.  The frozen ranking's own neighbour flip probabilities are
#: 2<->3 = 0.38, 3<->4 = 0.44, 4<->5 = 0.22, so this band is where the audit
#: has no ground truth to be right or wrong about.
HUMAN_UNCERTAIN_BAND = (0.20, 0.80)

#: a judge claiming an order this often is claiming to be sure
JUDGE_CONFIDENT_AT = 0.95


def compliance(collect_stats: Mapping[str, Any],
               *, max_rate: float = MAX_PARSE_FAILURE_RATE) -> dict[str, Any]:
    """Prereg lock item (7), applied rather than merely recorded.

    An arm whose replies cannot be parsed more than 5% of the time is reported
    NON-COMPLIANT and excluded from the headline.  It is still aggregated and
    still printed -- a judge that will not follow its own published output
    format is itself a finding -- but it does not enter the headline table.
    """
    rows = int(collect_stats.get("rows") or 0)
    failed = int(collect_stats.get("parse_failed") or 0)
    rate = (failed / rows) if rows else float("nan")
    ok = rows > 0 and rate <= max_rate
    # the locked regex on its own, for the side-by-side column: anything the
    # widened rule rescued counts as a failure under the locked rule
    bare = int(collect_stats.get("parse_ok_tag_bare") or 0)
    locked_rate = ((failed + bare) / rows) if rows else float("nan")
    return {
        "rows": rows,
        "parse_failed": failed,
        "exceptions": int(collect_stats.get("exceptions") or 0),
        "parse_failure_rate": rate,
        "threshold": max_rate,
        "compliant": bool(ok),
        "excluded_from_headline": not ok,
        "rule": "prereg lock item (7): >5% unparseable replies => "
                "non-compliant arm, reported but not in the headline",
        # --- both rules, side by side (deviation logged 2026-08-09) ---
        "headline_rule": "widened: the roster regex, OR a bare number inside "
                         "the judge's own declared answer tag",
        "n_rescued_by_widened_rule": bare,
        "parse_failure_rate_locked_regex": locked_rate,
        "compliant_locked_regex": bool(rows > 0 and locked_rate <= max_rate),
        "both_rules_note": "raw_output is stored for every episode, so either "
                           "rule can be re-derived without a GPU",
    }


def uncertainty_where_humans_are(paired: Mapping[str, Any], *,
                                 band: tuple[float, float] = HUMAN_UNCERTAIN_BAND,
                                 confident_at: float = JUDGE_CONFIDENT_AT
                                 ) -> dict[str, Any]:
    """Should-be-uncertain-where-humans-are.

    The frozen human ranking cannot separate its own middle: neighbouring
    policies swap in 22-44% of bootstrap draws.  A trustworthy evaluator should
    be unsure about exactly those pairs.  One that orders them with near
    certainty is not more accurate, it is over-confident, and it will hand a
    paper a leaderboard the data does not support.

    For every unordered pair of policies this takes the share of paired
    bootstrap draws in which the humans put i above j.  Pairs whose human share
    falls inside ``band`` are the ones the humans cannot call.  On those pairs
    it asks how often the judge nonetheless commits, meaning its own share is
    at least ``confident_at`` or at most ``1 - confident_at``.

    ``false_confidence_rate`` is that count over the number of human-uncertain
    pairs.  Low is good.  It is reported with the count, because with 7
    policies there are only a handful of such pairs and the rate alone would
    hide how few.
    """
    pp = paired.get("pair_order_probability")
    if not pp:
        return {"available": False,
                "reason": "no pair_order_probability in the paired bootstrap"}
    pols = list(pp["policies"])
    ph = np.asarray(pp["human"], dtype=float)
    pj = np.asarray(pp["judge"], dtype=float)
    lo, hi = band
    pairs, n_unc, n_over, n_agree_dir, n_mute = [], 0, 0, 0, 0
    for i in range(len(pols)):
        for k in range(i + 1, len(pols)):
            h, j = float(ph[i, k]), float(pj[i, k])
            j_rev = float(pj[k, i])
            # A judge commits to a pair only if it actually picks a DIRECTION.
            # Testing `j <= 1 - confident_at` alone is wrong: a degenerate arm
            # whose Bradley-Terry strengths are all exactly equal has
            # p(i>k) == p(k>i) == 0, which that test reads as "confidently
            # ranks k above i" when in truth the judge has no opinion at all.
            # Every blind arm is exactly this case (see manifest 6b), so the
            # naive test reported them as over-confident on 5/5 pairs when they
            # are mute on all of them.
            mute = (j + j_rev) < 0.5      # neither direction carries the draws
            confident = (not mute) and max(j, j_rev) >= confident_at
            uncertain = lo <= h <= hi
            if mute:
                n_mute += 1
            if uncertain:
                n_unc += 1
                if confident:
                    n_over += 1
            if not mute and ((h > 0.5) == (j > j_rev)):
                n_agree_dir += 1
            pairs.append({"a": pols[i], "b": pols[k],
                          "human_p_a_above_b": h, "judge_p_a_above_b": j,
                          "judge_p_b_above_a": j_rev,
                          "human_uncertain": bool(uncertain),
                          "judge_mute": bool(mute),
                          "judge_confident": bool(confident),
                          "judge_over_confident": bool(uncertain and confident)})
    n_pairs = len(pairs)
    return {
        "available": True,
        "band": [lo, hi],
        "judge_confident_at": confident_at,
        "n_pairs": n_pairs,
        "n_human_uncertain_pairs": n_unc,
        "n_judge_over_confident": n_over,
        "false_confidence_rate": (n_over / n_unc) if n_unc else float("nan"),
        "n_pairs_same_direction": n_agree_dir,
        "n_pairs_judge_mute": n_mute,
        "judge_is_degenerate": n_mute == n_pairs,
        "pairs": pairs,
        "rule": "on pairs the frozen human ranking cannot separate, count how "
                "often the judge still commits to an order; a judge with no "
                "direction at all on a pair is counted as mute, not confident",
    }


def restrict_scores(scores: Mapping[str, float | None],
                    keep_episode_ids: Iterable[str]) -> dict[str, float | None]:
    """Prereg lock item (6): the contamination-clean view of one arm.

    RoboReward was trained on 25.9% of the audit episodes (1,322 of 5,106), so
    every RoboReward number is reported twice, on all episodes and on the
    3,784 the model never saw.  This drops the contaminated episodes; the
    induced-preference rule then drops any session that loses either side, so
    the clean ranking is fit on strictly fewer sessions.  That is the honest
    version -- filling the gaps back in would reintroduce the contamination.
    """
    keep = set(keep_episode_ids)
    return {k: v for k, v in scores.items() if k in keep}


def blind_floor(tau_blind: float, tau_video: float) -> float:
    """Prereg §4: blind floor = tau(language-only) / tau(the judge with pixels)."""
    if tau_video == 0:
        return float("nan")
    return float(tau_blind) / float(tau_video)


def human_preferences_from_sessions(session_rows: Iterable[tuple[str, str, str, str]]
                                    ) -> InducedPreferences:
    """The human side in the same shape, straight from the frozen table."""
    sids, pas, pbs, prefs = [], [], [], []
    ties = 0
    for sid, pa, pb, pref in session_rows:
        sids.append(sid)
        pas.append(pa)
        pbs.append(pb)
        prefs.append(pref)
        if pref == PREF_TIE:
            ties += 1
    return InducedPreferences(sids, pas, pbs, prefs, 0, {}, ties)
