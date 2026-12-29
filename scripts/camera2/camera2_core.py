"""camera2 shared statistics: one evaluator under two views, paired.

Nothing statistical is new.  The bootstrap is the paper's `review.core.group_bootstrap`
(session unit, 10,000 draws, seed 20260802, human and every variant refit on the
same resample), per-variant statistics are `c1_selection.arm_stats`, frozen-choice
regret is c18's `hd[r, H] - hd[r, P]`, session agreement is review_a5's credit
1 - |w_h - w_j| (w = A 1 / TIE 0.5 / B 0), and verdict changes are
`report_card.rerun_block`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RJ = Path(__file__).resolve().parents[2]  # repository root
for p in ("scripts/review3", "scripts"):
    sys.path.insert(0, str(RJ / p))

import c1_selection as C1                 # noqa: E402
from c1_selection import A3, C            # noqa: E402
import report_card as RC                  # noqa: E402

W = {"A": 1.0, "TIE": 0.5, "B": 0.0}


def ci(x) -> list[float]:
    return [float(v) for v in C.percentile_ci(np.asarray(x, dtype=float))]


def boot_p(d) -> float:
    """Two-sided bootstrap p for a paired difference: 2 x the smaller tail at 0."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    return float(min(1.0, 2.0 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    order = sorted(ps, key=ps.get)
    m, run, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def both_ext_sessions() -> set[str]:
    from robojudge.judge import episodes as epmod
    eps, _ = epmod.read_index(str(C.INDEX_DIR))
    by: dict[str, list[bool]] = {}
    for e in eps:
        by.setdefault(e.session_id, []).append(
            "left" in e.videos_by_view and "right" in e.videos_by_view)
    return {s for s, v in by.items() if len(v) == 2 and all(v)}


def scored_sessions(scores: dict, ids: set[str]) -> set[str]:
    return {s for s in ids
            if scores.get(f"{s}:A") is not None and scores.get(f"{s}:B") is not None}


def compare(st, variants: dict[str, dict], base: str, ids: set[str],
            n_draws: int = C.N_BOOTSTRAP, human_arms: dict | None = None) -> dict:
    """All variants of one evaluator (plus optional human arms) on one cohort.

    The cohort is `ids` restricted to sessions every variant scored on both
    sides, so every variant shares one paired resample stream.
    """
    keep = set(ids)
    for sc in variants.values():
        keep = scored_sessions(sc, keep)
    for sc in (human_arms or {}).values():
        keep = scored_sessions(sc, keep)
    tab = A3.subset(st, keep)
    human = tab.human()
    allarms = dict(variants) | dict(human_arms or {})
    specs = [C.ArmSpec(l, C.arm_preferences(sc, tab), {}) for l, sc in allarms.items()]
    g = C.group_bootstrap(human, specs, n_draws=n_draws)
    hd, hp = g.human_draws, g.human_point
    r = np.arange(hd.shape[0])
    H = C.top1_rows(hd)
    hpref = np.array([W[p] for p in human.preference])
    rng = np.random.default_rng(C.SEED)            # session draws for agreement
    sel = rng.integers(0, len(hpref), size=(n_draws, len(hpref)))

    per, tau_d, freg_d, agr_d, win_d = {}, {}, {}, {}, {}
    for s in specs:
        a = C1.arm_stats(g, s.label)
        P = int(np.argmax(g.arm_point[s.label]))
        freg_d[s.label] = hd[r, H] - hd[r, P]
        win_d[s.label] = (C.top1_rows(g.arm_draws[s.label]) == H).astype(float)
        tau_d[s.label] = C.tau_rows(hd, g.arm_draws[s.label])
        cred = 1.0 - np.abs(hpref - np.array([W[p] for p in s.induced.preference]))
        agr_d[s.label] = cred[sel].mean(axis=1)
        per[s.label] = {
            "tau": a["tau"], "tau_ci": a["tau_ci"],
            "pick": a["point_top1"], "pick_reference_rank": a["point_human_rank_of_pick"],
            "frozen_regret_mean": float(freg_d[s.label].mean()),
            "frozen_regret_ci": ci(freg_d[s.label]),
            "winner_agreement": a["p_agree"],
            "session_agreement": float(cred.mean()), "session_agreement_ci": ci(agr_d[s.label]),
            "n_ties": int(sum(p == "TIE" for p in s.induced.preference)),
        }
    paired = {}
    for l in variants:
        if l == base:
            continue
        dt, dr, da = tau_d[l] - tau_d[base], freg_d[l] - freg_d[base], agr_d[l] - agr_d[base]
        dw = win_d[l] - win_d[base]
        ct, ca, cr = ci(dt), ci(da), ci(dr)
        paired[l] = {
            "dtau_point": per[l]["tau"] - per[base]["tau"], "dtau_ci": ct,
            "n_undefined_dtau_draws": int(np.isnan(dt).sum()),
            "dfrozen_regret_mean": float(dr.mean()), "dfrozen_regret_ci": cr,
            "dwinner_agreement": float(dw.mean()), "dwinner_agreement_ci": ci(dw),
            "dagreement_point": per[l]["session_agreement"] - per[base]["session_agreement"],
            "dagreement_ci": ca, "dagreement_p_boot": boot_p(da),
            "class_view_changes_pick": per[l]["pick"] != per[base]["pick"],
            "class_view_changes_tau": bool(ct[0] > 0 or ct[1] < 0),
            "class_view_changes_agreement": bool(ca[0] > 0 or ca[1] < 0),
            "class_view_changes_regret": bool(cr[0] > 0 or cr[1] < 0),
            "verdicts": RC.rerun_block(
                {e: v for e, v in variants[base].items() if e.split(":")[0] in keep},
                {e: v for e, v in variants[l].items() if e.split(":")[0] in keep}, tab),
        }
    if human_arms:
        for hl in human_arms:
            for l in variants:
                gap = tau_d[hl] - tau_d[l]
                per[l].setdefault("tau_gap_to", {})[hl] = {
                    "point": per[hl]["tau"] - per[l]["tau"], "ci": ci(gap)}
    return {"n_sessions": len(keep), "n_draws": n_draws, "base": base,
            "variants": per, "paired_vs_base": paired}
