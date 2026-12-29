"""camera2 power and null check, run BEFORE the lock (CPU, campaign scores only).

How often do the two fixed result classes fire when there is no view effect
(null) and when the view loses half the signal (target)?

    cd robojudge && OMP_NUM_THREADS=1 uv run python <this file> [--sims 100 --draws 2000]

A simulated "variant" re-draws a share p of the evaluator's episode scores from
its own campaign score distribution, independently per episode:
  null 0.15 / 0.25  ~ hardware or kernel noise (InternVL kernel rerun 14.6%,
                      Cosmos torch rerun 23.1% of episode scores)
  target 0.50       ~ a view that carries half the signal
Paired bootstrap on the paper's session unit (shared resamples for human, V0,
variant), fastbt fits.  Classes: "view changes tau" = paired 95% interval of
tau(variant) - tau(V0) excludes 0; "view changes the pick" = point pick differs;
"view changes session agreement" = paired 95% interval of the difference in
pairwise accuracy with the human label (ties as half, review_a5's credit
1 - |w_h - w_j|, w = A 1 / TIE 0.5 / B 0) excludes 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RJ = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(RJ / "scripts" / "review3"))
sys.path.insert(0, str(RJ / "scripts" / "review5"))

import c1_selection as C1          # noqa: E402
from c1_selection import A3, C, rankmod   # noqa: E402
import fastbt as F                 # noqa: E402

EVALS = ["roboreward_4b/video", "roboreward_8b/video", "cosmos_reason2_8b/video",
         "qwen25vl_7b/video", "internvl3_8b/video", "siglip2_b16/video",
         "qwen25vl_72b/video", "llmv_qwen35_9b/video"]
LEVELS = {"null_0.15": 0.15, "null_0.25": 0.25, "target_0.50": 0.50}   # signal-loss levels (keys kept for the stored files)
OUT = RJ / "runs/rebuttal-2026-11/camera2/sim_power.json"


def both_ext_sessions() -> set[str]:
    from robojudge.judge import episodes as epmod
    eps, _ = epmod.read_index(str(C.INDEX_DIR))
    by: dict[str, list[bool]] = {}
    for e in eps:
        by.setdefault(e.session_id, []).append(
            "left" in e.videos_by_view and "right" in e.videos_by_view)
    return {s for s, v in by.items() if len(v) == 2 and all(v)}


W = {"A": 1.0, "TIE": 0.5, "B": 0.0}


def credit(human, ind) -> np.ndarray:
    return 1.0 - np.abs(np.array([W[p] for p in human.preference])
                        - np.array([W[p] for p in ind.preference]))


def cmp_of(ind):
    return rankmod.build_comparisons(ind.policy_a, ind.policy_b, ind.preference, C.POLICIES)


def run(sims: int, draws: int, evals: list[str]) -> dict:
    st, scores = C.load_sessions(), C1.load_scores()
    matched, _ = C1.matched_sessions(st, scores)
    cohorts = {"matched": matched, "both_exteriors": matched & both_ext_sessions()}
    k = C.N_POLICIES
    out = {"sims": sims, "draws": draws, "levels": LEVELS, "cohorts": {}}
    for cname, ids in cohorts.items():
        tab = A3.subset(st, ids)
        human = tab.human()
        hM = F.cmp_incidence(cmp_of(human))
        n = hM.shape[0]
        rng_b = np.random.default_rng(C.SEED)
        sel = rng_b.integers(0, n, size=(draws, n))
        hp = rankmod.bt_log_strengths(rankmod.win_matrix(cmp_of(human)), ridge=C.RIDGE)
        hd = F.fit_sel(hM, sel, hp, k)
        cnt = F.counts(sel, n)
        res = {"n_sessions": n}
        for lab in evals:
            sc = scores[lab]
            ep_ids = [f"{s}:{x}" for s in ids for x in "AB"]
            base = {e: sc[e] for e in ep_ids}
            ind0 = C.arm_preferences(base, tab)
            assert ind0.session_ids == human.session_ids, lab
            M0 = F.cmp_incidence(cmp_of(ind0))
            p0 = rankmod.bt_log_strengths(rankmod.win_matrix(cmp_of(ind0)), ridge=C.RIDGE)
            d0 = F.fit_sel(M0, sel, p0, k)
            t0 = C.tau_rows(hd, d0)
            a0 = cnt @ credit(human, ind0) / n
            pool = np.array([v for v in base.values()], dtype=float)
            rng = np.random.default_rng([C.SEED, EVALS.index(lab)])
            row = {}
            for lv, p in LEVELS.items():
                fire_tau = fire_pick = fire_acc = 0
                dtau = []
                for _ in range(sims):
                    pert = dict(base)
                    for e in ep_ids:
                        if rng.random() < p:
                            pert[e] = float(rng.choice(pool))
                    ind = C.arm_preferences(pert, tab)
                    M = F.cmp_incidence(cmp_of(ind))
                    pp = rankmod.bt_log_strengths(rankmod.win_matrix(cmp_of(ind)), ridge=C.RIDGE)
                    d = F.fit_sel(M, sel, pp, k)
                    diff = C.tau_rows(hd, d) - t0
                    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                    fire_tau += int(lo > 0 or hi < 0)
                    fire_pick += int(pp.argmax() != p0.argmax())
                    lo, hi = np.percentile(cnt @ credit(human, ind) / n - a0, [2.5, 97.5])
                    fire_acc += int(lo > 0 or hi < 0)
                    dtau.append(float(C.tau_rows(hp, pp)[0] - C.tau_rows(hp, p0)[0]))
                row[lv] = {"p_view_changes_tau": fire_tau / sims,
                           "p_view_changes_pick": fire_pick / sims,
                           "p_view_changes_agreement": fire_acc / sims,
                           "mean_point_dtau": float(np.mean(dtau))}
            res[lab] = row
            print(cname, lab, json.dumps(row), flush=True)
        out["cohorts"][cname] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--evals", nargs="*", default=EVALS)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    Path(a.out).write_text(json.dumps(run(a.sims, a.draws, a.evals), indent=1) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
