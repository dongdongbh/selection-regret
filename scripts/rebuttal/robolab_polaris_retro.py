#!/usr/bin/env python3
"""RoboLab and PolaRiS retrospective: which policy does each DROID simulator pick, and what does it cost?

Inputs (all CLAIMED from the papers, copies in ../in/):
  RoboLab arXiv 2604.09860v4: Table I (page 6) overall success %, typed below from the
    LaTeX source table_overall.tex; Fig. 10 (page 8) RoboArena Elo, digitized from
    imgs/policy_scores_correlation.png.
  PolaRiS arXiv 2512.16881v2: Fig. 8 (page 11) PolaRiS sim score and RoboArena average
    progress, digitized from figures/roboarena_correlation.png.
  Our audit's human reference: runs/parse/dev/sessions.parquet (read only).

Digitizing: axis pixel positions come from the tick marks (printed per figure in the readout);
a marker's value is the centre of its bounding box, found by its exact fill colour.

Per simulator, on the four policies it shares with our audit (pi0, pi0-FAST, pi0.5,
PaliGemma-binning): the simulator's pick, the reference best, the regret, Pearson r,
Spearman rho, Kendall tau and MMRV (SIMPLER's formula, as in simpler_retro_v2.py).
Uncertainty:
  - simulator side: each policy's sim score is redrawn from Binomial(n, p)/n with n the
    episodes the paper prints (RoboLab 120 tasks x 10 = 1,200; PolaRiS 6 scenes x 50 = 300).
    PolaRiS scores are progress in [0, 1]; a Bernoulli has the largest variance of any
    [0, 1] variable with that mean, so this interval is wide on purpose.
  - reference side, RoboArena: no trial counts are printed in either paper, so none.
  - reference side, our audit: Bradley-Terry on the sessions among the four policies,
    10,000 session-level bootstrap draws (seed 20260802, the paper's), pick held fixed
    (frozen-choice regret in log-strength, as in the paper).
"""
import csv, datetime, hashlib, json, sys
import numpy as np
from PIL import Image
from scipy import ndimage, stats

IN = sys.argv[1]           # .../robolab-polaris-retro/in
SESSIONS = sys.argv[2]     # runs/parse/dev/sessions.parquet
RANKING_SRC = sys.argv[3]  # robojudge/src (for robojudge.ranking, read only)
OUT = sys.argv[4]
sys.path.insert(0, RANKING_SRC)
from robojudge import ranking  # noqa: E402

SEED = 20260802
DRAWS = 10000
SHARED = ["pi05_droid", "pi0_fast_droid", "pi0_droid", "paligemma_binning_droid"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def digitize(path, colours, x_ticks, y_ticks, box, tol):
    """Marker centre (bounding-box centre) in data units, by exact fill colour inside box."""
    im = np.asarray(Image.open(path).convert("RGB")).astype(int)
    r0, r1, c0, c1 = box
    xp, xv = zip(*x_ticks)
    yp, yv = zip(*y_ticks)
    fx = np.polyfit(xp, xv, 1)
    fy = np.polyfit(yp, yv, 1)
    out = {}
    for name, (col, min_px) in colours.items():
        if col is None:
            continue
        m = np.abs(im - np.array(col)).sum(2) <= tol
        mask = np.zeros_like(m)
        mask[r0:r1, c0:c1] = m[r0:r1, c0:c1]
        lab, n = ndimage.label(mask)
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        objs = [s for s, k in zip(ndimage.find_objects(lab), sizes) if k >= min_px]
        assert len(objs) == 1, (name, len(objs))
        rs, cs = objs[0]
        xc, yc = (cs.start + cs.stop - 1) / 2, (rs.start + rs.stop - 1) / 2
        out[name] = {"x": float(np.polyval(fx, xc)), "y": float(np.polyval(fy, yc)),
                     "px": [xc, yc], "bbox_px": [rs.stop - rs.start, cs.stop - cs.start]}
    resid = {"x_tick_fit_max_abs_resid": float(np.max(np.abs(np.polyval(fx, xp) - np.array(xv)))),
             "y_tick_fit_max_abs_resid": float(np.max(np.abs(np.polyval(fy, yp) - np.array(yv))))}
    return out, resid


def mmrv(sim, real):
    sim, real = np.asarray(sim), np.asarray(real)
    out = []
    for i in range(len(sim)):
        v = 0.0
        for j in range(len(sim)):
            if (sim[i] > sim[j]) != (real[i] > real[j]):
                v = max(v, abs(real[i] - real[j]))
        out.append(v)
    return float(np.mean(out))


def corr(sim, ref):
    s, r = np.asarray(sim, float), np.asarray(ref, float)
    return {"pearson": round(float(np.corrcoef(s, r)[0, 1]), 3),
            "spearman": round(float(stats.spearmanr(s, r)[0]), 3),
            "kendall_tau": round(float(stats.kendalltau(s, r)[0]), 3)}


def pick_report(sim, ref, unit_scale, unit):
    pols = list(sim)
    pick = max(pols, key=lambda p: sim[p])
    best = max(pols, key=lambda p: ref[p])
    ordered = sorted(pols, key=lambda p: -ref[p])
    return {"sim_pick": pick, "reference_best": best,
            "rank_of_pick_in_reference": 1 + sum(ref[p] > ref[pick] for p in pols),
            f"regret_{unit}": round(unit_scale * (ref[best] - ref[pick]), 1),
            f"gap_best_to_second_{unit}": round(unit_scale * (ref[ordered[0]] - ref[ordered[1]]), 1),
            **corr([sim[p] for p in pols], [ref[p] for p in pols]),
            "mmrv": round(mmrv([sim[p] for p in pols], [ref[p] for p in pols]), 3)}


def sim_pick_stability(sim_rate, n, rng):
    pols = list(sim_rate)
    p = np.clip(np.array([sim_rate[k] for k in pols]), 0, 1)
    d = rng.binomial(n, p, size=(DRAWS, len(pols))) / n
    top = d.argmax(axis=1)
    return {pols[i]: round(float(np.mean(top == i)), 4) for i in range(len(pols))}


rng = np.random.default_rng(SEED)

# ---- PolaRiS Fig. 8 ------------------------------------------------------------------------
pol_png = f"{IN}/polaris_src/figures/roboarena_correlation.png"
# tick centres: x ticks under the bottom spine (row 1798), y ticks left of the left spine (col 736)
pol_x = [(748, 0.0), (1273, 0.2), (1797, 0.4), (2321, 0.6), (2845, 0.8), (3369, 1.0)]
pol_y = [(1786, 0.0), (1466, 0.2), (1145, 0.4), (824, 0.6), (504, 0.8), (183, 1.0)]
pol_col = {"paligemma_binning_droid": ((91, 33, 182), 1000), "pi0_droid": ((147, 51, 234), 1500),
           "pi05_droid": ((124, 58, 237), 1000), "pi0_fast_droid": ((168, 85, 247), 1000)}
pol_pts, pol_fit = digitize(pol_png, pol_col, pol_x, pol_y, (175, 1778, 757, 3378), 12)
pol_sim = {p: pol_pts[p]["x"] for p in SHARED}
pol_ref = {p: pol_pts[p]["y"] for p in SHARED}
polaris = {
    "input": "CLAIMED: PolaRiS arXiv 2512.16881v2, Figure 8 (page 11), 'Correlation with RoboArena'; "
             "x = PolaRiS sim score (progress, 6 scenes x 50 rollouts, after 1k-step sim co-finetune), "
             "y = RoboArena average progress score (Section 5.2 text). Values digitized.",
    "printed": {"pearson": 0.98, "mmrv": 0.00},
    "digitized": {p: {"sim": round(pol_sim[p], 3), "roboarena_progress": round(pol_ref[p], 3)} for p in SHARED},
    "digitize_check": {**pol_fit, "marker_bbox_px": {p: pol_pts[p]["bbox_px"] for p in SHARED}},
    "vs_roboarena_progress": pick_report(pol_sim, pol_ref, 100, "progress_points"),
    "sim_pick_share_under_sim_noise_n300": sim_pick_stability(pol_sim, 300, rng),
}

# ---- RoboLab Table I and Fig. 10 -------------------------------------------------------------
# Table I, "Overall Metrics, Succ% / Score", table_overall.tex (arXiv v4 source); 120 tasks x N=10 episodes
rl_table = {"pi05_droid": 28.0, "pi0_fast_droid": 15.5, "groot_n1_6": 7.2, "pi0_droid": 5.0, "paligemma_binning_droid": 3.4}
rl_score = {"pi05_droid": 0.43, "pi0_fast_droid": 0.27, "groot_n1_6": 0.17, "pi0_droid": 0.12, "paligemma_binning_droid": 0.10}
rl_png = f"{IN}/robolab_src/imgs/policy_scores_correlation.png"
# frame and inward tick marks: x 0..50 at cols 198.5..1085.5, y 800..1800 at rows 634.5..35.5
rl_x = [(198.5, 0), (376.5, 10), (553.5, 20), (730.5, 30), (907.5, 40), (1085.5, 50)]
rl_y = [(634.5, 800), (514.5, 1000), (394.5, 1200), (274.5, 1400), (155.5, 1600), (35.5, 1800)]
rl_col = {"pi0_droid": ((59, 130, 246), 150), "pi0_fast_droid": ((245, 158, 11), 150),
          "pi05_droid": ((118, 185, 0), 150), "dreamzero": ((239, 68, 68), 150),
          "paligemma_binning_droid": ((107, 114, 128), 150)}
rl_pts, rl_fit = digitize(rl_png, rl_col, rl_x, rl_y, (37, 694, 200, 1085), 30)
rl_elo = {p: rl_pts[p]["y"] for p in rl_pts}
rl_sr_fig = {p: rl_pts[p]["x"] for p in rl_pts}
rl_sim4 = {p: rl_table[p] / 100 for p in SHARED}
rl_ref4 = {p: rl_elo[p] for p in SHARED}
five = SHARED + ["dreamzero"]
robolab = {
    "input": "CLAIMED: RoboLab arXiv 2604.09860v4. Sim success: Table I (page 6), 'Overall Metrics Succ%', "
             "120 tasks x N=10 episodes (Sec. IV and Appendix). Reference: Fig. 10 (page 8) RoboArena Elo, digitized.",
    "table_I_success_pct": rl_table,
    "table_I_score": rl_score,
    "printed_caption": {"policies": 4, "pearson": 0.68, "spearman": 1.00},
    "printed_in_figure_image": {"policies": 5, "pearson": 0.75, "spearman": 0.90,
                                "note": "the v4 figure plots DreamZero as a fifth point and prints r = 0.75, rho = 0.90; "
                                        "the caption says four policies, r = 0.68, rho = 1.00. DreamZero is not in Table I."},
    "digitized": {p: {"success_pct_from_figure": round(rl_sr_fig[p], 1), "roboarena_elo": round(rl_elo[p], 0)} for p in five},
    "digitize_check": {**rl_fit,
                       "figure_x_minus_table_I_pct": {p: round(rl_sr_fig[p] - rl_table[p], 2) for p in SHARED}},
    "recomputed_4_policies_figure_values": corr([rl_sr_fig[p] for p in SHARED], [rl_elo[p] for p in SHARED]),
    "recomputed_5_policies_figure_values": corr([rl_sr_fig[p] for p in five], [rl_elo[p] for p in five]),
    "vs_roboarena_elo": pick_report(rl_sim4, rl_ref4, 1, "elo"),
    "sim_pick_share_under_sim_noise_n1200": sim_pick_stability(rl_sim4, 1200, rng),
}
d_elo = rl_elo["pi05_droid"] - rl_elo["pi0_fast_droid"]
robolab["elo_gap_pi05_minus_pi0_fast"] = {"elo": round(d_elo, 1),
                                          "win_prob": round(1 / (1 + 10 ** (-d_elo / 400)), 3)}

# ---- Our audit's human reference on the four shared policies ----------------------------------
if SESSIONS.endswith(".parquet"):  # the shipped session table
    import pyarrow.parquet as pq
    _all = pq.read_table(SESSIONS, columns=["policy_a", "policy_b", "preference"]).to_pylist()
else:
    _all = list(csv.DictReader(open(SESSIONS)))
rows = [r for r in _all if r["policy_a"] in SHARED and r["policy_b"] in SHARED]
cmp = ranking.build_comparisons([r["policy_a"] for r in rows], [r["policy_b"] for r in rows],
                                [r["preference"] for r in rows], SHARED)
pairs = {}
for r in rows:
    k = " vs ".join(sorted([r["policy_a"], r["policy_b"]]))
    pairs[k] = pairs.get(k, 0) + 1
boot = ranking.bootstrap_bt(cmp, n_draws=DRAWS, seed=SEED)
th, dr = boot.point, boot.draws
i_pick = SHARED.index("pi05_droid")  # both simulators pick pi0.5 (checked below)
assert polaris["vs_roboarena_progress"]["sim_pick"] == robolab["vs_roboarena_elo"]["sim_pick"] == "pi05_droid"
reg = dr.max(axis=1) - dr[:, i_pick]
top = dr.argmax(axis=1)
lo, hi = ranking.strength_cis(dr)
audit = {
    "input": "our audit: the session table, sessions where both policies are among the four",
    "n_sessions": cmp.n_sessions,
    "sessions_per_pair": pairs,
    "bt_log_strength": {p: round(float(th[i]), 3) for i, p in enumerate(SHARED)},
    "bt_ci95": {p: [round(float(lo[i]), 3), round(float(hi[i]), 3)] for i, p in enumerate(SHARED)},
    "reference_best": SHARED[int(np.argmax(th))],
    "share_of_draws_each_policy_is_top": {p: round(float(np.mean(top == i)), 4) for i, p in enumerate(SHARED)},
    "frozen_choice_regret_of_pi05": {"point": round(float(th.max() - th[i_pick]), 3),
                                     "mean": round(float(reg.mean()), 3),
                                     "ci95": [round(float(x), 3) for x in np.percentile(reg, [2.5, 97.5])]},
    "converged_draws": int(boot.converged.sum()),
    "max_grad_of_unconverged_draws": float(boot.grad_max[~boot.converged].max()) if (~boot.converged).any() else 0.0,
    "regret_ci95_converged_draws_only": [round(float(x), 3) for x in np.percentile(reg[boot.converged], [2.5, 97.5])],
    "share_pi05_top_converged_draws_only": round(float(np.mean(top[boot.converged] == i_pick)), 4),
    "separated_draws": int(boot.separated.sum()),
    "tau_polaris_sim_vs_audit": corr([pol_sim[p] for p in SHARED], [th[i] for i in range(4)])["kendall_tau"],
    "tau_robolab_sim_vs_audit": corr([rl_sim4[p] for p in SHARED], [th[i] for i in range(4)])["kendall_tau"],
}

out = {
    "inputs_sha256": {f: sha(f) for f in [pol_png, rl_png, f"{IN}/robolab_src/table_overall.tex",
                                          f"{IN}/polaris_2512.16881v2.pdf", f"{IN}/robolab_2604.09860v4.pdf", SESSIONS]},
    "seed": SEED, "draws": DRAWS,
    "polaris": polaris, "robolab": robolab, "audit_reference_4_policies": audit,
    "computed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("polaris", "robolab", "audit_reference_4_policies")}, indent=1))
