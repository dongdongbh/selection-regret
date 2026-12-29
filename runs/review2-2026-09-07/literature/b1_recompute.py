"""B1 — recompute the literature coefficients whose published data allow it.

Every input number below is transcribed from a source table quoted verbatim in
our quotation file (not released), with the line range named beside it.  Nothing is from
memory.

Three recomputations are possible from published data:

  1. WorldGym r = 0.78.  Table 5 prints all 51 (real, WorldGym) success pairs,
     so r is verifiable exactly and a cluster bootstrap over the 17 tasks gives
     a real interval.
  2. Sim-and-Real Recipe's 11 Spearman rho.  Table 1 prints the full 5-policy
     ordering for every cell and for the real world, so every rho is verifiable
     exactly and admits an exact permutation p-value over 5! = 120 orderings.
  3. Everything else is a Fisher-z interval at a corrected n, or is labelled.

Seed and draw count follow the campaign: 10,000 draws, seed 20260802.
"""

from __future__ import annotations

import itertools
import json
import math
import pathlib

import numpy as np
from scipy import stats as sps

SEED = 20260802
N_BOOT = 10_000
OUT = pathlib.Path(__file__).resolve().parent


# --------------------------------------------------------------- Fisher-z
def fisher_ci(r, n, stat="pearson", conf=0.95):
    """Fisher-z interval.  SE(z) = 1/sqrt(n-3) Pearson, 1.06/sqrt(n-3) Spearman.

    Same function the locked audit used (our earlier literature audit (not released)), so
    the corrected rows are comparable with the paper's printed rows.
    """
    if n is None or n < 4:
        return None
    # 1 - 1e-9, not 1.0: a rho of exactly 1 arrives as 0.9999999999999998 from
    # scipy, and atanh of that is finite but meaningless, which would print a
    # zero-width interval that looks like certainty.
    if abs(r) >= 1.0 - 1e-9:
        return {"lo": float("nan"), "hi": float("nan"), "degenerate": True}
    z = math.atanh(r)
    se = (1.06 if stat == "spearman" else 1.0) / math.sqrt(n - 3)
    crit = sps.norm.ppf(1 - (1 - conf) / 2)
    lo, hi = math.tanh(z - crit * se), math.tanh(z + crit * se)
    return {"lo": lo, "hi": hi, "width": hi - lo, "degenerate": False}


def fmt_ci(ci):
    if ci is None:
        return "UNDEFINED (n<4)"
    if ci.get("degenerate"):
        return "DEGENERATE (|r|=1)"
    return f"[{ci['lo']:+.3f}, {ci['hi']:+.3f}] (width {ci['width']:.3f})"


# ============================================================ 1. WorldGym
# Source: research/papers/2506_00613.txt lines 1331-1351, Table 5.
# Columns are "# successes out of 10 trials"; halves are partial credit.
WORLDGYM_TASKS = [
    # task, RT-1-X real, RT-1-X wg, Octo real, Octo wg, OpenVLA real, OpenVLA wg
    ("Put Eggplant into Pot (Easy Version)", 1, 1, 5, 1, 10, 7),
    ("Put Eggplant into Pot", 0, 0, 1, 2, 10, 6),
    ("Put Cup from Counter into Sink", 1, 3, 1, 3, 7, 9),
    ("Put Eggplant into Pot (w/ Clutter)", 1, 0.5, 3.5, 3.5, 7.5, 8),
    ("Put Yellow Corn on Pink Plate", 1, 3, 4, 6, 9, 9.5),
    ("Lift Eggplant", 3, 2, 0.5, 1.5, 7.5, 7.5),
    ("Put Carrot on Plate (w/ Height Change)", 2, 0.5, 1, 3, 4.5, 6),
    ("Put Carrot on Plate", 1, 0, 0, 1, 8, 4),
    ("Flip Pot Upright", 2, 3, 6, 1, 8, 5),
    ("Lift AAA Battery", 0, 1, 0, 0, 7, 4),
    ("Move Skull into Drying Rack", 1, 2, 0, 3, 5, 5),
    ("Lift White Tape", 3, 1, 0, 1, 1, 6),
    ("Take Purple Grapes out of Pot", 6, 5, 0, 2, 4, 4),
    ("Stack Blue Cup on Pink Cup", 0.5, 0, 0, 0, 4.5, 6),
    ("Put {Eggplant, Red Bottle} into Pot", 2.5, 0.5, 4, 5, 7.5, 9),
    ("Lift {Cheese, Red Chili Pepper}", 1.5, 2.5, 2.5, 2.5, 10, 10),
    ("Put {Blue Cup, Pink Cup} on Plate", 5, 1.5, 5.5, 5, 9.5, 8.5),
]
WG_POLICIES = ["RT-1-X", "Octo", "OpenVLA"]


def worldgym():
    real = np.array([[t[1], t[3], t[5]] for t in WORLDGYM_TASKS]) / 10.0  # 17 x 3
    pred = np.array([[t[2], t[4], t[6]] for t in WORLDGYM_TASKS]) / 10.0
    n_task, n_pol = real.shape

    r_all = float(np.corrcoef(real.ravel(), pred.ravel())[0, 1])

    # published mean success rates, Table 5 line 1351, as an arithmetic check
    means_real = real.mean(axis=0) * 100
    means_pred = pred.mean(axis=0) * 100

    rng = np.random.default_rng(SEED)

    # (a) cluster bootstrap over tasks: 17 clusters, each contributing 3 points.
    #     Respects dependence within a task; does NOT respect dependence within
    #     a policy (a policy's 17 points share one model).
    rs_task = np.empty(N_BOOT)
    for i in range(N_BOOT):
        sel = rng.integers(0, n_task, n_task)
        x, y = real[sel].ravel(), pred[sel].ravel()
        rs_task[i] = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
    rs_task = rs_task[np.isfinite(rs_task)]
    ci_task = (float(np.percentile(rs_task, 2.5)), float(np.percentile(rs_task, 97.5)))

    # (b) cluster bootstrap over policies: only 3 clusters. Reported to show it
    #     is unusable, not as a result.
    rs_pol = np.empty(N_BOOT)
    for i in range(N_BOOT):
        sel = rng.integers(0, n_pol, n_pol)
        x, y = real[:, sel].ravel(), pred[:, sel].ravel()
        rs_pol[i] = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
    ok = np.isfinite(rs_pol)
    ci_pol = (float(np.percentile(rs_pol[ok], 2.5)), float(np.percentile(rs_pol[ok], 97.5)))

    # (c) per-policy correlations over the 17 tasks (a different estimand, but
    #     each one IS an ordinary r on independent-within-policy task points)
    per_policy = {}
    for j, p in enumerate(WG_POLICIES):
        rr = float(np.corrcoef(real[:, j], pred[:, j])[0, 1])
        per_policy[p] = {"r": rr, "n": n_task, "fisher": fisher_ci(rr, n_task)}

    return {
        "r_recomputed_51_points": r_all,
        "r_published": 0.78,
        "mean_success_real_pct": {p: round(float(m), 2) for p, m in zip(WG_POLICIES, means_real)},
        "mean_success_worldgym_pct": {p: round(float(m), 2) for p, m in zip(WG_POLICIES, means_pred)},
        "published_means_real_pct": {"RT-1-X": 18.5, "Octo": 20.0, "OpenVLA": 70.6},
        "published_means_worldgym_pct": {"RT-1-X": 15.5, "Octo": 23.82, "OpenVLA": 67.4},
        "task_cluster_bootstrap": {"n_clusters": n_task, "draws": N_BOOT,
                                   "median": float(np.median(rs_task)), "ci95": ci_task},
        "policy_cluster_bootstrap_UNUSABLE": {"n_clusters": n_pol, "draws": N_BOOT,
                                              "ci95": ci_pol,
                                              "note": "3 clusters; reported only to show it is unusable"},
        "naive_fisher_n51_INVALID": fisher_ci(r_all, n_task * n_pol),
        "fisher_at_policy_n3": "UNDEFINED (n<4)",
        "per_policy_over_17_tasks": per_policy,
    }


# ================================================ 2. Sim-and-Real Recipe rho
# Source: arXiv 2606.10366 (our text copy, lines 190-221), Table 1.
# Each string is the 5 policies best-to-worst.  A=pi0 B=pi0-FAST C=pi0.5
# D=GR00T N1.6 E=GR00T N1.7  (lines 187-189).
SRR_RANKS = {
    ("VLA-Arena", "Vision"): "CBAED", ("VLA-Arena", "Layout"): "CEADB",
    ("VLA-Arena", "Language"): "CABED", ("VLA-Arena", "Behavior"): "CABED",
    ("SIMPLER", "Vision"): "EDCAB", ("SIMPLER", "Layout"): "ECDAB",
    ("SIMPLER", "Language"): "CEDAB",
    ("REALM", "Vision"): "CEBAD", ("REALM", "Layout"): "CEABD",
    ("REALM", "Language"): "CEBAD", ("REALM", "Behavior"): "CEBAD",
    ("Real World", "Vision"): "ECADB", ("Real World", "Layout"): "CAEBD",
    ("Real World", "Language"): "CABED", ("Real World", "Behavior"): "CEADB",
}
# Source: Table 2, lines 254-319.
SRR_PUBLISHED_RHO = {
    ("VLA-Arena", "Vision"): 0.000, ("VLA-Arena", "Layout"): 0.800,
    ("VLA-Arena", "Language"): 1.000, ("VLA-Arena", "Behavior"): 0.500,
    ("SIMPLER", "Vision"): 0.700, ("SIMPLER", "Layout"): 0.300,
    ("SIMPLER", "Language"): 0.200,
    ("REALM", "Vision"): 0.600, ("REALM", "Layout"): 0.900,
    ("REALM", "Language"): 0.600, ("REALM", "Behavior"): 0.700,
}
POL = "ABCDE"


def _ranks(order: str) -> np.ndarray:
    """rank 1 = best, in fixed policy order A..E."""
    return np.array([order.index(p) + 1 for p in POL], dtype=float)


def spearman_exact(sim_order: str, real_order: str):
    """rho plus an EXACT permutation p-value over all 5! = 120 orderings."""
    x, y = _ranks(sim_order), _ranks(real_order)
    rho = float(sps.spearmanr(x, y).statistic)
    null = []
    for perm in itertools.permutations(range(5)):
        null.append(sps.spearmanr(x[list(perm)], y).statistic)
    null = np.array(null)
    p_two = float(np.mean(np.abs(null) >= abs(rho) - 1e-12))
    return rho, p_two, sorted(set(np.round(null, 4).tolist()))


def simreal():
    rows = {}
    for (env, dim), pub in SRR_PUBLISHED_RHO.items():
        rho, p, grid = spearman_exact(SRR_RANKS[(env, dim)], SRR_RANKS[("Real World", dim)])
        rows[f"{env} / {dim}"] = {
            "published_rho": pub, "recomputed_rho": round(rho, 4),
            "matches": abs(rho - pub) < 5e-4,
            "exact_permutation_p_two_sided": round(p, 4),
            "bonett_wright_fisher_n5": fmt_ci(fisher_ci(rho, 5, "spearman")),
        }
    _, _, grid = spearman_exact("ABCDE", "ABCDE")
    return {"cells": rows,
            "attainable_rho_values_at_n5": grid,
            "rho_resolution_at_n5": 6 / (5 * (25 - 1))}


# Table 3, lines 355-378: average normalized perturbation sensitivity.
SRR_SENS = {
    "VLA-Arena": [0.095, 1.000, 0.031, 0.297],
    "SIMPLER": [0.540, 0.670, 0.340, None],
    "REALM": [0.000, 0.644, 0.473, 1.000],
    "Real World": [0.008, 0.679, 0.241, 1.000],
}


def simreal_sensitivity():
    """Does the published 'Sens. rho 0.924 / r 0.875' come from Table 3's 4 dims?"""
    a = np.array(SRR_SENS["REALM"], dtype=float)
    b = np.array(SRR_SENS["Real World"], dtype=float)
    return {"REALM_vs_real_pearson_over_4_dims": round(float(np.corrcoef(a, b)[0, 1]), 4),
            "REALM_vs_real_spearman_over_4_dims": round(float(sps.spearmanr(a, b).statistic), 4),
            "published_Table4_Original_sens_rho": 0.924,
            "published_Table4_Original_sens_r": 0.875,
            "verdict": "does NOT reproduce from Table 3; the unit behind Sens. rho/r is unstated"}


# ====================================================== 3. WorldEval / PolaRiS
# WorldEval Table 1, arXiv 2505.19017 (our text copy, lines 263-292).
WORLDEVAL_TASK_R = {"Place Cup": 0.958, "Strike Block": 0.887, "Handover Block": 0.980}
WORLDEVAL_R2S_R = {"Place Cup": 0.328, "Strike Block": 0.442, "Handover Block": 0.465}


def average_of_r_sensitivity(rs, n_each, label, stat="pearson"):
    """Interval for a MEAN OF k correlations, assuming the k are independent.

    They are not: every task correlation uses the same policies.  Reported only
    as a sensitivity approximation, never as the valid interval.
    """
    k = len(rs)
    zbar = float(np.mean([math.atanh(r) for r in rs]))
    se = (1.06 if stat == "spearman" else 1.0) / math.sqrt(k * (n_each - 3))
    crit = sps.norm.ppf(0.975)
    return {"label": label, "k_coefficients": k, "n_each": n_each,
            "mean_of_r": round(float(np.mean(rs)), 4),
            "back_transformed_mean_z": round(math.tanh(zbar), 4),
            "sensitivity_ci95": [round(math.tanh(zbar - crit * se), 4),
                                 round(math.tanh(zbar + crit * se), 4)],
            "assumption": "the k task correlations are independent — FALSE, they "
                          "share the same policies; this interval is too narrow"}


def worldeval():
    per_task = {t: {"r": r, "n": 4, "fisher": fmt_ci(fisher_ci(r, 4))}
                for t, r in WORLDEVAL_TASK_R.items()}
    per_task_r2s = {t: {"r": r, "n": 4, "fisher": fmt_ci(fisher_ci(r, 4))}
                    for t, r in WORLDEVAL_R2S_R.items()}
    return {
        "headline_0942_is": "the unweighted mean of the three per-task Pearson r "
                            "(0.958+0.887+0.980)/3 = 0.94167 -> printed 0.942",
        "arithmetic_check": round(sum(WORLDEVAL_TASK_R.values()) / 3, 5),
        "paper_current_interval_for_0942": fmt_ci(fisher_ci(0.942, 4)),
        "valid_per_task_intervals": per_task,
        "valid_per_task_intervals_real_to_sim": per_task_r2s,
        "headline_sensitivity": average_of_r_sensitivity(
            list(WORLDEVAL_TASK_R.values()), 4, "WorldEval task-average 0.942"),
        "r2s_sensitivity": average_of_r_sensitivity(
            list(WORLDEVAL_R2S_R.values()), 4, "WorldEval real-to-sim average 0.411"),
    }


def polaris():
    """PolaRiS: 4 policies, not 5.  2512.16881.txt lines 390-392 name exactly
    pi0, pi0-FAST, PaliGemma-binning, pi0.5.  Six environments, line 393-394."""
    return {
        "policies_named_in_paper": ["pi0", "pi0-FAST", "PaliGemma-binning", "pi0.5"],
        "n_policies": 4,
        "audit_table_said": 5,
        "headline_0_90_is": "an average Pearson r over 6 paired environments, each "
                            "computed on 4 policies (lines 76-79, 393-394, 429-431)",
        "worst_case_env_r_printed": 0.81,
        "valid_interval_for_one_env_at_n4": fmt_ci(fisher_ci(0.81, 4)),
        "paper_current_interval_for_0_90_at_n5": fmt_ci(fisher_ci(0.90, 5)),
        "corrected_single_coefficient_at_n4": fmt_ci(fisher_ci(0.90, 4)),
        "headline_sensitivity_if_6_envs_independent": average_of_r_sensitivity(
            [0.90] * 6, 4, "PolaRiS average-over-6-environments 0.9 (all 6 set to 0.90 "
                           "because the per-environment values are not printed)"),
        "roboarena_r_0_98": {"n": 4, "fisher": fmt_ci(fisher_ci(0.98, 4)),
                             "paper_current_at_n5": fmt_ci(fisher_ci(0.98, 5))},
    }


# ================================================================ 4. SC3-Eval
# Appendix A.2, research/papers/2606_18610.txt lines 573-581: 7 checkpoints,
# FOUR in-distribution and THREE out-of-distribution.  Table 1's caption
# (lines 313-314) says each cell is computed "within a split".
SC3_TABLE1 = {
    "Ctrl-World": {"InD offline": 0.878, "InD online": 0.871, "OOD offline": 0.821, "OOD online": 0.832},
    "IRASim": {"InD offline": 0.773, "InD online": 0.730, "OOD offline": 0.700, "OOD online": 0.663},
    "Cosmos-Predict 2.5": {"InD offline": 0.807, "InD online": 0.897, "OOD offline": 0.808, "OOD online": 0.871},
    "SC3-Eval (Ours)": {"InD offline": 0.959, "InD online": 0.984, "OOD offline": 0.962, "OOD online": 0.870},
}
SC3_TABLE2 = {"Full model": 0.929, "w/o inverse dynamics": 0.842,
              "w/o cross-view inpainting": 0.802, "w/o early termination": 0.871,
              "w/o horizon decoupling": 0.807}


def sc3():
    cells = {}
    for method, d in SC3_TABLE1.items():
        for cell, r in d.items():
            n_ckpt = 4 if cell.startswith("InD") else 3
            n_points = n_ckpt * 3
            cells[f"{method} / {cell}"] = {
                "r": r,
                "points_the_paper_correlates": n_points,
                "independent_checkpoints": n_ckpt,
                "paper_current_interval_at_n7": fmt_ci(fisher_ci(r, 7)),
                "corrected_interval_at_checkpoint_n": fmt_ci(fisher_ci(r, n_ckpt)),
                "pseudoreplicated_interval_at_n_points": fmt_ci(fisher_ci(r, n_points)),
            }
    abl = {}
    for v, r in SC3_TABLE2.items():
        abl[v] = {"r": r, "points": 21, "independent_checkpoints": 7,
                  "interval_at_checkpoint_n7": fmt_ci(fisher_ci(r, 7)),
                  "pseudoreplicated_interval_at_n21": fmt_ci(fisher_ci(r, 21))}
    return {"table1_split_cells": cells, "table2_pooled_ablations": abl,
            "split_average_check": round((0.984 + 0.870) / 2, 4),
            "note": "Table 1 cells are computed within a split (caption lines 313-314). "
                    "InD has 4 checkpoints, OOD has 3. n=7 is wrong for all 16 of them. "
                    "Only Table 2's pooled rows span all 7 checkpoints."}


# ================================================== 5. dependent comparisons
def indep_fisher_test(r1, n1, r2, n2):
    z = (math.atanh(r1) - math.atanh(r2)) / math.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    return {"z": round(z, 4), "p": round(2 * (1 - sps.norm.cdf(abs(z))), 4)}


def comparisons():
    return {
        "SC3 0.929 (n=7) vs RoboWorld 0.989 (n=8)": {
            "paper_prints_p": 0.158,
            "recomputed": indep_fisher_test(0.929, 7, 0.989, 8),
            "dependence": "INDEPENDENT — different papers, different policy sets, no "
                          "shared outcome variable. The independence assumption holds.",
            "why_still_approximate": "SC3's 0.929 is a pooled 21-point coefficient over "
                                     "7 checkpoints of ONE architecture, not an ordinary "
                                     "r on 7 policies; n=7 is a substitution, not the n "
                                     "of the printed statistic.",
            "verdict": "sensitivity approximation (n substituted, not dependence)",
        },
        "WorldEval 0.942 vs its own real-to-sim 0.411 (both n=4)": {
            "paper_prints_p": 0.351,
            "recomputed": indep_fisher_test(0.942, 4, 0.411, 4),
            "dependence": "DEPENDENT — the two coefficients share the same real-world "
                          "success rates on the same 4 policies and the same 3 tasks. "
                          "The correct test is for two correlations sharing one variable "
                          "(Steiger/Meng), which needs r(WorldEval score, Real-to-Sim "
                          "score). That correlation is NOT published.",
            "extra_problem": "both numbers are averages of three per-task r, not "
                             "correlations, so the test has no valid estimand either way",
            "verdict": "sensitivity approximation ONLY",
        },
        "SimRealRecipe REALM avg r 0.785 vs SIMPLER avg r 0.402 (n=5)": {
            "recomputed": indep_fisher_test(0.785, 5, 0.402, 5),
            "dependence": "DEPENDENT — same 5 policies, same real-world outcomes. Also "
                          "both are MEANS of per-dimension correlations, not correlations.",
            "verdict": "sensitivity approximation ONLY",
        },
        "SimRealRecipe rho after 0.875 vs before 0.700 (n=5)": {
            "recomputed": indep_fisher_test(0.875, 5, 0.700, 5),
            "dependence": "DEPENDENT — same policies, same simulator, same real outcomes; "
                          "the two coefficients differ only by a fine-tuning step.",
            "verdict": "sensitivity approximation ONLY",
        },
        "SimRealRecipe sensitivity r after 0.970 vs before 0.875 (n=5)": {
            "recomputed": indep_fisher_test(0.970, 5, 0.875, 5),
            "dependence": "DEPENDENT, and the unit of analysis behind these two is never "
                          "stated (see simreal_sensitivity).",
            "verdict": "not reconstructible",
        },
    }


# ======================================= 6. what the corrections do to 82/74/40
# The locked audit set lives in our earlier literature audit (not released).  It is
# imported, not retyped, so the "before" column here is exactly the paper's.
CORRECT_N = {
    # SC3-Eval Table 1 is computed WITHIN a split (caption, lines 313-314) and
    # the splits are 4 InD checkpoints and 3 OOD checkpoints (lines 573-581).
    # The locked set gave all sixteen n_eff = 7.
    "SC3-Eval InD offline": 4, "SC3-Eval InD online": 4,
    "SC3-Eval OOD offline": 3, "SC3-Eval OOD online": 3,
    "Ctrl-World baseline InD offline": 4, "Ctrl-World baseline InD online": 4,
    "Ctrl-World baseline OOD offline": 3, "Ctrl-World baseline OOD online": 3,
    "IRASim baseline InD offline": 4, "IRASim baseline InD online": 4,
    "IRASim baseline OOD offline": 3, "IRASim baseline OOD online": 3,
    "Cosmos-Predict 2.5 InD offline": 4, "Cosmos-Predict 2.5 InD online": 4,
    "Cosmos-Predict 2.5 OOD offline": 3, "Cosmos-Predict 2.5 OOD online": 3,
    # PolaRiS names four policies (lines 390-392), not five.
    "PolaRiS real-to-sim, average over environments (HEADLINE 0.9)": 4,
    "PolaRiS vs RoboArena scores (HEADLINE 0.98)": 4,
}
# Coefficients that are not ordinary correlations at all.  An interval computed
# from a single n does not apply to them whatever the n is.
NOT_A_CORRELATION = {
    "WorldEval vs real, task average (HEADLINE)": "mean of 3 per-task Pearson r",
    "Real-to-Sim baseline, task average": "mean of 3 per-task Pearson r",
    "PolaRiS real-to-sim, average over environments (HEADLINE 0.9)":
        "mean of 6 per-environment Pearson r",
    "policy-ranking rho BEFORE post-training (HEADLINE 0.700)":
        "equals REALM Avg. rho, a mean of 4 per-dimension Spearman rho",
    "policy-ranking rho AFTER post-training (HEADLINE 0.875)":
        "mean of 4 per-dimension Spearman rho after fine-tuning",
    "sensitivity rho before post-training": "unit of analysis never stated",
    "sensitivity rho after post-training": "unit of analysis never stated",
    "sensitivity r before post-training": "unit of analysis never stated",
    "sensitivity r after post-training": "unit of analysis never stated",
    "submitted metric vs human score":
        "VLM-vs-human agreement over 5,000+ videos, not a policy-ranking correlation",
}
POOLED_DEPENDENT = {
    "SC3-Eval closed-loop (HEADLINE 0.929)":
        "pooled over 21 (checkpoint, criterion) points from 7 checkpoints",
}
for v in SC3_TABLE2:
    if v != "Full model":
        POOLED_DEPENDENT[f"ablation w/o {v.removeprefix('w/o ')}"] = \
            "pooled over 21 (checkpoint, criterion) points from 7 checkpoints"
for env in ("VLA-Arena", "SIMPLER", "REALM"):
    for st, nm in (("spearman", "Spearman rho"), ("pearson", "Pearson r")):
        NOT_A_CORRELATION[f"{env} Avg ({nm})"] = \
            "mean of the per-dimension correlations in the same column"


def recount():
    import sys
    sys.path.insert(0, str(pathlib.Path(
        "fisher_z_module_not_released")))  # recount() needs our earlier audit module
    import fisher_z as locked

    before = {"total": 0, "with_interval": 0, "compatible_with_zero": 0,
              "widths": [], "n_effs": []}
    after = {"total": 0, "with_interval": 0, "compatible_with_zero": 0,
             "widths": [], "n_effs": [], "reclassified": 0, "n_corrected": 0}
    changed = []
    for row in locked.ROWS:
        lab, r, stat = row["label"], row["r"], row["stat"]
        n_old = row.get("n_eff")
        before["total"] += 1
        ci_old = locked.fisher_ci(r, n_old, stat)
        if ci_old and not ci_old.get("degenerate"):
            before["with_interval"] += 1
            before["widths"].append(ci_old["width"])
            if ci_old["lo"] <= 0 <= ci_old["hi"]:
                before["compatible_with_zero"] += 1
        if n_old is not None:
            before["n_effs"].append(n_old)

        after["total"] += 1
        n_new = CORRECT_N.get(lab, n_old)
        if n_new != n_old:
            after["n_corrected"] += 1
        if lab in NOT_A_CORRELATION:
            after["reclassified"] += 1
            changed.append({"label": lab, "r": r, "n_old": n_old,
                            "verdict": "NOT AN ORDINARY CORRELATION — "
                                       + NOT_A_CORRELATION[lab],
                            "old_interval": fmt_ci(ci_old),
                            "new_interval": "sensitivity approximation only"})
            continue
        ci_new = fisher_ci(r, n_new, stat)
        if ci_new and not ci_new.get("degenerate"):
            after["with_interval"] += 1
            after["widths"].append(ci_new["width"])
            if ci_new["lo"] <= 0 <= ci_new["hi"]:
                after["compatible_with_zero"] += 1
        if n_new is not None:
            after["n_effs"].append(n_new)
        if n_new != n_old:
            changed.append({"label": lab, "r": r, "n_old": n_old, "n_new": n_new,
                            "old_interval": fmt_ci(ci_old),
                            "new_interval": fmt_ci(ci_new),
                            "verdict": "sample size corrected"})

    def summ(d):
        return {"coefficients": d["total"], "admit_an_interval": d["with_interval"],
                "compatible_with_zero": d["compatible_with_zero"],
                "median_interval_width": round(float(np.median(d["widths"])), 3),
                "median_n_eff": float(np.median(d["n_effs"])),
                "reclassified_as_not_a_correlation": d.get("reclassified", 0),
                "sample_sizes_corrected": d.get("n_corrected", 0)}

    return {"paper_as_printed": summ(before), "corrected": summ(after),
            "changed_rows": changed}


def main():
    payload = {
        "seed": SEED, "n_bootstrap": N_BOOT,
        "aggregate_recount": recount(),
        "worldgym": worldgym(),
        "simrealrecipe_spearman": simreal(),
        "simrealrecipe_sensitivity": simreal_sensitivity(),
        "worldeval": worldeval(),
        "polaris": polaris(),
        "sc3eval": sc3(),
        "dependent_comparisons": comparisons(),
    }
    (OUT / "b1_recompute.json").write_text(json.dumps(payload, indent=2))

    w = payload["worldgym"]
    print("=" * 74)
    print("WorldGym r = 0.78 — the only headline recomputable from published data")
    print("=" * 74)
    print(f"  r over the 51 printed pairs        : {w['r_recomputed_51_points']:.4f} "
          f"(paper prints {w['r_published']})")
    print(f"  mean success recomputed (real)     : {w['mean_success_real_pct']}")
    print(f"  mean success published  (real)     : {w['published_means_real_pct']}")
    print(f"  mean success recomputed (WorldGym) : {w['mean_success_worldgym_pct']}")
    print(f"  mean success published  (WorldGym) : {w['published_means_worldgym_pct']}")
    t = w["task_cluster_bootstrap"]
    print(f"  task-cluster bootstrap (17 clusters): median {t['median']:+.3f} "
          f"95% [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]")
    p = w["policy_cluster_bootstrap_UNUSABLE"]
    print(f"  policy-cluster bootstrap (3, unusable): [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]")
    print(f"  naive Fisher at n=51 (INVALID)     : {fmt_ci(w['naive_fisher_n51_INVALID'])}")
    for k, v in w["per_policy_over_17_tasks"].items():
        print(f"  within-policy r over 17 tasks, {k:<8}: {v['r']:+.3f} {fmt_ci(v['fisher'])}")

    print()
    print("=" * 74)
    print("Sim-and-Real Recipe — 11 Spearman rho recomputed from Table 1's ranks")
    print("=" * 74)
    s = payload["simrealrecipe_spearman"]
    print(f"  {'cell':<26} {'pub':>6} {'recomp':>7} {'ok':>4} {'exact p':>9}  "
          f"Bonett-Wright n=5")
    for k, v in s["cells"].items():
        print(f"  {k:<26} {v['published_rho']:>6.3f} {v['recomputed_rho']:>7.3f} "
              f"{'YES' if v['matches'] else 'NO':>4} "
              f"{v['exact_permutation_p_two_sided']:>9.4f}  {v['bonett_wright_fisher_n5']}")
    print(f"  rho can only take multiples of {s['rho_resolution_at_n5']:.3f} at n=5")
    print(f"  Table-3 sensitivity check: {payload['simrealrecipe_sensitivity']}")

    print()
    print("=" * 74)
    print("WorldEval — the headline is an AVERAGE of three r, not an r")
    print("=" * 74)
    we = payload["worldeval"]
    print(f"  {we['headline_0942_is']}")
    print(f"  paper's current interval for 0.942 : {we['paper_current_interval_for_0942']}")
    print("  VALID, per task at n=4:")
    for t_, v in we["valid_per_task_intervals"].items():
        print(f"    {t_:<16} r={v['r']:.3f}  {v['fisher']}")
    print(f"  sensitivity for the average        : {we['headline_sensitivity']['sensitivity_ci95']}"
          f"  <- too narrow, tasks are not independent")

    print()
    print("=" * 74)
    print("PolaRiS — 4 policies, not 5; the 0.9 is an average over 6 environments")
    print("=" * 74)
    for k, v in payload["polaris"].items():
        print(f"  {k}: {v}")

    print()
    print("=" * 74)
    print("SC3-Eval — Table 1 cells are per split: InD n=4 checkpoints, OOD n=3")
    print("=" * 74)
    for k, v in payload["sc3eval"]["table1_split_cells"].items():
        print(f"  {k:<34} r={v['r']:.3f}  paper n=7 {v['paper_current_interval_at_n7']}")
        print(f"  {'':<34}          corrected {v['corrected_interval_at_checkpoint_n']}")
    print("  pooled ablations (all 7 checkpoints):")
    for k, v in payload["sc3eval"]["table2_pooled_ablations"].items():
        print(f"    {k:<28} r={v['r']:.3f}  {v['interval_at_checkpoint_n7']}")

    print()
    print("=" * 74)
    print("Comparison tests")
    print("=" * 74)
    for k, v in payload["dependent_comparisons"].items():
        print(f"  {k}")
        print(f"    recomputed {v['recomputed']}   verdict: {v['verdict']}")

    print()
    print("=" * 74)
    print("What the corrections do to the paper's 82 / 74 / 40 headline counts")
    print("=" * 74)
    rc = payload["aggregate_recount"]
    keys = ["coefficients", "admit_an_interval", "compatible_with_zero",
            "median_interval_width", "median_n_eff",
            "reclassified_as_not_a_correlation", "sample_sizes_corrected"]
    print(f"  {'':<38} {'as printed':>12} {'corrected':>12}")
    for k in keys:
        print(f"  {k:<38} {str(rc['paper_as_printed'][k]):>12} "
              f"{str(rc['corrected'][k]):>12}")
    print(f"  rows whose status changes: {len(rc['changed_rows'])}")

    print(f"\nwrote {OUT/'b1_recompute.json'}")


if __name__ == "__main__":
    main()
