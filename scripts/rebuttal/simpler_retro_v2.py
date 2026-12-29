#!/usr/bin/env python3
"""SIMPLER retrospective: which policy does the simulator pick, and what does it cost in real success points?

Input: the released REAL_PERF and SIMPLER_PERF tables of the SIMPLER repository
(simpler_env/utils/metrics.py, copied to ../in/metrics.py, sha256 in the result file).
v2: trial counts confirmed against SIMPLER Appendix B, rate-fit check, Table I drawer grouping.
The dictionaries are read with ast.literal_eval. No code from that file is executed.

For every task: the real best policy, the policy the simulator ranks first, the regret
in success-rate points (real best minus real success of the simulator's pick), the rank
of the pick in the real ordering, SIMPLER's own MMRV and Pearson r (recomputed with their
formula), and a parametric bootstrap of the real reference: each policy's real success
is redrawn from Binomial(n, p)/n with n the number of real trials SIMPLER reports for
the task. The simulator's pick stays fixed, because the deployer picks it from the
simulator's numbers. Reported: P(pick is the real best), mean regret, 95% interval.
"""
import ast, json, re, sys, hashlib, datetime
import numpy as np

SRC = sys.argv[1]
OUT = sys.argv[2]
SEED = 20260802
DRAWS = 10000

text = open(SRC).read()


def grab(name):
    m = re.search(rf"^{name} = (\{{.*?^\}})", text, re.S | re.M)
    body = re.sub(r"#.*", "", m.group(1))
    return ast.literal_eval(body)


REAL = grab("REAL_PERF")
SIM = grab("SIMPLER_PERF")
assert set(REAL) == set(SIM)

# Real trial counts per task, from SIMPLER's Appendix B (arXiv 2405.05941v1, copy in ../in/).
# Appendix B ends: "The number of evaluation trials we present above pertain to the real-world
# evaluation setup." check_rates() below confirms each count: every released real rate must be
# a multiple of 1/n (within rounding to three decimals).
N_REAL = {
    "google_robot_pick_coke_can": (75, "stated: 3 orientations x 25 grid positions = 75 trials (Appendix B); Table IV per-orientation rates are multiples of 1/25"),
    "google_robot_move_near": (60, "stated: 5 x 2 x 6 = 60 trials (Appendix B)"),
    "google_robot_open_drawer": (27, "derived: Appendix B states 9 positions x 3 drawers x 2 (open, close) = 54 trials, so 27 per direction; every released rate is a multiple of 1/27"),
    "google_robot_close_drawer": (27, "derived: as open_drawer, 27 per direction; every released rate is a multiple of 1/27"),
    "google_robot_place_apple_in_closed_top_drawer": (27, "stated: 3 x 9 = 27 trials (Appendix B)"),
    "widowx_spoon_on_towel": (24, "stated: 2 x 12 = 24 trials (Appendix B)"),
    "widowx_carrot_on_plate": (24, "derived: Appendix B says 'a similar setup' to the 24-trial spoon task; released rates 0.250 and 0.083 are multiples of 1/24"),
    "widowx_stack_cube": (24, "stated: 2 x 12 = 24 trials (Appendix B)"),
    "widowx_put_eggplant_in_basket": (24, "stated: 'a total of 24 trials' (Appendix B); released octo-small rate 0.400 is not a multiple of 1/24, and Table V prints 0.233 and 0.433 (multiples of 1/30) instead of metrics.py's 0.250 and 0.400; the pick and the real best are octo-small under both"),
}
# RT-1 (Begin) on the two drawer tasks: SIMPLER Table IV footnote 2, real evaluation stopped after
# 2 trials for robot safety, real success 0.000. With p = 0 the binomial redraw is 0 for any n.


def check_rates(real, n):
    """Released real rates that are not k/n for an integer k (three-decimal rounding)."""
    return {p: v for p, v in real.items() if abs(round(v * n) / n - v) > 0.0006}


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


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def audit(name, real, sim, n_real, note, rng):
    pols = sorted(real)
    r = np.array([real[p] for p in pols])
    s = np.array([sim[p] for p in pols])
    best = pols[int(np.argmax(r))]
    pick = pols[int(np.argmax(s))]
    real_best_ties = [p for p in pols if real[p] == real[best]]
    sim_pick_ties = [p for p in pols if sim[p] == sim[pick]]
    regret = float(real[best] - real[pick])
    rank_of_pick = int(1 + sum(real[p] > real[pick] for p in pols))
    # parametric bootstrap of the real reference, pick fixed
    draws = rng.binomial(n_real, np.clip(r, 0, 1), size=(DRAWS, len(pols))) / n_real
    reg = draws.max(axis=1) - draws[:, pols.index(pick)]
    p_pick_is_best = float(np.mean(draws[:, pols.index(pick)] >= draws.max(axis=1)))
    return {
        "task": name,
        "policies": pols,
        "real": {p: real[p] for p in pols},
        "sim": {p: sim[p] for p in pols},
        "real_best": best,
        "real_best_ties": real_best_ties,
        "sim_pick": pick,
        "sim_pick_ties": sim_pick_ties,
        "rank_of_pick_in_real": rank_of_pick,
        "regret_points": round(100 * regret, 1),
        "mmrv": round(mmrv(s, r), 3),
        "pearson": None if pearson(s, r) is None else round(pearson(s, r), 3),
        "n_real_trials": n_real,
        "n_real_note": note,
        "boot": {
            "p_pick_is_real_best": round(p_pick_is_best, 3),
            "regret_points_mean": round(100 * float(reg.mean()), 1),
            "regret_points_95": [round(100 * float(x), 1) for x in np.percentile(reg, [2.5, 97.5])],
        },
    }


rng = np.random.default_rng(SEED)
tasks = {t: audit(t, REAL[t], SIM[t], N_REAL[t][0], N_REAL[t][1], rng) for t in REAL}

# SIMPLER Table I groups: coke can, move near, drawer (mean of open and close), average of the three.
google = [t for t in REAL if t.startswith("google_robot")]
drawer_pols = sorted(REAL["google_robot_open_drawer"])
drawer_real = {p: (REAL["google_robot_open_drawer"][p] + REAL["google_robot_close_drawer"][p]) / 2 for p in drawer_pols}
drawer_sim = {p: (SIM["google_robot_open_drawer"][p] + SIM["google_robot_close_drawer"][p]) / 2 for p in drawer_pols}
groups = {
    "google_pick_coke_can": tasks["google_robot_pick_coke_can"],
    "google_move_near": tasks["google_robot_move_near"],
    "google_drawer_open_close_mean": audit("google_drawer_open_close_mean", drawer_real, drawer_sim, 54, "assumed: 54 trials over open and close", rng),
}
# Table I "Drawer" = mean of the Table IV drawer group (open/close mean) and the apple task.
apple = tasks["google_robot_place_apple_in_closed_top_drawer"]
d = groups["google_drawer_open_close_mean"]
groups_table1_drawer = {"mmrv": round((d["mmrv"] + apple["mmrv"]) / 2, 3), "pearson": round((d["pearson"] + apple["pearson"]) / 2, 3)}
table1_repro = {
    "reported_mmrv": {"pick_coke_can": 0.031, "move_near": 0.111, "drawer": 0.027, "average": 0.056},
    "reported_pearson": {"pick_coke_can": 0.976, "move_near": 0.855, "drawer": 0.942, "average": 0.924},
    "recomputed_mmrv": {k: v["mmrv"] for k, v in groups.items()},
    "recomputed_pearson": {k: v["pearson"] for k, v in groups.items()},
}
table1_repro["reported_table_iv_drawer_group"] = {"mmrv": 0.055, "pearson": 0.915}
table1_repro["recomputed_table1_drawer_as_mean_of_drawer_group_and_apple"] = groups_table1_drawer
table1_repro["reported_table_iv_close_drawer"] = {"mmrv": 0.123, "pearson": 0.768}
table1_repro["recomputed_mmrv"]["average"] = round(float(np.mean([v["mmrv"] for v in groups.values()])), 3)
table1_repro["recomputed_pearson"]["average"] = round(float(np.mean([v["pearson"] for v in groups.values()])), 3)

# Pooled Google Robot: mean real and sim success over the five tasks, six policies.
gp = sorted(REAL["google_robot_pick_coke_can"])
pooled_real = {p: float(np.mean([REAL[t][p] for t in google])) for p in gp}
pooled_sim = {p: float(np.mean([SIM[t][p] for t in google])) for p in gp}
pooled = audit("google_robot_pooled_5_tasks", pooled_real, pooled_sim, sum(N_REAL[t][0] for t in google), "sum of the five task counts, treated as one binomial per policy (approximation)", rng)
widowx = [t for t in REAL if t.startswith("widowx")]
wp = sorted(REAL["widowx_spoon_on_towel"])
pooled_w = audit("widowx_pooled_4_tasks", {p: float(np.mean([REAL[t][p] for t in widowx])) for p in wp}, {p: float(np.mean([SIM[t][p] for t in widowx])) for p in wp}, sum(N_REAL[t][0] for t in widowx), "sum of the four task counts (approximation)", rng)

rate_check = {t: {"n": N_REAL[t][0], "rates_not_multiple_of_1_over_n": check_rates(REAL[t], N_REAL[t][0])} for t in REAL}
summary = {
    "tasks": len(tasks),
    "pick_is_real_best": sum(t["sim_pick"] == t["real_best"] for t in tasks.values()),
    "regret_points_per_task": {t: v["regret_points"] for t, v in tasks.items()},
    "max_regret_points": max(v["regret_points"] for v in tasks.values()),
    "tasks_with_positive_mmrv_but_zero_regret": [t for t, v in tasks.items() if v["mmrv"] > 0 and v["regret_points"] == 0],
    "tasks_with_zero_mmrv_but_positive_regret": [t for t, v in tasks.items() if v["mmrv"] == 0 and v["regret_points"] > 0],
}

out = {
    "source_file": SRC,
    "source_sha256": hashlib.sha256(open(SRC, "rb").read()).hexdigest(),
    "seed": SEED,
    "draws": DRAWS,
    "summary": summary,
    "n_real_check": rate_check,
    "per_task": tasks,
    "table1_reproduction": table1_repro,
    "google_pooled": pooled,
    "widowx_pooled": pooled_w,
    "computed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(summary, indent=1))
print(json.dumps(table1_repro, indent=1))
print(json.dumps(rate_check, indent=1))
for t, v in tasks.items():
    print(f"{t:48s} best={v['real_best']:16s} pick={v['sim_pick']:16s} rank={v['rank_of_pick_in_real']} regret={v['regret_points']:5.1f} pts  MMRV={v['mmrv']:.3f} r={v['pearson']}  P(pick best)={v['boot']['p_pick_is_real_best']:.2f} regret {v['boot']['regret_points_mean']} {v['boot']['regret_points_95']} n={v['n_real_trials']}")
for v in (pooled, pooled_w):
    print(f"{v['task']:48s} best={v['real_best']:16s} pick={v['sim_pick']:16s} rank={v['rank_of_pick_in_real']} regret={v['regret_points']:5.1f} pts  MMRV={v['mmrv']:.3f} r={v['pearson']}  P(pick best)={v['boot']['p_pick_is_real_best']:.2f} regret {v['boot']['regret_points_mean']} {v['boot']['regret_points_95']}")
