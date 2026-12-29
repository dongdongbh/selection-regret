#!/usr/bin/env python3
"""SIMPLER retrospective v3 (B3): beta-binomial (Jeffreys) sensitivity intervals, RT-1 (Begin) drawer trials.

Rules: ../rules_v3.md (sha256 275c37b3...86e7), fixed before this code ran.
Input: the released REAL_PERF and SIMPLER_PERF tables (../in/metrics.py), read with ast.literal_eval.
No code from that file is executed.

Per task: the simulator's pick (argmax of SIMPLER visual-matching rates), the observed real best, the
observed regret in points, and two posterior measures under Beta(k + 1/2, n - k + 1/2) per policy,
10,000 draws, pick fixed:
  M1 = max_i p_i - p_pick         (regret to the true best, the v1/v2 estimand)
  M2 = p_observed_best - p_pick   (gap to the observed real best, no max-of-rates bias)
RT-1 (Begin) on the two drawer tasks: n = 2 (primary), n = 1 (S1), removed (S2).
"""
import ast, json, re, sys, hashlib, datetime
import numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
SEED, DRAWS = 20260802, 10000
text = open(SRC).read()


def grab(name):
    m = re.search(rf"^{name} = (\{{.*?^\}})", text, re.S | re.M)
    return ast.literal_eval(re.sub(r"#.*", "", m.group(1)))


REAL, SIM = grab("REAL_PERF"), grab("SIMPLER_PERF")
N = {"google_robot_pick_coke_can": 75, "google_robot_move_near": 60, "google_robot_open_drawer": 27,
     "google_robot_close_drawer": 27, "google_robot_place_apple_in_closed_top_drawer": 27,
     "widowx_spoon_on_towel": 24, "widowx_carrot_on_plate": 24, "widowx_stack_cube": 24,
     "widowx_put_eggplant_in_basket": 24}
DRAWER = {"google_robot_open_drawer", "google_robot_close_drawer"}
BEGIN = "rt-1-begin"
SIMPLER_PRINTED_R = {"google_robot_pick_coke_can": 0.976, "google_robot_move_near": 0.855,
                     "google_robot_open_drawer": 0.983, "google_robot_close_drawer": 0.768,
                     "google_robot_place_apple_in_closed_top_drawer": 0.969}  # Table IV, visual matching


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return None if a.std() == 0 or b.std() == 0 else round(float(np.corrcoef(a, b)[0, 1]), 3)


def summ(x):
    return {"mean": round(100 * float(x.mean()), 1),
            "ci95": [round(100 * float(v), 1) for v in np.percentile(x, [2.5, 97.5])]}


def audit(task, setting, rng):
    pols = sorted(REAL[task])
    n = {p: N[task] for p in pols}
    if task in DRAWER and setting == "S1":
        n[BEGIN] = 1
    if task in DRAWER and setting == "primary":
        n[BEGIN] = 2
    if task in DRAWER and setting == "S2":
        pols = [p for p in pols if p != BEGIN]
    real = np.array([REAL[task][p] for p in pols])
    sim = np.array([SIM[task][p] for p in pols])
    k = np.array([round(REAL[task][p] * n[p]) for p in pols])
    nn = np.array([n[p] for p in pols])
    pick, best = int(np.argmax(sim)), int(np.argmax(real))
    draws = rng.beta(k + 0.5, nn - k + 0.5, size=(DRAWS, len(pols)))
    m1 = draws.max(axis=1) - draws[:, pick]
    m2 = draws[:, best] - draws[:, pick]
    p_best = float(np.mean(draws[:, pick] >= draws.max(axis=1)))
    s1, s2 = summ(m1), summ(m2)
    return {"policies": pols, "n": {p: int(n[p]) for p in pols}, "k": {p: int(x) for p, x in zip(pols, k)},
            "pick": pols[pick], "observed_best": pols[best],
            "observed_regret_points": round(100 * float(real[best] - real[pick]), 1),
            "M1": s1, "M2": s2, "p_pick_is_true_best": round(p_best, 4),
            "M1_lower_above_0": s1["ci95"][0] > 0, "M2_lower_above_0": s2["ci95"][0] > 0,
            "pearson": pearson(sim, real)}


rng = np.random.default_rng(SEED)
out = {"tasks": {}}
for t in REAL:
    settings = ["primary", "S1", "S2"] if t in DRAWER else ["primary"]
    res = {s: audit(t, s, rng) for s in settings}
    est = [res[s]["M1_lower_above_0"] and res[s]["M2_lower_above_0"] for s in settings]
    prim = est[0]
    label = ("established" if all(est) else "established under the stated trial counts" if prim else "exploratory")
    if res["primary"]["observed_regret_points"] == 0:
        label = "pick is the observed real best"
    row = {"settings": res, "label": label}
    if t.startswith("google_robot"):
        pols = sorted(REAL[t])
        nb = [p for p in pols if p != BEGIN]
        row["pearson_all"] = pearson([SIM[t][p] for p in pols], [REAL[t][p] for p in pols])
        row["pearson_without_rt1_begin"] = pearson([SIM[t][p] for p in nb], [REAL[t][p] for p in nb])
        row["pearson_simpler_printed"] = SIMPLER_PRINTED_R[t]
    out["tasks"][t] = row

out.update({"source_file": SRC, "source_sha256": hashlib.sha256(open(SRC, "rb").read()).hexdigest(),
            "rules": "rules_v3.md", "seed": SEED, "draws": DRAWS,
            "computed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
json.dump(out, open(OUT, "w"), indent=1)
for t, r in out["tasks"].items():
    for s, v in r["settings"].items():
        print(f"{t:46s} {s:7s} pick={v['pick']:15s} best={v['observed_best']:15s} obs={v['observed_regret_points']:5.1f} "
              f"M1 {v['M1']['mean']:5.1f} {v['M1']['ci95']}  M2 {v['M2']['mean']:5.1f} {v['M2']['ci95']}  P(best)={v['p_pick_is_true_best']:.4f} r={v['pearson']}")
    print(f"{'':46s} label: {r['label']}" + (f"   r all {r['pearson_all']} / w/o begin {r['pearson_without_rt1_begin']} / printed {r['pearson_simpler_printed']}" if 'pearson_all' in r else ""))
