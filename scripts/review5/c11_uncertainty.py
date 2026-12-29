"""C11 — uncertainty for winner agreement, BT fit diagnostics, tie handling, accounting.

    # workers (each writes runs/review5-2026-09-24/c11/_parts/...)
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c11_uncertainty.py --double own-2553
    ...  --double own-2545 | own-2506 | own-1839 | matched
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c11_uncertainty.py --ties
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c11_sim.py --gap 0 ...   (item 3)
    uv run python scripts/review5/c11_uncertainty.py --render

`--outer O --inner I` shrink the double bootstrap for a smoke run (parts are
named by size; render reads the full-size ones unless given the same flags).

Items:
 1. double-bootstrap interval for each c1 arm's winner agreement, own cohort, session unit
 2. LLMv − InternVL3 on the matched cohort; LLMv − RR-8B / RR-4B at 400x1000 vs c9's 200x500
 3. near-tie coverage simulation (c11_sim.py)
 4. BT fit diagnostics of the frozen reference
 5. ties dropped instead of half-wins
 6. paper-level literature summary from c5
 7. episode accounting (8,815 episodes vs 3,284 sessions)

Streams.  Double bootstrap: outer draws from default_rng(20260802) over the
cohort, inner draws of outer o from default_rng([20260802, o]) — c9's streams, so
the first 200 outer x first 500 inner draws of the matched run ARE c9's 200x500
run; render asserts the per-outer agreement equals c9's pickle exactly.  Single
level: default_rng(20260802), one session draw per row — c1's stream; the
ties-half recomputation must equal c1's p_agree for all 12 arms (asserted).
"""

from __future__ import annotations

import collections
import csv
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review3"))
sys.path.insert(0, str(REPO / "scripts" / "review5"))

import c1_selection as C1                     # noqa: E402
from c1_selection import A3, C, K, rankmod    # noqa: E402
import fastbt as F                            # noqa: E402

ROOT = REPO / "runs/review5-2026-09-24"
C.REVIEW_ROOT = ROOT
PARTS = ROOT / "c11" / "_parts"
C1_JSON = REPO / "runs/review3-2026-09-22/c1/c1.json"
C9_PAIRS = REPO / "runs/review4-2026-09-24/c9/_parts/double/pairs-o200-i500.pkl"
C5_CSV = REPO / "runs/review3-2026-09-22/c5/c5_coefficient_table.csv"
FREEZE = REPO / "runs/ranking_freeze/2026-08-02/manifest.json"

N_OUTER, N_INNER = 400, 1000
C9_OUTER, C9_INNER = 200, 500
KP = C.N_POLICIES
LLMV, RR4, RR8, IVL = ("llmv_qwen35_9b/video", "roboreward_4b/video",
                       "roboreward_8b/video", "internvl3_8b/video")
MATCHED_ARMS = [LLMV, IVL, RR8, RR4]
MATCHED_DIFFS = [(LLMV, IVL), (LLMV, RR8), (LLMV, RR4)]
N_PARAM_BOOT = 2000   # item 4 parametric bootstrap datasets


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def _cmp(ind, idx, drop_ties=False):
    pref = [ind.preference[i] for i in idx]
    c = rankmod.build_comparisons([ind.policy_a[i] for i in idx],
                                  [ind.policy_b[i] for i in idx], pref, C.POLICIES)
    if drop_ties:   # a tie gets zero weight: the same as dropping it, pairing kept
        t = np.array([p == "TIE" for p in pref])
        c = rankmod.Comparisons(c.policies, c.a_idx, c.b_idx,
                                np.where(t, 0.0, c.w_ab), np.where(t, 0.0, c.w_ba))
    return c


def cohort_groups(st, scores, cohort: str) -> list[dict]:
    """Arms grouped by shared paired-session index (c1's grouping), with comparisons."""
    tab, labels = st, list(C1.ARMS)
    if cohort == "matched":
        matched, _ = C1.matched_sessions(st, scores)
        tab, labels = A3.subset(st, matched), MATCHED_ARMS
    human = tab.human()
    inds = {l: C.arm_preferences(scores[l], tab) for l in labels}
    groups: dict = {}
    for l in labels:
        groups.setdefault(C.group_key(human, inds[l]), []).append(l)
    out = []
    for key, ls in groups.items():
        idx, _ = C._aligned(human, inds[ls[0]])
        g = {"n": len(idx), "labels": ls, "ids": list(key), "human": human, "inds": inds}
        for drop in (False, True):
            h = _cmp(human, idx, drop)
            arms = {}
            for l in ls:
                _, j_idx = C._aligned(human, inds[l])
                arms[l] = _cmp(inds[l], j_idx, drop)
            g["drop" if drop else "half"] = {"h": h, "arms": arms}
        out.append(g)
    return out


def point(cmp):
    return rankmod.bt_log_strengths(rankmod.win_matrix(cmp), ridge=C.RIDGE)


# ---------------------------------------------------------------------------
# items 1-2: double bootstrap
# ---------------------------------------------------------------------------


def double_boot(h, arms: dict, n_outer: int, n_inner: int, seed: int = C.SEED,
                sub=(C9_OUTER, C9_INNER), log: str = "") -> dict:
    """Per outer draw o: winner agreement over n_inner paired inner draws.

    Also returns the agreement over the first sub[1] inner draws of the first
    sub[0] outer draws (c9's 200x500 run is exactly that subset)."""
    labels = list(arms)
    Ms = [F.cmp_incidence(h)] + [F.cmp_incidence(arms[l]) for l in labels]
    Mall = np.hstack(Ms)
    inits = [point(h)] + [point(arms[l]) for l in labels]
    n = h.n_sessions
    rng_o = np.random.default_rng(seed)
    agree = np.empty((n_outer, len(labels)))
    agree_sub = np.full((min(sub[0], n_outer), len(labels)), np.nan)
    t0 = time.time()
    for o in range(n_outer):
        s0 = rng_o.integers(0, n, size=n)
        sel = s0[np.random.default_rng([seed, o]).integers(0, n, size=(n_inner, n))]
        W = F.counts(sel, n) @ Mall
        tops = [F.bt_batch(W[:, j * KP * KP:(j + 1) * KP * KP].reshape(-1, KP, KP),
                           inits[j]).argmax(1) for j in range(len(Ms))]
        match = np.stack([t == tops[0] for t in tops[1:]])        # (arms, n_inner)
        agree[o] = match.mean(1)
        if o < sub[0] and n_inner >= sub[1]:
            agree_sub[o] = match[:, :sub[1]].mean(1)
        if log and o % 50 == 0:
            print(f"  {log} outer {o}/{n_outer} {time.time() - t0:.0f}s", flush=True)
    return {"labels": labels, "agree": agree, "agree_sub": agree_sub, "n": n,
            "n_outer": n_outer, "n_inner": n_inner}


def run_double(name: str, n_outer: int, n_inner: int) -> dict:
    t0 = time.time()
    st = C.load_sessions()
    scores = C1.load_scores()
    cohort, size = ("matched", None) if name == "matched" else ("own", int(name.split("-")[1]))
    groups = [g for g in cohort_groups(st, scores, cohort) if size is None or g["n"] == size]
    assert len(groups) == 1, (name, [g["n"] for g in groups])
    g = groups[0]
    r = double_boot(g["half"]["h"], g["half"]["arms"], n_outer, n_inner, log=name)
    r.update(name=name, cohort=cohort, seconds=time.time() - t0)
    return r


# ---------------------------------------------------------------------------
# item 5 (and the c1 reproduction): single-level paired bootstrap, ties half / dropped
# ---------------------------------------------------------------------------


def single_boot(h, arms: dict, n_draws: int, seed: int = C.SEED, chunk: int = 1000):
    """c1's stream: default_rng(seed), one row of n session draws per bootstrap draw."""
    labels = list(arms)
    Ms = [F.cmp_incidence(h)] + [F.cmp_incidence(arms[l]) for l in labels]
    Mall = np.hstack(Ms)
    inits = [point(h)] + [point(arms[l]) for l in labels]
    n = h.n_sessions
    rng = np.random.default_rng(seed)
    draws = [[] for _ in Ms]
    for lo in range(0, n_draws, chunk):
        sel = rng.integers(0, n, size=(min(chunk, n_draws - lo), n))
        W = F.counts(sel, n) @ Mall
        for j in range(len(Ms)):
            draws[j].append(F.bt_batch(W[:, j * KP * KP:(j + 1) * KP * KP]
                                       .reshape(-1, KP, KP), inits[j]))
    d = [np.concatenate(x) for x in draws]
    return inits[0], d[0], {l: (inits[j + 1], d[j + 1]) for j, l in enumerate(labels)}


def run_ties(n_draws: int) -> dict:
    t0 = time.time()
    st = C.load_sessions()
    scores = C1.load_scores()
    out = {"half": {}, "drop": {}, "reference": {}}
    for g in cohort_groups(st, scores, "own"):
        for mode in ("half", "drop"):
            hp, hd, arms = single_boot(g[mode]["h"], g[mode]["arms"], n_draws)
            H = hd.argmax(1)
            ref = {"n_sessions": g["n"],
                   "n_non_tie": int(((g[mode]["h"].w_ab == 1) | (g[mode]["h"].w_ba == 1)).sum()),
                   "theta": hp, "top1": C.POLICIES[int(hp.argmax())],
                   "second": C.POLICIES[int(np.argsort(-hp)[1])],
                   "top_gap": float(np.sort(hp)[-1] - np.sort(hp)[-2]),
                   "p_keeps_own_top1": float((H == hp.argmax()).mean()),
                   "top1_share": {C.POLICIES[i]: float((H == i).mean()) for i in range(KP)
                                  if (H == i).any()}}
            out["reference"].setdefault(mode, {})[g["n"]] = ref
            for l, (ap, ad) in arms.items():
                tau_d = C.tau_rows(hd, ad)
                out[mode][l] = {
                    "n_sessions": g["n"],
                    "n_non_tie": int(((g[mode]["arms"][l].w_ab == 1) | (g[mode]["arms"][l].w_ba == 1)).sum()),
                    "tau": float(C.tau_rows(hp, ap)[0]),
                    "tau_ci": list(C.percentile_ci(tau_d)),
                    "pick": C.POLICIES[int(ap.argmax())],
                    "p_agree": float((ad.argmax(1) == H).mean()),
                    "p_keep": float((ad.argmax(1) == ap.argmax()).mean())}
        print(f"[c11:ties] n={g['n']} {g['labels']} {time.time() - t0:.0f}s", flush=True)
    out["n_draws"], out["seconds"] = n_draws, time.time() - t0
    return out


# ---------------------------------------------------------------------------
# item 4: BT fit diagnostics of the frozen reference
# ---------------------------------------------------------------------------


def bt_diagnostics(st, n_boot: int = N_PARAM_BOOT, seed: int = C.SEED) -> dict:
    human = st.human()
    cmp = rankmod.build_comparisons(human.policy_a, human.policy_b, human.preference,
                                    C.POLICIES)
    th = point(cmp)
    order = list(np.argsort(-th))                  # rows: higher-ranked policy first
    site = K.unit_maps(st)["site"]
    a, b = cmp.a_idx, cmp.b_idx
    tie = (cmp.w_ab == 0.5)
    lo_, hi_ = np.minimum(a, b), np.maximum(a, b)
    pair_of = lo_ * KP + hi_
    pairs = sorted(set(pair_of.tolist()))
    W = rankmod.win_matrix(cmp)

    def stats(Wm, thm):
        """Pearson residuals per pair, oriented i (higher frozen rank) over j."""
        res = []
        for p in pairs:
            i, j = divmod(p, KP)
            if order.index(j) < order.index(i):
                i, j = j, i
            n_ij = Wm[i, j] + Wm[j, i]
            pr = 1.0 / (1.0 + math.exp(thm[j] - thm[i]))
            res.append((Wm[i, j] - n_ij * pr) / math.sqrt(n_ij * pr * (1 - pr)))
        return np.array(res)

    r_obs = stats(W, th)
    rows = []
    for p, r in zip(pairs, r_obs):
        i, j = divmod(p, KP)
        if order.index(j) < order.index(i):
            i, j = j, i
        m = pair_of == p
        n_ij = int(m.sum())
        sites = collections.Counter(site[s] for s, mm in zip(human.session_ids, m) if mm)
        pr = 1.0 / (1.0 + math.exp(th[j] - th[i]))
        rows.append({"i": C.POLICIES[i], "j": C.POLICIES[j], "n_sessions": n_ij,
                     "n_ties": int((m & tie).sum()),
                     "observed_share_i": float(W[i, j] / n_ij), "bt_p_i": pr,
                     "pearson_residual": float(r),
                     "n_sites": len(sites),
                     "largest_site_share": max(sites.values()) / n_ij})

    # parametric bootstrap from the fitted model; ties at each pair's observed rate
    rng = np.random.default_rng([seed, 4])
    n = cmp.n_sessions
    pa = 1.0 / (1.0 + np.exp(th[b] - th[a]))                       # P(A side scores)
    t_rate = {p: float(tie[pair_of == p].mean()) for p in pairs}
    t_s = np.array([t_rate[p] for p in pair_of])
    r_s = (pa - t_s / 2) / (1 - t_s)                               # P(A | not tie)
    n_clip = int(((r_s < 0) | (r_s > 1)).sum())
    r_s = np.clip(r_s, 0, 1)
    E_ab = F.incidence(a, b, np.ones(n), np.zeros(n), KP)
    E_ba = F.incidence(a, b, np.zeros(n), np.ones(n), KP)
    X2, MX = np.empty(n_boot), np.empty(n_boot)
    for lo in range(0, n_boot, 500):
        B = min(500, n_boot - lo)
        u_t, u_w = rng.random((B, n)), rng.random((B, n))
        is_t = u_t < t_s
        wa = np.where(is_t, 0.5, (u_w < r_s).astype(float))
        Wb = (wa @ E_ab + (1 - wa) @ E_ba).reshape(-1, KP, KP)
        tb = F.bt_batch(Wb, th)
        for q in range(B):
            rr = stats(Wb[q], tb[q])
            X2[lo + q], MX[lo + q] = (rr ** 2).sum(), np.abs(rr).max()
    from scipy import stats as sps
    x2 = float((r_obs ** 2).sum())
    return {"theta": th, "rows": rows, "n_pairs": len(pairs),
            "pearson_x2": x2, "df_nominal": len(pairs) - (KP - 1),
            "chi2_p_nominal": float(sps.chi2.sf(x2, len(pairs) - (KP - 1))),
            "param_boot_n": n_boot, "param_boot_p_x2": float((X2 >= x2).mean()),
            "param_boot_x2_q": [float(np.percentile(X2, q)) for q in (50, 95, 99)],
            "max_abs_residual": float(np.abs(r_obs).max()),
            "param_boot_p_maxres": float((MX >= np.abs(r_obs).max()).mean()),
            "param_boot_maxres_q": [float(np.percentile(MX, q)) for q in (50, 95, 99)],
            "n_sessions_clipped": n_clip}


# ---------------------------------------------------------------------------
# items 6, 7
# ---------------------------------------------------------------------------


def literature() -> dict:
    rows = list(csv.DictReader(open(C5_CSV, encoding="utf-8")))
    classes = sorted({r["coefficient type"][0] for r in rows})
    out = {}
    for r in rows:
        p = out.setdefault(r["paper"], {"arxiv": r["arxiv"], "n": 0,
                                        "by_class": {c: 0 for c in classes},
                                        "n_policy_level": 0, "excl_zero": [],
                                        "t2_excl_zero": []})
        p["n"] += 1
        p["by_class"][r["coefficient type"][0]] += 1
        lo, hi = r["tier interval lo"], r["tier interval hi"]
        perm = r["exact permutation p (two-sided)"]
        ex = ((lo and hi and (float(lo) > 0 or float(hi) < 0))
              or (perm and float(perm) <= 0.05))
        if r["tier"].startswith("T1"):
            p["n_policy_level"] += 1
            if ex:
                p["excl_zero"].append(f"#{r['#']} {r['coefficient']} "
                                      f"({r['printed value']}; "
                                      + (f"[{lo}, {hi}]" if lo else f"perm p={perm}") + ")")
        elif r["tier"].startswith("T2") and ex:
            p["t2_excl_zero"].append(f"#{r['#']}")
    return {"classes": {c: next(r["coefficient type"] for r in rows
                                if r["coefficient type"][0] == c) for c in classes},
            "n_rows": len(rows), "papers": out}


def episodes() -> dict:
    import pyarrow.parquet as pq
    t = pq.read_table(str(C.SESSIONS_PARQUET)).to_pydict()
    prim = set(C.POLICIES)
    fz = json.loads(FREEZE.read_text())["row_counts"]
    n = len(t["session_id"])
    by_slots = collections.Counter(len(e) for e in t["episode_policies"])
    app = collections.Counter(p for e in t["episode_policies"] for p in e)
    ab_prim = sum((a in prim) + (b in prim) for a, b in zip(t["policy_a"], t["policy_b"]))
    both = sum(a in prim and b in prim for a, b in zip(t["policy_a"], t["policy_b"]))
    rest = sum(p in prim for e in t["episode_policies"] for p in e[2:])
    audit = len(C.load_sessions().rows)
    prim_app = sum(app[p] for p in prim)
    assert prim_app == sum(fz["primary_policies"].values()), prim_app
    assert all(app[p] == v for p, v in fz["all_policies"].items())
    return {"n_sessions_table": n,
            "sessions_by_n_policies": dict(sorted(by_slots.items())),
            "slot_count_equals_n_policy_slots": all(
                len(e) == s for e, s in zip(t["episode_policies"], t["n_policy_slots"])),
            "episode_appearances_all": sum(app.values()),
            "episode_appearances_primary": prim_app,
            "primary_in_slot_A_or_B": ab_prim, "primary_in_slots_C_plus": rest,
            "sessions_A_and_B_both_primary": both, "audit_sessions": audit,
            "per_policy": {p: app[p] for p in C.POLICIES},
            "other_policies": {p: v for p, v in app.items() if p not in prim}}


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def f3(x):
    return f"{x:.3f}"


def ci3(lo, hi):
    return f"[{lo:.3f}, {hi:.3f}]"


def render(n_outer: int, n_inner: int, n_draws: int = C.N_BOOTSTRAP) -> None:
    c1 = json.loads(C1_JSON.read_text())["schemes"]["session"]
    dparts = {p.name.split("-o")[0]: pickle.loads(p.read_bytes())
              for p in sorted((PARTS / "double").glob(f"*-o{n_outer}-i{n_inner}.pkl"))}
    ties_p = PARTS / ("ties.json" if n_draws == C.N_BOOTSTRAP else f"ties-d{n_draws}.json")
    ties = json.loads(ties_p.read_text())
    sim_p = ROOT / "c11" / "_sim" / "sim_summary.json"
    sim = json.loads(sim_p.read_text()) if sim_p.is_file() else None
    st = C.load_sessions()
    md, payload, inputs = [], {}, [C.SESSIONS_PARQUET, C1_JSON, C9_PAIRS, C5_CSV, FREEZE,
                                   ties_p]
    inputs += sorted((PARTS / "double").glob(f"*-o{n_outer}-i{n_inner}.pkl"))
    runtimes = {k: v["seconds"] for k, v in dparts.items()}
    runtimes["ties"] = ties["seconds"]

    # reproduction checks
    rep = {l: (ties["half"][l]["p_agree"], c1["own"]["arms"][l]["p_agree"]) for l in C1.ARMS}
    rep_ok = all(a == b for a, b in rep.values())
    assert rep_ok or n_draws != C.N_BOOTSTRAP, rep

    # ---- item 1
    rows1, fig = [], []
    for l, (status, _, _) in C1.ARMS.items():
        part = next(v for v in dparts.values() if v["cohort"] == "own" and l in v["labels"])
        a = part["agree"][:, part["labels"].index(l)]
        lo, hi = C.percentile_ci(a)
        pt = c1["own"]["arms"][l]["p_agree"]
        fig.append({"arm": l, "status": status, "n_sessions": part["n"], "point": pt,
                    "lo": lo, "hi": hi, "outer_mean": float(a.mean()),
                    "outer_sd": float(a.std(ddof=1))})
        rows1.append([l, status, part["n"], f3(pt), ci3(lo, hi), f3(a.mean()),
                      f3(a.std(ddof=1))])
    payload["item1_own_winner_agreement"] = fig
    d = C.out_dir("c11")
    with open(d / "c11_fig2a_errorbars.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fig[0]))
        w.writeheader()
        w.writerows(fig)

    # ---- item 2
    m = dparts.get("matched")
    rows2, out2, c9chk = [], [], None
    if m is not None:
        c9 = pickle.loads(C9_PAIRS.read_bytes())
        if n_outer >= C9_OUTER and n_inner >= C9_INNER:
            dmax = max(float(np.abs(m["agree_sub"][:, m["labels"].index(k)] - c9["agree"][k]).max())
                       for k in (LLMV, RR8, RR4))
            assert dmax == 0.0, dmax
            c9chk = {"max_abs_diff_per_outer_agreement": dmax, "outer": C9_OUTER,
                     "inner": C9_INNER, "exact": True}
        mc1 = c1["matched"]["arms"]
        for a_, b_ in MATCHED_DIFFS:
            ia, ib = m["labels"].index(a_), m["labels"].index(b_)
            diff = m["agree"][:, ia] - m["agree"][:, ib]
            lo, hi = C.percentile_ci(diff)
            o = {"a": a_, "b": b_, "n_sessions": m["n"],
                 "single_level_delta": mc1[a_]["p_agree"] - mc1[b_]["p_agree"],
                 "outer_mean_delta": float(diff.mean()), "ci": [lo, hi],
                 "share_outer_delta_le_0": float((diff <= 0).mean())}
            if (a_, b_) != (LLMV, IVL) and c9chk:
                old = c9["agree"][a_] - c9["agree"][b_]
                o["c9_200x500_ci"] = list(C.percentile_ci(old))
                o["c9_200x500_outer_mean_delta"] = float(old.mean())
                o["c9_200x500_share_le_0"] = float((old <= 0).mean())
            out2.append(o)
            rows2.append([f"{a_} − {b_}", m["n"], C.fmt(o["single_level_delta"]),
                          C.fmt(o["outer_mean_delta"]), K.ci_str(lo, hi),
                          f3(o["share_outer_delta_le_0"]),
                          K.ci_str(*o["c9_200x500_ci"]) if "c9_200x500_ci" in o else "—",
                          f3(o["c9_200x500_share_le_0"]) if "c9_200x500_ci" in o else "—"])
        payload["item2_matched_contrasts"] = {"rows": out2, "c9_reproduction": c9chk,
                                              "per_arm_outer_mean": {
                                                  l: float(m["agree"][:, i].mean())
                                                  for i, l in enumerate(m["labels"])}}

    # ---- item 4
    bt = bt_diagnostics(st)
    payload["item4_bt_diagnostics"] = bt
    rows4 = [[r["i"], r["j"], r["n_sessions"], r["n_ties"], f3(r["observed_share_i"]),
              f3(r["bt_p_i"]), f"{r['pearson_residual']:+.2f}", r["n_sites"],
              f3(r["largest_site_share"])] for r in bt["rows"]]

    # ---- item 5
    rows5 = []
    for l in C1.ARMS:
        hf, dr = ties["half"][l], ties["drop"][l]
        rows5.append([l, hf["n_sessions"], dr["n_non_tie"],
                      f"{C.fmt(hf['tau'])} → {C.fmt(dr['tau'])} {K.ci_str(*dr['tau_ci'])}",
                      f"{hf['pick']} → {dr['pick']}",
                      f"{f3(hf['p_agree'])} → {f3(dr['p_agree'])}"])
    ref_rows = []
    for mode in ("half", "drop"):
        for n_, r in sorted(ties["reference"][mode].items(), key=lambda kv: -int(kv[0])):
            ref_rows.append([mode, n_, r["n_non_tie"], r["top1"], r["second"],
                             f3(r["top_gap"]), f3(r["p_keeps_own_top1"]),
                             ", ".join(f"{k} {v:.3f}" for k, v in
                                       sorted(r["top1_share"].items(), key=lambda kv: -kv[1]))])
    payload["item5_ties_dropped"] = ties

    # ---- item 6
    lit = literature()
    payload["item6_literature"] = lit
    cl = list(lit["classes"])
    rows6 = [[p, v["arxiv"], v["n"]] + [v["by_class"][c] for c in cl]
             + [v["n_policy_level"], "yes" if v["excl_zero"] else "no",
                "; ".join(v["excl_zero"]) or "—"]
             for p, v in sorted(lit["papers"].items(), key=lambda kv: -kv[1]["n"])]

    # ---- item 7
    ep = episodes()
    payload["item7_episodes"] = ep

    # ---- item 3
    if sim:
        payload["item3_simulation"] = sim
        inputs += [sim_p] + sorted((ROOT / "c11" / "_sim").glob(
            f"gap*-o{sim['n_outer']}-i{sim['n_inner']}.pkl"))

    # ---- markdown
    md += ["# C11 — uncertainty for winner agreement, BT diagnostics, tie handling", "",
           "Winner agreement = share of paired session-bootstrap draws where the evaluator's "
           "top-1 equals the reference top-1 of the same draw (c1). Session unit throughout.", "",
           "## Checks", "",
           f"- Batched BT solver vs `rankmod` L-BFGS on 300 human resamples: "
           f"{F.check(rankmod.build_comparisons(st.human().policy_a, st.human().policy_b, st.human().preference, C.POLICIES), rankmod, 300)}",
           f"- Ties-half single-level recomputation (10,000 draws, c1 stream) equals c1's own-cohort "
           f"session p_agree for all 12 arms: **{'EXACT' if rep_ok else 'NO'}**",
           (f"- Matched double bootstrap: first {C9_OUTER} outer × first {C9_INNER} inner draws "
            f"reproduce c9's per-outer agreement for LLMv, RR-8B, RR-4B: **EXACT** "
            f"(max |diff| {c9chk['max_abs_diff_per_outer_agreement']})" if c9chk else
            "- c9 reproduction: not checked at this size"), "",
           "## Runtimes (seconds, one process each, nice 10, 1 thread)", "",
           C.md_table(["part", "seconds"], [[k, f"{v:.0f}"] for k, v in runtimes.items()]), "",
           f"## 1. Winner agreement per evaluator with a double-bootstrap interval (own cohort)", "",
           f"{n_outer} outer session resamples (default_rng(20260802)) × {n_inner} inner paired "
           "draws each (default_rng([20260802, o])). Interval = 2.5/97.5 percentiles over outer "
           "draws of the inner winner agreement. `point` = c1's 10,000-draw single-level value "
           "(Figure 2a). Arms that share a cohort share the streams.", "",
           C.md_table(["arm", "status", "n", "point", "95% interval", "outer mean", "outer sd"],
                      rows1), ""]
    if rows2:
        md += ["## 2. Headline contrasts (matched cohort)", "",
               f"Same double bootstrap, {n_outer}×{n_inner}, on the {m['n']:,} matched sessions; "
               "all four readouts share each draw. `single-level Δ` = c1 matched p_agree "
               "difference (10,000 draws). The c9 columns are the 200×500 interval recomputed "
               "from c9's pickle (identical to c9's table).", "",
               C.md_table(["difference", "n", "single-level Δ", "outer-mean Δ",
                           "95% interval", "share outer Δ≤0", "c9 200×500 interval",
                           "c9 share Δ≤0"], rows2), ""]
    if sim:
        md += ["## 3. Near-tie coverage simulation", "", *sim["md"], ""]
    md += ["## 4. Bradley–Terry fit of the frozen reference (2,553 sessions)", "",
           "Rows: policy i is the higher-ranked of the pair. `observed` = i's share of the "
           "pair's sessions won, ties half. `BT p` = σ(θ_i − θ_j). Pearson residual = "
           "(wins_i − n·p)/√(n·p(1−p)). Sites = distinct evaluation locations.", "",
           C.md_table(["i", "j", "sessions", "ties", "observed", "BT p", "residual",
                       "sites", "largest site share"], rows4), "",
           f"- Sum of squared Pearson residuals: **{bt['pearson_x2']:.2f}** over "
           f"{bt['n_pairs']} pairs (nominal χ² df {bt['df_nominal']}, p = "
           f"{bt['chi2_p_nominal']:.3f}; binomial variance ignores ties, so the nominal "
           "reference is only indicative).",
           f"- Parametric bootstrap ({bt['param_boot_n']:,} datasets from the fitted BT, ties "
           "at each pair's observed rate, refit each time): P(X² ≥ observed) = "
           f"**{bt['param_boot_p_x2']:.3f}**; bootstrap X² median/95th/99th = "
           + " / ".join(f"{q:.1f}" for q in bt["param_boot_x2_q"]) + ".",
           f"- Max |residual| {bt['max_abs_residual']:.2f}; parametric P(max ≥ observed) = "
           f"**{bt['param_boot_p_maxres']:.3f}** (bootstrap median/95th/99th "
           + " / ".join(f"{q:.2f}" for q in bt["param_boot_maxres_q"]) + ").",
           f"- Sessions whose non-tie win probability had to be clipped to [0, 1]: "
           f"{bt['n_sessions_clipped']}.", "",
           "## 5. Ties dropped instead of half-wins (session unit, own cohort)", "",
           f"{ties['n_draws']:,} paired draws on c1's stream. A tie gets zero weight in its own "
           "fit (reference ties drop from the reference, an evaluator's ties from that "
           "evaluator); resampling stays over all cohort sessions, so the pairing is kept.", "",
           "### Reference", "",
           C.md_table(["ties", "cohort n", "non-tie sessions", "top-1", "#2", "θ gap",
                       "P(keeps own top-1)", "top-1 share over draws"], ref_rows), "",
           "### Evaluators (ties half → ties dropped)", "",
           C.md_table(["arm", "cohort n", "non-tie sessions (dropped)", "τ half → dropped [95%]",
                       "pick", "winner agreement"], rows5), "",
           "## 6. Literature summary by paper (c5 table, 82 coefficients)", "",
           "Classes: " + "; ".join(f"**{c}** = {v.split('—', 1)[1].strip()}"
                                   for c, v in lit["classes"].items()) + ". "
           "Policy-level = tier T1 (a policy-level interval or exact permutation test). "
           "Excludes zero = T1 Fisher interval excludes 0, or exact permutation p ≤ 0.05.", "",
           C.md_table(["paper", "arXiv", "coefficients"] + cl
                      + ["policy-level (T1)", "≥1 policy-level excludes 0", "which"], rows6), "",
           "## 7. Episode accounting", "",
           f"- The sessions table has **{ep['n_sessions_table']:,}** sessions. Sessions by "
           "number of policies (episode slots): "
           + ", ".join(f"{k} policies: {v:,}" for k, v in ep["sessions_by_n_policies"].items())
           + ".",
           f"- Episode appearances, all policies: **{ep['episode_appearances_all']:,}**; the "
           f"seven primary policies: **{ep['episode_appearances_primary']:,}** (= the freeze "
           "manifest's per-policy counts, asserted).",
           f"- Of the primary appearances, {ep['primary_in_slot_A_or_B']:,} sit in slot A or B "
           f"and {ep['primary_in_slots_C_plus']:,} in slots C and later.",
           f"- Sessions whose A and B are both primary: {ep['sessions_A_and_B_both_primary']:,} "
           f"(audit sessions: {ep['audit_sessions']:,}), i.e. "
           f"{2 * ep['sessions_A_and_B_both_primary']:,} compared primary episodes.",
           "- Per policy: " + ", ".join(f"{p} {v:,}" for p, v in ep["per_policy"].items()),
           "- Other policies: " + ", ".join(f"{p} {v:,}" for p, v in ep["other_policies"].items()),
           ""]
    payload["meta"] = {"n_outer": n_outer, "n_inner": n_inner, "seed": C.SEED,
                       "runtimes_seconds": runtimes, "c1_reproduction_exact": rep_ok}
    out = C.write_outputs("c11", markdown="\n".join(md), payload=payload, inputs=inputs,
                          config={"n_outer": n_outer, "n_inner": n_inner,
                                  "n_single_draws": ties["n_draws"],
                                  "param_boot": N_PARAM_BOOT, "arms": list(C1.ARMS),
                                  "matched_diffs": MATCHED_DIFFS},
                          row_counts={"arms": len(C1.ARMS), "bt_pairs": bt["n_pairs"],
                                      "papers": len(lit["papers"])})
    print(f"[c11] wrote {out}")


def arg(flag, default=None, cast=str):
    return cast(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def main() -> None:
    o, i = arg("--outer", N_OUTER, int), arg("--inner", N_INNER, int)
    if "--render" in sys.argv:
        render(o, i, arg("--draws", C.N_BOOTSTRAP, int))
        return
    if "--ties" in sys.argv:
        n = arg("--draws", C.N_BOOTSTRAP, int)
        out = run_ties(n)
        PARTS.mkdir(parents=True, exist_ok=True)
        p = PARTS / ("ties.json" if n == C.N_BOOTSTRAP else f"ties-d{n}.json")
        p.write_text(json.dumps(out, default=C._jsonable) + "\n")
        print(f"[c11:ties] done in {out['seconds']:.0f}s -> {p}", flush=True)
        return
    name = arg("--double")
    out = run_double(name, o, i)
    p = PARTS / "double" / f"{name}-o{o}-i{i}.pkl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(out))
    print(f"[c11:double] {name} done in {out['seconds']:.0f}s -> {p}", flush=True)


if __name__ == "__main__":
    main()
