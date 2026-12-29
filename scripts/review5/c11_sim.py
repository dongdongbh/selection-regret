"""C11 item 3 — near-tie coverage of the double-bootstrap interval for a
difference in winner agreement.

    # one worker per (gap, dataset range); at most 6 at once
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c11_sim.py --gap 1 --lo 0 --hi 75
    uv run python scripts/review5/c11_sim.py --summarize      # truth by Monte Carlo + coverage

Generative model (one simulated audit):
  * the real 2,553 audit sessions' (policy A, policy B) list, kept verbatim, so the
    pair counts and slot orientation equal the real data;
  * true strengths theta* = the frozen reference theta with the top policy moved
    to (second + gap);
  * per session a latent outcome y ~ Bernoulli(sigma(theta*_A - theta*_B));
  * reference (human): TIE with the observed human tie rate, else y;
  * evaluator e: TIE with its observed tie rate, else y with probability q_e and
    the other side otherwise.  q_e is solved so that the expected half-credit
    accuracy against the human equals e's observed own-cohort accuracy.
    "LLMv-like" uses LLMv's tie rate and accuracy, "RR-8B-like" RR-8B's.
Winner agreement of e = P(argmax theta_e == argmax theta_ref) on the same data.
The population value is a Monte Carlo average over fresh simulated audits; the
double-bootstrap interval is c11's, at the size given by --outer/--inner.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c11_uncertainty as U          # noqa: E402
from c11_uncertainty import C, C1, K, F, rankmod   # noqa: E402

SIM = U.ROOT / "c11" / "_sim"
GAPS = [0.0, 0.05, None, 0.4]        # None = the real gap (0.176)
EVALS = {"LLMv-like": U.LLMV, "RR-8B-like": U.RR8}
N_TRUTH = 20_000
KP = U.KP


def setup() -> dict:
    """Session structure, frozen theta and calibration, all read from the real data."""
    st = C.load_sessions()
    h = st.human()
    cmp = rankmod.build_comparisons(h.policy_a, h.policy_b, h.preference, C.POLICIES)
    theta = U.point(cmp)
    labels = K.human_labels(st)
    t_h = float(np.mean([p == "TIE" for p in h.preference]))
    scores = C1.load_scores()
    ev = {}
    for name, arm in EVALS.items():
        ind = C.arm_preferences(scores[arm], st)
        acc = float(K.credit(ind, labels).mean())
        t_e = ind.n_ties / len(ind.session_ids)
        q = (acc - t_h * t_e - 0.5 * (t_h * (1 - t_e) + (1 - t_h) * t_e)) / ((1 - t_h) * (1 - t_e))
        assert 0.5 < q <= 1, (name, q)
        ev[name] = {"arm": arm, "n_own": len(ind.session_ids), "accuracy": acc,
                    "tie_rate": t_e, "q": q}
    return {"a": cmp.a_idx, "b": cmp.b_idx, "theta": theta, "t_h": t_h, "evals": ev}


def true_theta(S: dict, gap) -> np.ndarray:
    th = S["theta"].copy()
    o = np.argsort(-th)
    if gap is not None:
        th[o[0]] = th[o[1]] + gap
    return th


def simulate(S: dict, th: np.ndarray, rng, B: int):
    """B simulated audits -> credit arrays w_ab (B, n) for ref and each evaluator."""
    a, b = S["a"], S["b"]
    n = a.size
    p = 1.0 / (1.0 + np.exp(th[b] - th[a]))
    y = (rng.random((B, n)) < p).astype(float)             # 1 = A side
    out = [np.where(rng.random((B, n)) < S["t_h"], 0.5, y)]
    for e in S["evals"].values():
        tie = rng.random((B, n)) < e["tie_rate"]
        flip = rng.random((B, n)) >= e["q"]
        out.append(np.where(tie, 0.5, np.where(flip, 1.0 - y, y)))
    return out


def truth(S: dict, gi: int, gap) -> dict:
    th = true_theta(S, gap)
    rng = np.random.default_rng([C.SEED, 311, gi, 999_999])
    n = S["a"].size
    E_ab = F.incidence(S["a"], S["b"], np.ones(n), np.zeros(n), KP)
    E_ba = F.incidence(S["a"], S["b"], np.zeros(n), np.ones(n), KP)
    agree = []
    for _ in range(N_TRUTH // 1000):
        ws = simulate(S, th, rng, 1000)
        tops = [F.bt_batch((w @ E_ab + (1 - w) @ E_ba).reshape(-1, KP, KP), th).argmax(1)
                for w in ws]
        agree.append(np.stack([t == tops[0] for t in tops[1:]], 1))
    A = np.concatenate(agree).astype(float)                  # (N_TRUTH, 2)
    d = A[:, 0] - A[:, 1]
    true_top = int(np.argmax(th))
    return {"gap": float(th[np.argsort(-th)[0]] - th[np.argsort(-th)[1]]),
            "wa": A.mean(0).tolist(), "wa_se": (A.std(0, ddof=1) / np.sqrt(len(A))).tolist(),
            "diff": float(d.mean()), "diff_se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "true_top": C.POLICIES[true_top]}


def run_shard(gi: int, lo: int, hi: int, n_outer: int, n_inner: int) -> dict:
    t0 = time.time()
    S = setup()
    th = true_theta(S, GAPS[gi])
    names = list(S["evals"])
    res = []
    for d in range(lo, hi):
        rng = np.random.default_rng([C.SEED, 311, gi, d])
        ws = simulate(S, th, rng, 1)
        cmps = [rankmod.Comparisons(C.POLICIES, S["a"], S["b"], w[0], 1.0 - w[0]) for w in ws]
        r = U.double_boot(cmps[0], dict(zip(names, cmps[1:])), n_outer, n_inner,
                          seed=1_000_000 * (gi + 1) + d, sub=(0, 0))
        res.append(r["agree"])                               # (n_outer, 2)
        print(f"[c11:sim] gap#{gi} dataset {d} {time.time() - t0:.0f}s", flush=True)
    return {"gi": gi, "lo": lo, "hi": hi, "n_outer": n_outer, "n_inner": n_inner,
            "names": names, "agree": np.stack(res), "seconds": time.time() - t0}


def summarize(n_outer: int, n_inner: int) -> None:
    S = setup()
    names = list(S["evals"])
    rows, out, secs = [], [], 0.0
    for gi, gap in enumerate(GAPS):
        parts = [pickle.loads(p.read_bytes())
                 for p in sorted(SIM.glob(f"gap{gi}-*-o{n_outer}-i{n_inner}.pkl"))]
        if not parts:
            continue
        secs += sum(p["seconds"] for p in parts)
        A = np.concatenate([p["agree"] for p in sorted(parts, key=lambda p: p["lo"])])
        tr = truth(S, gi, gap)
        diff = A[:, :, 0] - A[:, :, 1]                          # (datasets, outer)
        lo_, hi_ = np.percentile(diff, 2.5, axis=1), np.percentile(diff, 97.5, axis=1)
        cov = (lo_ <= tr["diff"]) & (tr["diff"] <= hi_)
        c_e = []
        for k in range(2):
            l, h = np.percentile(A[:, :, k], 2.5, axis=1), np.percentile(A[:, :, k], 97.5, axis=1)
            c_e.append(float(((l <= tr["wa"][k]) & (tr["wa"][k] <= h)).mean()))
        nd = A.shape[0]
        se = float(np.sqrt(cov.mean() * (1 - cov.mean()) / nd))
        o = {"gap": tr["gap"], "n_datasets": nd, "truth": tr,
             "coverage_diff": float(cov.mean()), "coverage_diff_se": se,
             "miss_below": float((tr["diff"] < lo_).mean()),
             "miss_above": float((tr["diff"] > hi_).mean()),
             "mean_width": float((hi_ - lo_).mean()),
             "mean_outer_mean_diff": float(diff.mean()),
             "coverage_each": dict(zip(names, c_e))}
        out.append(o)
        rows.append([f"{tr['gap']:.3f}", nd, f"{tr['wa'][0]:.3f}", f"{tr['wa'][1]:.3f}",
                     f"{tr['diff']:+.3f} ± {tr['diff_se']:.3f}",
                     f"{o['mean_outer_mean_diff']:+.3f}", f"{o['mean_width']:.3f}",
                     f"**{o['coverage_diff']:.3f}** ± {se:.3f}",
                     f"{o['miss_below']:.3f} / {o['miss_above']:.3f}",
                     f"{c_e[0]:.3f} / {c_e[1]:.3f}"])
    ev = S["evals"]
    md = [f"Simulated audits: the real 2,553 sessions' policy pairs; true strengths = frozen "
          f"θ with the top-two gap set as listed (0.176 is the real gap); human ties at "
          f"{S['t_h']:.3f}. Evaluators follow the latent BT outcome with probability q and tie "
          "at their observed rate; q matches the observed half-credit accuracy: "
          + "; ".join(f"{k} (from {v['arm']}) accuracy {v['accuracy']:.3f}, tie rate "
                      f"{v['tie_rate']:.3f}, q = {v['q']:.3f}" for k, v in ev.items()) + ".",
          f"Truth = Monte Carlo over {N_TRUTH:,} fresh audits (± = MC standard error). "
          f"Interval = c11's double bootstrap at {n_outer}×{n_inner}. Difference = "
          f"{names[0]} − {names[1]}.", "",
          U.C.md_table(["top-two gap", "datasets", f"true WA {names[0]}", f"true WA {names[1]}",
                        "true Δ", "mean estimate Δ", "mean width",
                        "coverage of Δ (nominal 0.95)", "miss below / above",
                        f"coverage of each WA ({names[0]} / {names[1]})"], rows), "",
          f"Worker CPU time: {secs:,.0f} s."]
    SIM.mkdir(parents=True, exist_ok=True)
    (SIM / "sim_summary.json").write_text(json.dumps(
        {"n_outer": n_outer, "n_inner": n_inner, "n_truth": N_TRUTH, "evals": ev,
         "t_h": S["t_h"], "gaps": out, "worker_seconds": secs, "md": md},
        indent=2, default=C._jsonable) + "\n")
    print("\n".join(md))


def main() -> None:
    o, i = U.arg("--outer", U.N_OUTER, int), U.arg("--inner", U.N_INNER, int)
    if "--summarize" in sys.argv:
        summarize(o, i)
        return
    gi, lo, hi = U.arg("--gap", cast=int), U.arg("--lo", cast=int), U.arg("--hi", cast=int)
    out = run_shard(gi, lo, hi, o, i)
    SIM.mkdir(parents=True, exist_ok=True)
    p = SIM / f"gap{gi}-{lo:04d}-{hi:04d}-o{o}-i{i}.pkl"
    p.write_bytes(pickle.dumps(out))
    print(f"[c11:sim] done in {out['seconds']:.0f}s -> {p}", flush=True)


if __name__ == "__main__":
    main()
