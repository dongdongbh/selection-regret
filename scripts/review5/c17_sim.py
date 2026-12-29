"""C17 — coverage when an evaluator's errors target the top of the ranking (review 5).

    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c17_sim.py --calibrate
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c17_sim.py --lo 0 --hi 50 --outer 200 --inner 500
    uv run python scripts/review5/c17_sim.py --summarize --outer 200 --inner 500

c11_sim's generative model at the real top-two gap (0.176): the real 2,553 session
pairs, one latent BT outcome per session, the human reports it or ties at 0.145.
An evaluator ties at its observed rate; otherwise it reverses the latent outcome
with a per-session probability.  Unbiased (c11): reversal 1 - q everywhere.
Biased twins keep the SAME tie rate and the SAME expected half-credit accuracy
against the human (accuracy is linear in the mean reversal probability, so the
mean reversal over the 2,553 sessions is held at 1 - q exactly):
  * top-pair: reversal b on sessions comparing the true #1 and #2 policies,
    r_o on all others, r_o = (n(1-q) - n_L b) / (n - n_L);
  * favour-#2: in every session involving the true #2 policy, a latent #2 loss
    is reversed (reported as a #2 win) with probability b; every other reversal
    (including a latent #2 win) has probability r_o, solved from the expected
    number of latent #2 losses.
All six evaluators are simulated on the same audits (shared latent outcomes and
human labels); ties and reversals are drawn independently per evaluator.
Difference = unbiased twin - biased twin.  The interval is c11's double bootstrap.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c11_sim as S11                                    # noqa: E402
import c11_uncertainty as U                              # noqa: E402
from c11_uncertainty import C, F, KP, rankmod            # noqa: E402
from robojudge import io as rjio                         # noqa: E402

OUT = U.ROOT / "c17"
PARTS = OUT / "_parts"
GI = 2                                   # c11 GAPS[2] = the real gap
N_TRUTH = 20_000
N_CAL = 4_000
BASES = {"RR-8B-like": "RR-8B-like", "LLMv-like": "LLMv-like"}
# b per (kind, base); fixed from --calibrate (see c17.md).  Top-pair: the smallest
# multiple of 0.1 at which BOTH twins' grid winner agreement is >= 0.10 below the
# unbiased twin's (one common b).  Favour-#2 is much steeper, so the smallest
# 0.02 step with a drop >= 0.10.
B = {("top", "RR-8B-like"): 0.70, ("top", "LLMv-like"): 0.70,
     ("fav2", "RR-8B-like"): 0.12, ("fav2", "LLMv-like"): 0.28}
DIFFS = [("RR-8B-like", "RR-8B-like top-pair"), ("LLMv-like", "LLMv-like top-pair"),
         ("RR-8B-like", "RR-8B-like favour-#2"), ("LLMv-like", "LLMv-like favour-#2")]


def model():
    S = S11.setup()
    th = S11.true_theta(S, S11.GAPS[GI])
    o = np.argsort(-th)
    S.update(th=th, top1=int(o[0]), top2=int(o[1]))
    return S


def spec(S, base: str, kind: str = "none", b: float = 0.0) -> dict:
    """Tie rate and per-session reversal probabilities rA (latent A win -> B) and rB."""
    e = S["evals"][base]
    a, bb, th, t1, t2 = S["a"], S["b"], S["th"], S["top1"], S["top2"]
    n, r = a.size, 1.0 - e["q"]
    rA, rB = np.full(n, r), np.full(n, r)
    if kind == "top":
        L = ((a == t1) & (bb == t2)) | ((a == t2) & (bb == t1))
        r_o = (n * r - L.sum() * b) / (n - L.sum())
        rA, rB = np.where(L, b, r_o), np.where(L, b, r_o)
    elif kind == "fav2":
        pA = 1.0 / (1.0 + np.exp(th[bb] - th[a]))            # P(latent A win)
        a2, b2 = a == t2, bb == t2
        exp_loss = (pA[b2]).sum() + (1 - pA[a2]).sum()        # expected latent #2 losses
        r_o = (n * r - b * exp_loss) / (n - exp_loss)
        rA = np.where(b2, b, r_o)                             # A win = #2 (as B) lost
        rB = np.where(a2, b, r_o)                             # B win = #2 (as A) lost
    else:
        r_o = r
    assert 0.0 <= r_o <= 1.0, (base, kind, b, r_o)
    pA = 1.0 / (1.0 + np.exp(th[bb] - th[a]))
    mean_rev = float((pA * rA + (1 - pA) * rB).mean())
    assert abs(mean_rev - r) < 1e-12, (mean_rev, r)
    return {"base": base, "kind": kind, "b": b, "r_other": float(r_o), "tie_rate": e["tie_rate"],
            "rA": rA, "rB": rB, "expected_accuracy": expected_acc(S, e["tie_rate"], mean_rev)}


def expected_acc(S, t_e, mean_rev):
    t_h = S["t_h"]
    return float(t_h * t_e + 0.5 * (t_h * (1 - t_e) + (1 - t_h) * t_e)
                 + (1 - t_h) * (1 - t_e) * (1 - mean_rev))


def evaluators(S) -> dict:
    ev = {}
    for base in BASES:
        ev[base] = spec(S, base)
        ev[f"{base} top-pair"] = spec(S, base, "top", B[("top", base)])
        ev[f"{base} favour-#2"] = spec(S, base, "fav2", B[("fav2", base)])
    return ev


def simulate(S, specs: list, rng, n_audits: int) -> list:
    a, b, th = S["a"], S["b"], S["th"]
    n = a.size
    p = 1.0 / (1.0 + np.exp(th[b] - th[a]))
    y = (rng.random((n_audits, n)) < p).astype(float)       # 1 = A side
    out = [np.where(rng.random((n_audits, n)) < S["t_h"], 0.5, y)]
    for sp in specs:
        tie = rng.random((n_audits, n)) < sp["tie_rate"]
        rev = rng.random((n_audits, n)) < np.where(y == 1.0, sp["rA"], sp["rB"])
        out.append(np.where(tie, 0.5, np.where(rev, 1.0 - y, y)))
    return out


def truth(S, specs: list, n_audits: int, seed_tag: int) -> dict:
    """Monte Carlo winner agreement (and accuracy vs the human) over fresh audits."""
    rng = np.random.default_rng([C.SEED, 317, seed_tag])
    n = S["a"].size
    E_ab = F.incidence(S["a"], S["b"], np.ones(n), np.zeros(n), KP)
    E_ba = F.incidence(S["a"], S["b"], np.zeros(n), np.ones(n), KP)
    agree, acc = [], []
    for _ in range(n_audits // 1000):
        ws = simulate(S, specs, rng, 1000)
        tops = [F.bt_batch((w @ E_ab + (1 - w) @ E_ba).reshape(-1, KP, KP), S["th"]).argmax(1)
                for w in ws]
        agree.append(np.stack([t == tops[0] for t in tops[1:]], 1))
        acc.append(np.stack([1 - np.abs(w - ws[0]).mean(1) for w in ws[1:]], 1))
    A = np.concatenate(agree).astype(float)
    return {"A": A, "wa": A.mean(0), "wa_se": A.std(0, ddof=1) / np.sqrt(len(A)),
            "acc": np.concatenate(acc).mean(0)}


def calibrate() -> dict:
    """True winner agreement over a grid of b, common random numbers per base."""
    S = model()
    res = {}
    for base in BASES:
        for kind in ("top", "fav2"):
            specs, grid = [spec(S, base)], []
            for b in np.round(np.arange(0.02, 1.001, 0.02), 2):
                try:
                    specs.append(spec(S, base, kind, float(b)))
                    grid.append(float(b))
                except AssertionError:
                    pass
            tr = truth(S, specs, N_CAL, 1 + list(BASES).index(base))
            res[f"{base} {kind}"] = {"b": grid, "wa_unbiased": float(tr["wa"][0]),
                                     "wa": tr["wa"][1:].tolist(), "acc": tr["acc"].tolist(),
                                     "r_other": [s["r_other"] for s in specs[1:]]}
            print(f"[c17:cal] {base} {kind}: unbiased WA {tr['wa'][0]:.3f}; "
                  + ", ".join(f"b={g:.2f}:{w:.3f}" for g, w in zip(grid, tr["wa"][1:])), flush=True)
    return res


def run_shard(lo: int, hi: int, n_outer: int, n_inner: int) -> dict:
    t0 = time.time()
    S = model()
    ev = evaluators(S)
    names = list(ev)
    res = []
    for d in range(lo, hi):
        rng = np.random.default_rng([C.SEED, 317, 0, d])
        ws = simulate(S, list(ev.values()), rng, 1)
        cmps = [rankmod.Comparisons(C.POLICIES, S["a"], S["b"], w[0], 1.0 - w[0]) for w in ws]
        r = U.double_boot(cmps[0], dict(zip(names, cmps[1:])), n_outer, n_inner,
                          seed=17_000_000 + d, sub=(0, 0))
        res.append(r["agree"])                               # (n_outer, evaluators)
        print(f"[c17:sim] dataset {d} {time.time() - t0:.0f}s", flush=True)
    return {"lo": lo, "hi": hi, "n_outer": n_outer, "n_inner": n_inner, "names": names,
            "agree": np.stack(res), "seconds": time.time() - t0}


def cover(x, lo, hi):
    return float(((lo <= x) & (x <= hi)).mean())


def summarize(n_outer: int, n_inner: int) -> None:
    S = model()
    ev = evaluators(S)
    names = list(ev)
    files = sorted(PARTS.glob(f"*-o{n_outer}-i{n_inner}.pkl"))
    parts = sorted((pickle.loads(p.read_bytes()) for p in files), key=lambda p: p["lo"])
    assert parts and all(p["names"] == names for p in parts)
    A = np.concatenate([p["agree"] for p in parts])          # (datasets, outer, evaluators)
    secs = sum(p["seconds"] for p in parts)
    tr = truth(S, list(ev.values()), N_TRUTH, 0)
    nd = A.shape[0]
    per_eval = {}
    for k, nm in enumerate(names):
        l, h = np.percentile(A[:, :, k], 2.5, 1), np.percentile(A[:, :, k], 97.5, 1)
        per_eval[nm] = {"b": ev[nm]["b"], "r_other": ev[nm]["r_other"],
                        "tie_rate": ev[nm]["tie_rate"],
                        "expected_accuracy": ev[nm]["expected_accuracy"],
                        "mc_accuracy": float(tr["acc"][k]),
                        "true_wa": float(tr["wa"][k]), "true_wa_se": float(tr["wa_se"][k]),
                        "mean_estimate": float(A[:, :, k].mean()),
                        "mean_width": float((h - l).mean()),
                        "coverage": cover(tr["wa"][k], l, h)}
    scen = []
    for u, bsd in DIFFS:
        i, j = names.index(u), names.index(bsd)
        dT = tr["A"][:, i] - tr["A"][:, j]
        td, td_se = float(dT.mean()), float(dT.std(ddof=1) / np.sqrt(len(dT)))
        D = A[:, :, i] - A[:, :, j]
        l, h = np.percentile(D, 2.5, 1), np.percentile(D, 97.5, 1)
        c = cover(td, l, h)
        scen.append({"unbiased": u, "biased": bsd, "b": ev[bsd]["b"],
                     "true_wa_unbiased": per_eval[u]["true_wa"],
                     "true_wa_biased": per_eval[bsd]["true_wa"],
                     "true_diff": td, "true_diff_se": td_se,
                     "mean_estimate_diff": float(D.mean()), "mean_width": float((h - l).mean()),
                     "coverage_diff": c, "coverage_diff_se": float(np.sqrt(c * (1 - c) / nd)),
                     "miss_below": float((td < l).mean()), "miss_above": float((td > h).mean()),
                     "share_lower_bound_above_0": float((l > 0).mean()),
                     "coverage_unbiased": per_eval[u]["coverage"],
                     "coverage_biased": per_eval[bsd]["coverage"]})
    cal = json.loads((OUT / "c17_calibration.json").read_text())
    n_L = int((((S["a"] == S["top1"]) & (S["b"] == S["top2"]))
               | ((S["a"] == S["top2"]) & (S["b"] == S["top1"]))).sum())
    n_2 = int(((S["a"] == S["top2"]) | (S["b"] == S["top2"])).sum())
    res = {"n_outer": n_outer, "n_inner": n_inner, "n_datasets": nd, "n_truth": N_TRUTH,
           "gap": float(S["th"][S["top1"]] - S["th"][S["top2"]]),
           "top1": C.POLICIES[S["top1"]], "top2": C.POLICIES[S["top2"]],
           "n_sessions": int(S["a"].size), "n_leading_pair_sessions": n_L,
           "n_sessions_with_top2": n_2, "t_h": S["t_h"], "evaluators": per_eval,
           "scenarios": scen, "calibration": cal, "worker_seconds": secs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c17.json").write_text(json.dumps(res, indent=1, default=C._jsonable) + "\n")
    render(res)
    rjio.write_manifest(OUT, inputs=[rjio.file_input(p) for p in
                                     [OUT / "c17.json", OUT / "c17_calibration.json",
                                      C.SESSIONS_PARQUET, *files]],
                        config={"analysis": "c17", "seed": C.SEED, "gap_index": GI,
                                "n_outer": n_outer, "n_inner": n_inner, "n_truth": N_TRUTH,
                                "b": {f"{k} {b}": v for (k, b), v in B.items()}},
                        row_counts={"datasets": nd, "sessions": int(S["a"].size),
                                    "leading_pair_sessions": n_L})


def f3(x):
    return f"{x:.3f}"


def render(res: dict) -> None:
    ev = res["evaluators"]
    kinds = {"top-pair": "top-pair reversal", "favour-#2": "favour #2"}
    rows = [[f"{s['unbiased']} vs {s['biased']}", f3(s["b"]),
             f"{f3(s['true_wa_unbiased'])} / {f3(s['true_wa_biased'])}",
             f"{s['true_diff']:+.3f} ± {s['true_diff_se']:.3f}",
             f"{s['mean_estimate_diff']:+.3f}", f3(s["mean_width"]),
             f"**{f3(s['coverage_diff'])}** ± {f3(s['coverage_diff_se'])}",
             f"{f3(s['miss_below'])} / {f3(s['miss_above'])}",
             f3(s["share_lower_bound_above_0"]),
             f"{f3(s['coverage_unbiased'])} / {f3(s['coverage_biased'])}"]
            for s in res["scenarios"]]
    erows = [[nm, "—" if e["b"] == 0 else f3(e["b"]), f3(e["r_other"]), f3(e["tie_rate"]),
              f"{f3(e['expected_accuracy'])} ({f3(e['mc_accuracy'])})",
              f"{f3(e['true_wa'])} ± {f3(e['true_wa_se'])}", f3(e["mean_estimate"]),
              f3(e["mean_width"]), f3(e["coverage"])] for nm, e in ev.items()]
    cal = res["calibration"]
    crows = [[k, f3(v["wa_unbiased"]), ", ".join(f"{b:.2f}: {w:.3f}" for b, w in zip(v["b"], v["wa"]))]
             for k, v in cal.items()]
    md = [f"# C17 — evaluator errors aimed at the top of the ranking", "",
          f"c11's simulation at the real top-two gap ({res['gap']:.3f}; true #1 {res['top1']}, "
          f"#2 {res['top2']}). {res['n_sessions']:,} real session pairs; "
          f"{res['n_leading_pair_sessions']} of them compare #1 and #2; "
          f"{res['n_sessions_with_top2']:,} involve #2. Human ties at {res['t_h']:.3f}.",
          "",
          "Each biased twin has the same tie rate and the same expected half-credit accuracy "
          "against the human as its unbiased twin (mean reversal probability over the sessions "
          "held fixed). **Top-pair**: reversal probability b on the #1-vs-#2 sessions, lowered "
          "r_o elsewhere. **Favour-#2**: in every session with #2, a latent #2 loss is reported "
          "as a #2 win with probability b; all other reversals have probability r_o. "
          "All evaluators share each simulated audit's latent outcomes and human labels.",
          "",
          f"Truth = Monte Carlo over {res['n_truth']:,} fresh audits (± = MC standard error). "
          f"Interval = c11's double bootstrap at {res['n_outer']}×{res['n_inner']} "
          f"(nominal 95%), {res['n_datasets']} datasets. Difference = unbiased − biased.", "",
          "## Coverage", "",
          C.md_table(["scenario", "b", "true WA unbiased / biased", "true Δ", "mean estimate Δ",
                      "mean width Δ", "coverage of Δ", "miss below / above",
                      "share lower bound > 0", "coverage of each WA (unbiased / biased)"], rows),
          "",
          "## Evaluators", "",
          C.md_table(["evaluator", "b", "r_o (other reversals)", "tie rate",
                      "expected accuracy (MC check)", "true WA", "mean estimate WA",
                      "mean width WA", "coverage of WA"], erows), "",
          f"## Choosing b ({N_CAL:,} audits per grid, common random numbers)", "",
          "Rule for b. Top-pair: the smallest multiple of 0.1 at which both twins' grid winner "
          "agreement is at least 0.10 below the unbiased value (one common b = 0.7; the 0.02-grid "
          "values are too noisy to pick from singly, about ±0.007 Monte Carlo error). "
          "Favour-#2 changes much faster with b, so the smallest 0.02 step with a drop of at "
          "least 0.10. The tables above use the 20,000-audit truth at the chosen b. "
          "Infeasible b (r_o < 0) are omitted.", "",
          C.md_table(["base / bias", "unbiased WA", "WA of biased twin at b"], crows), "",
          "## Not covered", "",
          "This is a session-level simulation: sessions are independent and the interval "
          "resamples sessions. It does not cover site-clustered resampling (12 sites, one "
          "holding 53.7% of sessions), where site effects would make sessions dependent "
          "and the intervals wider.", "",
          f"Worker CPU time: {res['worker_seconds']:,.0f} s."]
    (OUT / "c17.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    o, i = U.arg("--outer", U.N_OUTER, int), U.arg("--inner", U.N_INNER, int)
    OUT.mkdir(parents=True, exist_ok=True)
    if "--calibrate" in sys.argv:
        t0 = time.time()
        res = calibrate()
        (OUT / "c17_calibration.json").write_text(json.dumps(res, indent=1) + "\n")
        print(f"[c17:cal] done in {time.time() - t0:.0f}s", flush=True)
        return
    if "--summarize" in sys.argv:
        summarize(o, i)
        return
    lo, hi = U.arg("--lo", cast=int), U.arg("--hi", cast=int)
    out = run_shard(lo, hi, o, i)
    PARTS.mkdir(parents=True, exist_ok=True)
    p = PARTS / f"{lo:04d}-{hi:04d}-o{o}-i{i}.pkl"
    p.write_bytes(pickle.dumps(out))
    print(f"[c17:sim] done in {out['seconds']:.0f}s -> {p}", flush=True)


if __name__ == "__main__":
    main()
