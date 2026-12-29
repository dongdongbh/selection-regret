"""A7b: the simplest ensemble, a uniform average of the six judges' scores.

Run 2026-09-18 in response to the ICLR LLM feedback on the method arm, which
read the 13-parameter stacker as over-parameterised at seven policies and asked
whether a fitting-free combination would do as well.  This arm fits nothing:
each judge's video score is z-scored over all 5,106 episodes (judge scores
only, no human label), and the episode score is the equal-weight mean of the
available z-scores.  Two variants:

  uniform6   all six campaign judges, every weight +1;
  uniform5   the five judges whose campaign tau is positive (SigLIP2 dropped).
             The sign is known only from the campaign result, so this variant
             is post hoc and is labelled so wherever it is printed.

Same pipeline as every judge: induced preference within each session (higher
score wins, equal ties), Bradley-Terry, Kendall tau against the frozen human
ranking, the campaign's paired session bootstrap (10,000 draws, seed
20260802, the identical resample stream review_a7.py uses).  Decision rule,
stated before the run and identical to Deviation 3's: a gain only if the
paired interval of (ensemble tau - best single-judge tau) excludes zero AND the
top-1 flip rate does not rise above the best judge's; otherwise a null.

    OMP_NUM_THREADS=4 uv run python scripts/review_a7_uniform.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_a7 as A7  # noqa: E402
from robojudge.review import core as C  # noqa: E402

OUT = C.REPO / "runs/review/20260918/a7_uniform"
POSITIVE = [j for j in A7.JUDGES if j != "siglip2_b16"]


def main() -> None:
    t0 = time.time()
    st = C.load_sessions()
    n_sess = len(st.rows)
    X, names, _, _, ep_ids = A7.build_features(st)
    pos = {e: i for i, e in enumerate(ep_ids)}
    ia = np.array([pos[f"{s}:A"] for s in st.session_ids])
    ib = np.array([pos[f"{s}:B"] for s in st.session_ids])
    pa = np.array([C.POLICIES.index(a) for _, a, _, _ in st.rows])
    pb = np.array([C.POLICIES.index(b) for _, _, b, _ in st.rows])
    hw = np.array([A7.W[p] for _, _, _, p in st.rows])
    human_pref = np.where(hw == 1.0, 1.0, np.where(hw == 0.0, -1.0, 0.0))

    cols = {j: names.index(f"{j}.video") for j in A7.JUDGES}
    Z = np.full((X.shape[0], len(A7.JUDGES)), np.nan)
    for k, j in enumerate(A7.JUDGES):
        v = X[:, cols[j]]
        Z[:, k] = (v - np.nanmean(v)) / np.nanstd(v)

    def uniform(judges: list[str]) -> np.ndarray:
        idx = [A7.JUDGES.index(j) for j in judges]
        return np.nanmean(Z[:, idx], axis=1)  # an episode missing one judge keeps the rest

    scores = {"uniform6": uniform(A7.JUDGES), "uniform5": uniform(POSITIVE)}
    prefs = {k: A7.pref_from_scores(s, ia, ib) for k, s in scores.items()}
    for j in A7.JUDGES:
        prefs[j] = A7.pref_from_scores(X[:, cols[j]], ia, ib)
    arms = list(prefs)

    def one_draw(sel: np.ndarray) -> dict:
        h = A7.bt_from_pref(human_pref, pa, pb, sel)
        h_top = int(np.argmax(h))
        out = {"human_top1": h_top}
        for a in arms:
            th = A7.bt_from_pref(prefs[a], pa, pb, sel)
            out[f"tau::{a}"] = float(C.tau_rows(h, th)[0])
            out[f"top1::{a}"] = int(np.argmax(th))
        return out

    point = one_draw(np.arange(n_sess))
    best = max(A7.JUDGES, key=lambda j: point[f"tau::{j}"])
    print(f"[a7u] point: " + "  ".join(f"{a} {point[f'tau::{a}']:+.3f}" for a in arms)
          + f"  | best judge {best}", flush=True)

    rng = np.random.default_rng(C.SEED)
    tau = {a: np.empty(C.N_BOOTSTRAP) for a in arms}
    flip = {a: np.empty(C.N_BOOTSTRAP) for a in arms}
    for d in range(C.N_BOOTSTRAP):
        r = one_draw(rng.integers(0, n_sess, size=n_sess))
        for a in arms:
            tau[a][d] = r[f"tau::{a}"]
            flip[a][d] = float(r[f"top1::{a}"] != r["human_top1"])
        if (d + 1) % 2000 == 0:
            print(f"[a7u] draw {d + 1}/{C.N_BOOTSTRAP} ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    payload = {"decision_rule": "gain only if CI of (ensemble tau - best judge tau) "
               "excludes zero AND top-1 flip rate does not rise above the best judge's",
               "best_judge": best, "arms": {}}
    for a in ["uniform6", "uniform5"] + A7.JUDGES:
        lo, hi = C.percentile_ci(tau[a])
        d = tau[a] - tau[best]
        dlo, dhi = C.percentile_ci(d)
        fl = float(np.mean(flip[a]))
        point_flip = int(point[f"top1::{a}"] != point["human_top1"])
        verdict = ""
        if a.startswith("uniform"):
            gain = (dlo > 0 or dhi < 0) and dlo > 0 and fl <= float(np.mean(flip[best]))
            verdict = "GAIN" if gain else "NULL"
        rec = {"tau": point[f"tau::{a}"], "ci": [lo, hi],
               "delta_vs_best": float(np.median(d)) if a != best else 0.0,
               "delta_point": point[f"tau::{a}"] - point[f"tau::{best}"],
               "delta_ci": [dlo, dhi], "top1": C.POLICIES[point[f"top1::{a}"]],
               "top1_differs_point": point_flip, "p_top1_differs": fl,
               "verdict": verdict}
        payload["arms"][a] = rec
        rows.append([a, C.fmt(rec["tau"]), f"[{C.fmt(lo)}, {C.fmt(hi)}]",
                     C.fmt(rec["delta_point"]), f"[{C.fmt(dlo)}, {C.fmt(dhi)}]",
                     rec["top1"], f"{fl:.3f}", verdict])
    payload["human_top1_point"] = C.POLICIES[point["human_top1"]]
    md = ("# A7b: uniform-average ensemble (2026-09-18, post-review)\n\n"
          f"Best single judge: `{best}`. Human top-1 (point): "
          f"`{payload['human_top1_point']}`. Paired session bootstrap, "
          f"{C.N_BOOTSTRAP} draws, seed {C.SEED}.\n\n"
          + C.md_table(["scorer", "tau", "95% CI", "delta vs best (point)",
                        "95% CI of delta", "top-1", "P(top-1 differs from human)",
                        "verdict"], rows)
          + "\n\n`uniform5` drops SigLIP2 using its campaign sign: post hoc, labelled.\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "a7_uniform.md").write_text(md)
    (OUT / "a7_uniform.json").write_text(json.dumps(payload, indent=2))
    print(md)
    print(f"[a7u] done in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
