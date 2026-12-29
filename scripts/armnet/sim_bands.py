"""Null band and power for the result classes, on the real labels, before any score.

    uv run python scripts/armnet/sim_bands.py --index <index dir> --out sim_bands.json

A simulated scorer gives episode i the score y_i + N(0, sigma), y = strict label
(sigma = inf: pure noise, the null).  Each scorer is classified exactly as
analyze_armnet.classify does (parse rate 1), with 1,000 paired draws per scorer.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import analyze_armnet as A

N_SCORERS = 200
N_BOOT = 1000


def classify_fast(D, score, seed):
    full = np.arange(len(D.ids))[None, :]
    y = D.ref["strict"]
    ev_full = D.policy_means(score[full])
    ref_full = D.policy_means(y[full])
    reg_full, _, picks = A.pick_stats(ev_full, ref_full)
    regs, agrees = [], []
    for idx in D.draws(N_BOOT, seed):
        r, a, _ = A.pick_stats(D.policy_means(score[idx]), D.policy_means(y[idx]))
        regs.append(r); agrees.append(a)
    regs, agrees = np.concatenate(regs), np.concatenate(agrees)
    pick = [A.POLICIES[i] for i in np.flatnonzero(picks[0])]
    if pick == ["pi0.5"]:
        return "picks the winner" if agrees.mean() >= A.AGREE_MIN else "picks the winner, unstable"
    return "costly miss" if np.percentile(regs, 2.5) > 0 else "miss, cost not established"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    ids, lab, _ = A.load_index(args.index)
    D = A.Design(ids, lab)
    y = D.ref["strict"]
    rng = np.random.default_rng(7)
    out = {"n_scorers": N_SCORERS, "n_boot": N_BOOT, "bands": {}}
    for sigma in (None, 4.0, 2.0, 1.0, 0.5):
        classes, aucs = Counter(), []
        for k in range(N_SCORERS):
            noise = rng.normal(0, 1, len(y))
            score = noise if sigma is None else y + sigma * noise
            aucs.append(A.auroc(score, y))
            classes[classify_fast(D, score, seed=1000 + k)] += 1
        key = "null" if sigma is None else f"sigma={sigma}"
        out["bands"][key] = {"mean_auroc": float(np.mean(aucs)),
                             "class_share": {c: n / N_SCORERS for c, n in sorted(classes.items())}}
        print(key, out["bands"][key], flush=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
