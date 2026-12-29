"""ArmnetBench v3 analyses B1, B2, B4, B5 (analysis_rules_v3.md).

Imports analyze_armnet.py unchanged.  Writes readout_armnet_v3.json.

  B1  frozen-choice regret: the full-data pick k is held fixed and only the
      reference is resampled, R = 100 (max_i p_i^b - p_k^b)
  B2  session overdispersion phi from the (task, policy) cells recorded in several
      sessions, and the frozen interval with each policy's resampled deviation
      scaled by sqrt(max(1, phi_hi))
  B4  the same with the 120 label-ambiguous rollouts dropped (B4a) or the three
      tasks that hold them dropped for every policy (B4b)
  B5  reference-winner counts over draws (sole wins, ties)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2

import analyze_armnet as A

#: the four cells whose kept rollouts depend on a label-identical choice (rules Sec. 4)
AMBIGUOUS_CELLS = (("cable_clip", "act"), ("eye_drops_to_shelf", "act"),
                   ("cable_clip", "molmoact2"), ("block_stack", "smolvla"))
AMBIGUOUS_TASKS = ("block_stack", "cable_clip", "eye_drops_to_shelf")


def source(eid: str) -> str:
    return eid.split("/")[3]


def overdispersion(D: A.Design, ref: str) -> dict:
    """Pearson X2 of success counts across sessions, within multi-session cells."""
    y = D.ref[ref]
    by_cell = defaultdict(lambda: defaultdict(list))
    for i, eid in enumerate(D.ids):
        by_cell[(D.task[i], D.policy[i])][source(eid)].append(y[i])
    x2 = df = 0.0
    n_multi = n_used = 0
    for sessions in by_cell.values():
        if len(sessions) < 2:
            continue
        n_multi += 1
        k = np.array([sum(v) for v in sessions.values()])
        n = np.array([len(v) for v in sessions.values()])
        p = k.sum() / n.sum()
        if p in (0.0, 1.0):
            continue
        n_used += 1
        x2 += float(((k - n * p) ** 2 / (n * p * (1 - p))).sum())
        df += len(sessions) - 1
    return {"cells_multi_session": n_multi, "cells_used": n_used, "x2": x2, "df": df,
            "phi_hat": x2 / df, "phi_hi": x2 / chi2.ppf(0.05, df),
            "p_overdispersion": float(chi2.sf(x2, df))}


def reference_draws(D: A.Design, n_boot: int, seed: int) -> dict:
    full = np.arange(len(D.ids))[None, :]
    out = {}
    for k, y in D.ref.items():
        draws = np.concatenate([D.policy_means(y[idx]) for idx in D.draws(n_boot, seed)])
        out[k] = {"full": D.policy_means(y[full])[0], "draws": draws}
    return out


def inflate(r: dict, phi: float) -> np.ndarray:
    return r["full"] + np.sqrt(phi) * (r["draws"] - r["full"])


def frozen(pickset: np.ndarray, full: np.ndarray, draws: np.ndarray) -> dict:
    """R_fixed over draws for a fixed pick set (equal weight over ties)."""
    w = pickset / pickset.sum()
    reg = 100.0 * (draws.max(axis=1) - draws @ w)
    return {"regret_points": float(100.0 * (full.max() - full @ w)),
            "ci95": [float(np.percentile(reg, 2.5)), float(np.percentile(reg, 97.5))],
            "median": float(np.median(reg)), "share_draws_regret_zero": float((reg <= 1e-9).mean())}


def winner_counts(draws: np.ndarray) -> dict:
    win = np.isclose(draws, draws.max(axis=1, keepdims=True), rtol=0.0, atol=1e-12)
    sole = win.sum(axis=1) == 1
    out = {"n_draws": int(len(draws)),
           "sole_winner": {p: int((sole & win[:, i]).sum()) for i, p in enumerate(A.POLICIES)},
           "ties": dict(Counter("+".join(A.POLICIES[i] for i in np.flatnonzero(w))
                                 for w in win[~sole]))}
    return out


def v3_label(is_winner: bool, lo_rollout: float, lo_inflated: float) -> str:
    if is_winner:
        return "picks the winner"
    if lo_rollout > 0 and lo_inflated > 0:
        return "costly pick, cost established"
    if lo_rollout > 0:
        return "costly pick, established under rollout bootstrap only"
    return "pick cost not established"


def decision_block(D: A.Design, scorers: dict, n_boot: int, seed: int, phi: dict) -> dict:
    """Picks, frozen regret (rollout and inflated) and v3 labels for every scorer."""
    R = reference_draws(D, n_boot, seed)
    full_idx = np.arange(len(D.ids))[None, :]
    block = {"reference_rate_pct": {k: dict(zip(A.POLICIES, map(float, 100 * r["full"])))
                                    for k, r in R.items()},
             "winner_counts": {k: winner_counts(r["draws"]) for k, r in R.items()},
             "winner_counts_inflated": {k: winner_counts(inflate(r, phi[k])) for k, r in R.items()},
             "scorers": {}}
    for name, score in scorers.items():
        ev = D.policy_means(score[full_idx])[0]
        ev = np.where(np.isnan(ev), -np.inf, ev)
        pickset = np.isclose(ev, ev.max(), rtol=0.0, atol=1e-12).astype(float)
        row = {"pick": [A.POLICIES[i] for i in np.flatnonzero(pickset)]}
        for k, r in R.items():
            winners = np.isclose(r["full"], r["full"].max(), rtol=0.0, atol=1e-12)
            is_winner = pickset.sum() == 1 and bool(winners[np.argmax(pickset)]) and winners.sum() == 1
            fr = frozen(pickset, r["full"], r["draws"])
            fi = frozen(pickset, r["full"], inflate(r, phi[k]))
            row[k] = {"frozen": fr, "frozen_inflated": fi,
                      "label_v3": v3_label(is_winner, fr["ci95"][0], fi["ci95"][0])}
        block["scorers"][name] = row
    return block


def subset(D: A.Design, ids, lab, scorers, keep):
    keep_ids = [e for e, r in zip(ids, lab) if keep(r)]
    keep_lab = [r for r in lab if keep(r)]
    Ds = A.Design(keep_ids, keep_lab)
    pos = np.array([D.pos[e] for e in keep_ids])
    return Ds, {n: s[pos] for n, s in scorers.items()}, len(ids) - len(keep_ids)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--tag", default="armnet-v01")
    ap.add_argument("--durations", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-boot", type=int, default=A.N_BOOT)
    ap.add_argument("--seed", type=int, default=A.SEED)
    ap.add_argument("--phi", type=float, default=None, help="test only: override phi")
    args = ap.parse_args(argv)

    from robojudge.judge import spec as specmod
    revision = {j.id: j.revision for j in specmod.load_roster().judges}
    ids, lab, shards = A.load_index(args.index)
    D = A.Design(ids, lab)
    assert len(ids) == 2518, len(ids)

    scorers = {}
    for judge in A.EVALUATORS:
        vec, stats = A.collect(args.runs, args.tag, judge, "video", D, revision.get(judge))
        assert stats["shards_complete"] == shards["n_shards"], (judge, stats)
        scorers[judge] = vec
    for judge, arm in A.CONFOUNDS:
        vec, stats = A.collect(args.runs, args.tag, judge, arm, D, revision.get(judge))
        assert stats["shards_complete"] == shards["n_shards"], (judge, arm, stats)
        scorers[f"{judge}/{arm}"] = vec
    dur = json.loads(args.durations.read_text())
    d = np.array([dur[e] for e in ids], float)
    scorers["duration_shorter_preferred"] = -d
    scorers["duration_longer_preferred"] = d

    od = {k: overdispersion(D, k) for k in D.ref}
    phi = {k: (args.phi if args.phi is not None else max(1.0, v["phi_hi"])) for k, v in od.items()}
    out = {"rules": "analysis_rules_v3.md", "index_digest": shards["index_digest"],
           "n_boot": args.n_boot, "seed": args.seed, "overdispersion": od, "phi_used": phi,
           "main": decision_block(D, scorers, args.n_boot, args.seed, phi)}

    amb = set(AMBIGUOUS_CELLS)
    for name, keep in (("B4a_drop_120_ambiguous",
                        lambda r: (r["task"], r["policy"]) not in amb),
                       ("B4b_drop_3_tasks",
                        lambda r: r["task"] not in AMBIGUOUS_TASKS)):
        Ds, sc, dropped = subset(D, ids, lab, scorers, keep)
        blk = decision_block(Ds, sc, args.n_boot, args.seed, phi)
        blk["rollouts_dropped"] = dropped
        blk["picks_changed"] = {n: [out["main"]["scorers"][n]["pick"], r["pick"]]
                                for n, r in blk["scorers"].items()
                                if r["pick"] != out["main"]["scorers"][n]["pick"]}
        out[name] = blk

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "readout_armnet_v3.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out / 'readout_armnet_v3.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
