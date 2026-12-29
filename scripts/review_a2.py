"""A2a-b — measured per-episode perturbation, propagated to the leaderboard.

    OMP_NUM_THREADS=4 uv run python scripts/review_a2.py

Episode-level score churn is not a bound on Kendall's tau. This computes what
the churn actually does to the ranking.

**A2a.** From the paired 64-episode shards (two numerically equivalent
configurations of the same judge, same checkpoint, same pixels) estimate the
per-episode perturbation: P(the score changes) and the empirical distribution
of the new score given the old one, with *unparseable* as a state of its own so
moves to and from it are carried, not dropped.

**A2b.** Apply that perturbation to the judge's full 5,106-episode scores
10,000 times, re-derive the induced preferences, refit Bradley-Terry, and
report the distribution of dtau, of the top-1, and of the share of sessions
whose induced winner flips.

The measured full-set rerun on the GPU is the counterpart to this estimate.
No judge is run here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from robojudge import ranking as rankmod
from robojudge.review import core as C

N_REPLICATES = 10_000
STATES = [1.0, 2.0, 3.0, 4.0, 5.0, None]   # None = unparseable
NA = len(STATES) - 1                        # index of the unparseable state

# label -> (baseline run, perturbed run, judge, is the score continuous?)
AXES: dict[str, tuple[tuple[str, str], tuple[str, str], str, bool]] = {
    "cosmos_reason2_8b / torch 2.11 vs 2.9.1":
        (("noisefloor-t211", "cosmos_reason2_8b"), ("noisefloor-t291", "cosmos_reason2_8b"),
         "cosmos_reason2_8b", False),
    "qwen25vl_7b / torch 2.11 vs 2.9.1":
        (("noisefloor-t211", "qwen25vl_7b"), ("noisefloor-t291", "qwen25vl_7b"),
         "qwen25vl_7b", False),
    "internvl3_8b / torch 2.11 vs 2.9.1":
        (("noisefloor-t211", "internvl3_8b"), ("noisefloor-t291", "internvl3_8b"),
         "internvl3_8b", False),
    "roboreward_4b / torch 2.11 vs 2.9.1":
        (("noisefloor-t211", "roboreward_4b"), ("noisefloor-t291", "roboreward_4b"),
         "roboreward_4b", False),
    "roboreward_8b / torch 2.11 vs 2.9.1":
        (("noisefloor-t211", "roboreward_8b"), ("noisefloor-t291", "roboreward_8b"),
         "roboreward_8b", False),
    "siglip2_b16 / torch 2.11 vs 2.9.1":
        (("noisefloor-t211", "siglip2_b16"), ("noisefloor-t291", "siglip2_b16"),
         "siglip2_b16", True),
    "internvl3_8b / attention sdpa vs eager":
        (("ivlcmp64-2026-08-09", "internvl3_8b"),
         ("ivlcmp64-2026-08-09", "internvl3_8b_eager"), "internvl3_8b", False),
}


def shard_scores(tag: str, sub: str, arm: str = "video") -> dict[str, float | None]:
    base = C.REPO / "runs/judge" / tag / sub / arm
    out: dict[str, float | None] = {}
    for shard in sorted(base.glob("shard-*")):
        if not (shard / "manifest.json").is_file():
            continue
        with open(shard / "scores.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    out[row["episode_id"]] = row.get("score")
    return out


def state_of(v: float | None) -> int:
    if v is None:
        return NA
    i = int(round(v))
    return i - 1 if 1 <= i <= 5 else NA


def transition_matrix(base: dict, pert: dict) -> tuple[np.ndarray, np.ndarray]:
    """Counts ``[old_state, new_state]`` over the shard's paired episodes."""
    keys = sorted(set(base) & set(pert))
    counts = np.zeros((len(STATES), len(STATES)), dtype=np.int64)
    for k in keys:
        counts[state_of(base[k]), state_of(pert[k])] += 1
    rowsum = counts.sum(axis=1, keepdims=True)
    probs = np.where(rowsum > 0, counts / np.maximum(rowsum, 1), 0.0)
    # an old state the shard never showed is left alone rather than invented
    for s in range(len(STATES)):
        if rowsum[s, 0] == 0:
            probs[s] = 0.0
            probs[s, s] = 1.0
    return counts, probs


def main() -> None:
    st = C.load_sessions()
    human = st.human()
    h_cmp = rankmod.build_comparisons(
        [a for _, a, _, _ in st.rows], [b for _, _, b, _ in st.rows],
        [p for _, _, _, p in st.rows], C.POLICIES)
    h_theta = rankmod.bt_log_strengths(rankmod.win_matrix(h_cmp))

    a_idx_pol = np.array([C.POLICIES.index(a) for _, a, _, _ in st.rows])
    b_idx_pol = np.array([C.POLICIES.index(b) for _, _, b, _ in st.rows])
    sids = st.session_ids

    a2a_rows, a2b_rows, payload = [], [], {}
    for label, (base_ref, pert_ref, judge, continuous) in AXES.items():
        base = shard_scores(*base_ref)
        pert = shard_scores(*pert_ref)
        keys = sorted(set(base) & set(pert))
        n_shard = len(keys)

        full, _ = C.arm_scores("full-2026-08", judge, "video")
        ep_ids = [f"{s}:{slot}" for s in sids for slot in ("A", "B")]
        pos = {e: i for i, e in enumerate(ep_ids)}
        obs = np.array([full.get(e) if full.get(e) is not None else np.nan
                        for e in ep_ids], dtype=np.float64)
        ia = np.array([pos[f"{s}:A"] for s in sids])
        ib = np.array([pos[f"{s}:B"] for s in sids])

        if continuous:
            deltas = np.array([pert[k] - base[k] for k in keys], dtype=np.float64)
            p_change = float(np.mean(np.abs(deltas) > 0))
            counts, probs = None, None
            a2a_rows.append([label, n_shard, f"{p_change:.1%}",
                             f"max absolute delta = {np.abs(deltas).max():.2e}",
                             "continuous score: the change flag is meaningless, the "
                             "magnitude is the statistic"])
        else:
            counts, probs = transition_matrix(base, pert)
            p_change = float(1.0 - np.trace(counts) / max(counts.sum(), 1))
            to_na = int(counts[:NA, NA].sum())
            from_na = int(counts[NA, :NA].sum())
            unseen = [STATES[s] for s in range(len(STATES)) if counts[s].sum() == 0]
            a2a_rows.append([label, n_shard, f"{p_change:.1%}",
                             f"to unparseable {to_na}, from unparseable {from_na}",
                             ("old states never seen in the shard, left unchanged: "
                              + ", ".join("unparseable" if u is None else f"{u:.0f}"
                                          for u in unseen)) if unseen else "all old states observed"])
            deltas = None

        rng = np.random.default_rng(C.SEED)
        obs_state = np.array([state_of(None if np.isnan(v) else v) for v in obs])
        cum = np.cumsum(probs, axis=1) if probs is not None else None

        base_pref = _pref(obs, ia, ib)
        tau0 = float(C.tau_rows(h_theta, _fit(obs, ia, ib, a_idx_pol, b_idx_pol))[0])
        taus = np.empty(N_REPLICATES)
        tops = np.empty(N_REPLICATES, dtype=np.int64)
        flips = np.empty(N_REPLICATES)
        for r in range(N_REPLICATES):
            if continuous:
                new = obs + rng.choice(deltas, size=obs.size, replace=True)
            else:
                u = rng.random(obs.size)
                idx = (u[:, None] > cum[obs_state]).sum(axis=1).clip(0, len(STATES) - 1)
                new = np.where(idx == NA, np.nan, idx + 1.0)
            theta = _fit(new, ia, ib, a_idx_pol, b_idx_pol)
            taus[r] = C.tau_rows(h_theta, theta)[0]
            tops[r] = int(np.argmax(theta))
            p = _pref(new, ia, ib)
            both = ~np.isnan(p) & ~np.isnan(base_pref)
            flips[r] = float((p[both] != base_pref[both]).mean()) if both.any() else np.nan

        d = taus - tau0
        lo, hi = C.percentile_ci(d)
        tlo, thi = C.percentile_ci(taus)
        obs_top = int(np.argmax(_fit(obs, ia, ib, a_idx_pol, b_idx_pol)))
        p_top_change = float((tops != obs_top).mean())
        flo, fhi = C.percentile_ci(flips)
        a2b_rows.append([label, C.fmt(tau0), C.fmt(float(np.median(taus))),
                         f"[{C.fmt(tlo)}, {C.fmt(thi)}]",
                         C.fmt(float(np.median(d))), f"[{C.fmt(lo)}, {C.fmt(hi)}]",
                         f"{p_top_change:.3f}",
                         f"{np.median(flips):.3f} [{flo:.3f}, {fhi:.3f}]"])
        payload[label] = {
            "n_shard_episodes": n_shard, "p_episode_score_changes": p_change,
            "transition_counts": None if counts is None else counts.tolist(),
            "transition_probs": None if probs is None else probs.tolist(),
            "states": ["1", "2", "3", "4", "5", "unparseable"],
            "delta_summary": None if deltas is None else
                {"max_abs": float(np.abs(deltas).max()),
                 "mean_abs": float(np.abs(deltas).mean())},
            "tau_observed": tau0, "tau_median": float(np.median(taus)),
            "tau_ci": [tlo, thi],
            "dtau_median": float(np.median(d)), "dtau_ci": [lo, hi],
            "p_top1_changes": p_top_change,
            "observed_top1": C.POLICIES[obs_top],
            "session_winner_flip_rate_median": float(np.median(flips)),
            "session_winner_flip_rate_ci": [flo, fhi],
            "n_replicates": N_REPLICATES,
        }
        print(f"[a2] {label}: dtau median {np.median(d):+.3f} "
              f"[{lo:+.3f},{hi:+.3f}]  P(top-1 changes) {p_top_change:.3f}", flush=True)

    md = ["# A2a-b — measured perturbation, propagated to the leaderboard", "",
          "## A2a — the per-episode perturbation, measured", "",
          "Each row is one pair of numerically equivalent configurations run on the same "
          "64-episode shard: same checkpoint at the same pinned revision, same prompt, "
          "same decoded pixels, greedy decoding. Only the named thing differs.", "",
          C.md_table(["judge / axis", "paired episodes", "P(score changes)",
                      "moves involving unparseable", "note"], a2a_rows), "",
          "## A2b — the same perturbation applied to all 5,106 episodes", "",
          f"Every episode's score is redrawn from the measured distribution of "
          f"(new score | old score), {N_REPLICATES:,} times, seed {C.SEED}. Each "
          "replicate re-derives the induced preferences, refits Bradley-Terry and "
          "recomputes Kendall's tau against the frozen human ranking.", "",
          C.md_table(["judge / axis", "observed tau", "median tau", "95% interval of tau",
                      "median dtau", "95% interval of dtau", "P(top-1 changes)",
                      "share of sessions whose winner flips"], a2b_rows), "",
          "**Unparseable is a state, not a gap.** An episode drawn into the unparseable "
          "state loses its score, and the induced-preference rule then drops that "
          "session, exactly as it does in the campaign. An episode drawn out of it gains "
          "one. This is the only way the measured to-and-from-unparseable flow (Cosmos: "
          "51 of 64 parsed on one side, 52 on the other) reaches the leaderboard.", "",
          "**The model is directional, not symmetric noise.** It answers \"what would "
          "this judge's leaderboard have been had the other, equally valid "
          "configuration run?\", so a median dtau away from zero is a real level shift "
          "between the two configurations (Cosmos's mean score moves 2.647 -> 2.808), "
          "not a bug. Read the interval, not the sign of the median.", "",
          "**What this replaces.** The paper must not state an episode-churn percentage "
          "as a bound on tau. The number to state is the propagated dtau interval above, "
          "beside the measured rerun on the GPU.", "",
          "**Limits, stated plainly.** The transition distribution is estimated from 64 "
          "paired episodes, so a row of it conditioned on a rare old score rests on very "
          "few observations, and an old score the shard never showed is left unchanged. "
          "The model also treats episodes as perturbing independently, which a shared "
          "kernel change does not guarantee. Both push the interval narrower than the "
          "truth, so read it as a floor on the propagated uncertainty."]
    C.write_outputs("a2", markdown="\n".join(md), payload=payload,
                    inputs=[C.SESSIONS_PARQUET],
                    config={"n_replicates": N_REPLICATES,
                            "states": ["1", "2", "3", "4", "5", "unparseable"],
                            "axes": {k: [list(v[0]), list(v[1]), v[2], v[3]]
                                     for k, v in AXES.items()}},
                    row_counts={"axes": len(a2a_rows)})
    print("[a2] done")


def _pref(scores: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """+1 / -1 / 0 per session, NaN where either side has no score."""
    sa, sb = scores[ia], scores[ib]
    out = np.sign(sa - sb)
    out[np.isnan(sa) | np.isnan(sb)] = np.nan
    return out


def _fit(scores: np.ndarray, ia: np.ndarray, ib: np.ndarray,
         pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
    p = _pref(scores, ia, ib)
    ok = ~np.isnan(p)
    k = C.N_POLICIES
    wa = np.where(p[ok] > 0, 1.0, np.where(p[ok] < 0, 0.0, 0.5))
    flat = np.bincount(pa[ok] * k + pb[ok], weights=wa, minlength=k * k)
    flat += np.bincount(pb[ok] * k + pa[ok], weights=1.0 - wa, minlength=k * k)
    return rankmod.bt_log_strengths(flat.reshape(k, k))


if __name__ == "__main__":
    main()
