"""Noise floor for the LLM-as-a-Verifier appendix arm, on one 64-episode shard.

Lock item 9 wants a measured floor beside any tau, and the campaign's own
finding is that a floor must NAME ITS AXIS: InternVL3 moved 1.6% on the torch
axis and 17.2% on the attention axis, the same judge on the same 64 episodes.

This arm has a second noise source the campaign's judges do not have.  The
released library calls the verifier at **temperature 1.0** (fine_grained_reward
.call_openai) -- sampling, not greedy -- and averages n_evaluations repeats.  So
a rerun differs even with nothing changed.  That is why three runs are compared,
not two: without the same-config replicate, sampling noise would be misread as
kernel noise.

Exact equality is the WRONG statistic here.  The score is a continuous
expectation over logprobs, so 0/64 identical is expected and meaningless -- the
same trap the campaign flagged for SigLIP2's cosine.  What is reported instead:
the correlation, the size of the differences, and the only thing that can move a
ranking, the share of induced preferences that flip.

    python scripts/llmv_noise_floor.py --base <dir> --replicate <dir> --axis <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read(d):
    rows = {}
    with open(Path(d) / "scores.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[r["episode_id"]] = r
    return rows


def pref(scores, ids):
    """The campaign's induced-preference rule, on the sessions inside a shard.

    A shard holds whole sessions only when both slots land in it; pairs whose
    partner is in another shard are skipped, which is why this is a shard-local
    diagnostic and not a ranking.
    """
    by_session = {}
    for e in ids:
        sid, slot = e.rsplit(":", 1)
        by_session.setdefault(sid, {})[slot] = scores.get(e)
    out = {}
    for sid, d in by_session.items():
        if "A" in d and "B" in d and d["A"] is not None and d["B"] is not None:
            out[sid] = ("A" if d["A"] > d["B"]
                        else "B" if d["B"] > d["A"] else "TIE")
    return out


def compare(a, b, label):
    ids = sorted(set(a) & set(b))
    pix_a = [(a[i].get("media") or {}).get("pixels_sha256") for i in ids]
    pix_b = [(b[i].get("media") or {}).get("pixels_sha256") for i in ids]
    same_pixels = sum(1 for x, y in zip(pix_a, pix_b) if x and x == y)

    both = [i for i in ids
            if a[i]["score"] is not None and b[i]["score"] is not None]
    x = np.array([a[i]["score"] for i in both])
    y = np.array([b[i]["score"] for i in both])
    d = np.abs(x - y)
    pa, pb = pref({i: a[i]["score"] for i in ids}, ids), \
        pref({i: b[i]["score"] for i in ids}, ids)
    shared = sorted(set(pa) & set(pb))
    flips = sum(1 for s in shared if pa[s] != pb[s])

    return {
        "label": label,
        "n_compared": len(both),
        "pixels_identical": same_pixels,
        "pearson_r": float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 else None,
        "mean_abs_diff": float(d.mean()),
        "median_abs_diff": float(np.median(d)),
        "max_abs_diff": float(d.max()),
        "frac_moving_gt_0.05": float((d > 0.05).mean()),
        "frac_moving_gt_0.10": float((d > 0.10).mean()),
        "exact_equal": int((x == y).sum()),
        "exact_equal_note": ("meaningless for a continuous score; reported only "
                             "so nobody quotes it as a stability figure"),
        "sessions_with_both_slots": len(shared),
        "induced_preference_flips": flips,
        "induced_preference_flip_rate":
            (flips / len(shared)) if shared else None,
        "mean_score": [float(x.mean()), float(y.mean())],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--replicate")
    ap.add_argument("--axis")
    ap.add_argument("--axis-label", default="attention backend")
    ap.add_argument("--out")
    args = ap.parse_args()

    base = read(args.base)
    out = {"base": args.base, "comparisons": []}
    if args.replicate:
        out["comparisons"].append(
            compare(base, read(args.replicate),
                    "same config, rerun (library samples at temperature 1.0)"))
    if args.axis:
        out["comparisons"].append(
            compare(base, read(args.axis), f"{args.axis_label} varied"))
    out["reading"] = (
        "The axis row is only interpretable against the replicate row.  If the "
        "two are the same size, the axis changed nothing this arm can "
        "distinguish from its own sampling noise.")
    text = json.dumps(out, indent=2, sort_keys=True)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
