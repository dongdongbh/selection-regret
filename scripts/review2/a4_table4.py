"""A4 — Table 4 with its scoring rule, its denominators and honest intervals.

    OMP_NUM_THREADS=2 uv run python scripts/review2/a4_table4.py

Table 4 of the paper prints three numbers per evaluator and captions all three
"Wilson intervals".  Only two of them are proportions.  The middle column is the
mean of a variable that takes the values 0, 0.5 and 1, so a Wilson interval is
the wrong instrument for it, and the artifact behind the table in fact used a
session bootstrap.  This recomputes every cell with a paired session bootstrap
at the campaign's own seed and draw count, prints the Wilson interval beside it
only where Wilson is valid, and writes out the scoring rule with the number of
sessions falling in each of its nine outcome cells.
"""

from __future__ import annotations

import collections
import sys
import time

import numpy as np

import _common as K
from _common import C

#: Table 4 of the paper, in its printed order
TABLE4 = {
    "RoboReward-4B":     ("full-2026-08", "roboreward_4b", "video"),
    "RoboReward-8B":     ("full-2026-08", "roboreward_8b", "video"),
    "Cosmos-Reason2-8B": ("full-2026-08", "cosmos_reason2_8b", "video"),
    "Qwen2.5-VL-7B":     ("full-2026-08", "qwen25vl_7b", "video"),
    "InternVL3-8B":      ("full-2026-08", "internvl3_8b", "video"),
    "SigLIP2-B/16":      ("full-2026-08", "siglip2_b16", "video"),
    "Qwen2.5-VL-72B":    ("appendix72b-2026-08-15", "qwen25vl_72b", "video"),
}
#: appendix arms the same section quotes, treated identically
EXTRA = {
    "InternVL3-8B, shuffled":      ("a3-2026-08-09", "internvl3_8b", "shuffled"),
    "InternVL3-8B, first frame":   ("a3-2026-08-09", "internvl3_8b", "first_frame"),
    "SigLIP2-B/16, shuffled":      ("a3-2026-08-09", "siglip2_b16", "shuffled"),
    "SigLIP2-B/16, first frame":   ("a3-2026-08-09", "siglip2_b16", "first_frame"),
}

#: the printed values, transcribed from experiments.tex tab:decisive, for the gate
PAPER = {
    "RoboReward-4B":     (0.591, 0.733, 0.844),
    "RoboReward-8B":     (0.596, 0.750, 0.870),
    "Cosmos-Reason2-8B": (0.587, 0.667, 0.749),
    "Qwen2.5-VL-7B":     (0.639, 0.706, 0.795),
    "InternVL3-8B":      (0.438, 0.650, 0.761),
    "SigLIP2-B/16":      (1.000, 0.432, 0.420),
    "Qwen2.5-VL-72B":    (0.519, 0.711, 0.845),
}

OUTCOMES = ["A", "TIE", "B"]


def boot_means(cols: dict[str, np.ndarray], n: int, n_draws: int,
               seed: int = C.SEED) -> dict[str, np.ndarray]:
    """One shared session resample stream, several statistics off each draw.

    The stream is the campaign's: a fresh ``default_rng(seed)`` and one
    ``rng.integers(0, n, n)`` per draw.  Taking every statistic off the same
    draw is what makes the intervals paired, so a difference between two columns
    can be read from them.
    """
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_draws) for k in cols}
    for d in range(n_draws):
        sel = rng.integers(0, n, size=n)
        for k, v in cols.items():
            x = v[sel]
            m = ~np.isnan(x)
            out[k][d] = x[m].mean() if m.any() else np.nan
    return out


def one_arm(ind, human_labels, n_draws: int, clusters=None) -> dict:
    hj = np.array([K.W[human_labels[s]] for s in ind.session_ids])
    jj = np.array([K.W[p] for p in ind.preference])
    n = hj.size
    credit = 1.0 - np.abs(hj - jj)
    judge_nontie = (jj != 0.5)
    both = judge_nontie & (hj != 0.5)

    # "accuracy when both commit" as a per-session value with NaN where the
    # session does not belong to that column's denominator; the bootstrap then
    # resamples the denominator too, which Wilson cannot do
    both_col = np.where(both, credit, np.nan)

    draws = boot_means({"non_tie": judge_nontie.astype(float),
                        "acc_half": credit,
                        "acc_both": both_col}, n, n_draws)

    cells = collections.Counter(zip((human_labels[s] for s in ind.session_ids),
                                    ind.preference))
    out = {
        "n_sessions": int(n),
        "cells": {f"human={h}|judge={j}": int(cells.get((h, j), 0))
                  for h in OUTCOMES for j in OUTCOMES},
        "non_tie_rate": float(judge_nontie.mean()),
        "non_tie_bootstrap_ci": list(C.percentile_ci(draws["non_tie"])),
        "non_tie_wilson_ci": list(C.wilson_ci(int(judge_nontie.sum()), n)),
        "non_tie_wilson_valid": True,
        "accuracy_ties_half": float(credit.mean()),
        "accuracy_ties_half_bootstrap_ci": list(C.percentile_ci(draws["acc_half"])),
        "accuracy_ties_half_wilson_valid": False,
        "n_both_commit": int(both.sum()),
        "accuracy_both_commit": (float(credit[both].mean()) if both.any()
                                 else float("nan")),
        "accuracy_both_commit_bootstrap_ci": list(C.percentile_ci(draws["acc_both"])),
        "accuracy_both_commit_wilson_ci": (
            list(C.wilson_ci(float(credit[both].sum()), int(both.sum())))
            if both.any() else [float("nan"), float("nan")]),
        "accuracy_both_commit_wilson_valid": True,
        "credit_values_seen": sorted(set(np.round(credit, 6).tolist())),
        "credit_values_seen_both_commit": sorted(
            set(np.round(credit[both], 6).tolist())) if both.any() else [],
    }
    if clusters is not None:
        sub = {s: clusters[s] for s in ind.session_ids}
        out["non_tie_rater_ci"] = list(
            K.cluster_mean_ci(judge_nontie.astype(float), ind.session_ids, sub))
        out["accuracy_ties_half_rater_ci"] = list(
            K.cluster_mean_ci(credit, ind.session_ids, sub))
        out["accuracy_both_commit_rater_ci"] = list(
            K.cluster_mean_ci(credit[both], [s for s, b in
                                             zip(ind.session_ids, both) if b], sub))
    return out


def main() -> None:
    t0 = time.time()
    n_draws = (int(sys.argv[sys.argv.index("--draws") + 1])
               if "--draws" in sys.argv else C.N_BOOTSTRAP)
    st = C.load_sessions()
    labels = K.human_labels(st)
    rater = K.unit_maps(st)["rater"]

    res = {}
    for name, (tag, judge, arm) in {**TABLE4, **EXTRA}.items():
        scores, _ = C.arm_scores(tag, judge, arm)
        res[name] = one_arm(C.arm_preferences(scores, st), labels, n_draws, rater)
        print(f"[a4] {name} ({time.time() - t0:.0f}s)", flush=True)

    human_counts = collections.Counter(labels[s] for s in st.session_ids)
    write(res, human_counts, len(st.rows), n_draws)
    print(f"[a4] done in {time.time() - t0:.0f}s")


def write(res: dict, human_counts, n_sessions: int, n_draws: int) -> None:
    def block(names):
        rows = []
        for name in names:
            r = res[name]
            rows.append([
                name, r["n_sessions"],
                f"{r['non_tie_rate']:.3f} {K.rate_ci(*r['non_tie_bootstrap_ci'])}",
                K.rate_ci(*r["non_tie_wilson_ci"]),
                f"{r['accuracy_ties_half']:.3f} "
                f"{K.rate_ci(*r['accuracy_ties_half_bootstrap_ci'])}",
                "**not valid**",
                r["n_both_commit"],
                f"{r['accuracy_both_commit']:.3f} "
                f"{K.rate_ci(*r['accuracy_both_commit_bootstrap_ci'])}",
                K.rate_ci(*r["accuracy_both_commit_wilson_ci"])])
        return C.md_table(
            ["evaluator", "n sessions (denominator 1)",
             "non-tie rate [95% paired bootstrap]", "Wilson, valid",
             "accuracy half-credit [95% paired bootstrap]", "Wilson",
             "n both commit (denominator 2)",
             "accuracy both commit [95% paired bootstrap]", "Wilson, valid"], rows)

    gate_rows, gate_ok = [], True
    for name, (nt, ah, ab) in PAPER.items():
        r = res[name]
        hit = (abs(round(r["non_tie_rate"], 3) - nt) < 5e-4
               and abs(round(r["accuracy_ties_half"], 3) - ah) < 5e-4
               and abs(round(r["accuracy_both_commit"], 3) - ab) < 5e-4)
        gate_ok = gate_ok and hit
        gate_rows.append([name, f"{nt:.3f} / {ah:.3f} / {ab:.3f}",
                          f"{r['non_tie_rate']:.3f} / {r['accuracy_ties_half']:.3f} / "
                          f"{r['accuracy_both_commit']:.3f}",
                          "MATCH" if hit else "**MISMATCH**"])

    cell_rows = []
    for name in TABLE4:
        r = res[name]
        cell_rows.append([name] + [r["cells"][f"human={h}|judge={j}"]
                                   for h in OUTCOMES for j in OUTCOMES]
                         + [r["n_sessions"]])

    rater_rows = []
    for name in TABLE4:
        r = res[name]
        rater_rows.append([
            name,
            f"{r['non_tie_rate']:.3f} {K.rate_ci(*r['non_tie_rater_ci'])}",
            f"{r['accuracy_ties_half']:.3f} {K.rate_ci(*r['accuracy_ties_half_rater_ci'])}",
            f"{r['accuracy_both_commit']:.3f} "
            f"{K.rate_ci(*r['accuracy_both_commit_rater_ci'])}"])

    sig = res["SigLIP2-B/16"]
    rr4 = res["RoboReward-4B"]

    md = [
        "# A4 — Table 4: the scoring rule, the denominators, and which interval is "
        "legitimate", "",
        "**Answer first.** Of Table 4's three columns, **two carry a valid Wilson "
        "interval and one does not**. The non-tie rate and the both-commit accuracy "
        "are proportions of 0/1 outcomes over a stated denominator, so Wilson applies. "
        "The half-credit accuracy is the mean of a variable that takes three values "
        "(0, 0.5, 1), which is not a proportion, so a Wilson interval has no basis "
        "there. Every cell below is recomputed with a paired session bootstrap, "
        f"{n_draws:,} draws, seed 20260802 — the campaign's own stream — and the Wilson "
        "interval is printed beside it only where it is valid.", "",
        "**The caption is wrong as printed.** Table 4 says \"Wilson intervals in "
        "brackets\" for all three columns. The middle column's published bracket was "
        "in fact a 2,000-draw session bootstrap "
        "(`runs/review/20260901/a5/`), not a Wilson interval. The numbers are right; "
        "the caption describes them wrongly and must be corrected.", "",
        "## Gate — the published point estimates, recomputed", "",
        C.md_table(["evaluator", "paper (non-tie / half-credit / both-commit)",
                    "recomputed", "verdict"], gate_rows), "",
        f"**Gate: {'PASS' if gate_ok else 'FAIL'}.** "
        + ("Every published point estimate comes back identical to three decimals, so "
           "what changes below is the interval and the documentation, never the number."
           if gate_ok else "At least one point estimate differs; see the table."), "",
        "## The scoring rule, written out", "",
        "Each session gives the human's own label and the evaluator's induced "
        "preference, each one of A, TIE or B. Write `w(A) = 1`, `w(TIE) = 0.5`, "
        "`w(B) = 0`. The session's credit is", "",
        "    credit = 1 - |w(human) - w(evaluator)|", "",
        "which is the pairwise reading of the same tie rule the Bradley-Terry layer "
        "uses (a tie is half a win to each side). In full, for every one of the nine "
        "outcome pairs:", "",
        C.md_table(["human \\ evaluator"] + OUTCOMES,
                   [[h] + [f"{1.0 - abs(K.W[h] - K.W[j]):.1f}" for j in OUTCOMES]
                    for h in OUTCOMES]), "",
        "So a matching call scores 1, a call against a tie (either way round) scores "
        "0.5, and the opposite call scores 0. There is no other outcome: the credit "
        "variable takes exactly the values "
        + ", ".join(f"{v:g}" for v in rr4["credit_values_seen"]) + ".", "",
        "**The three columns and their denominators.**", "",
        "* **non-tie rate** — how many sessions the evaluator called at all, over "
        "*all* sessions it scored (denominator 1). A 0/1 outcome over a fixed "
        "denominator: **Wilson is valid.**", "",
        "* **accuracy, half credit** — the mean of `credit` over *all* sessions it "
        "scored (denominator 1). Values 0, 0.5 and 1: **Wilson is not valid.** Its "
        "interval must come from a bootstrap.", "",
        "* **accuracy, both commit** — the mean of `credit` over the sessions where "
        "*neither* side said TIE (denominator 2). On that subset credit can only be 0 "
        "or 1, so **Wilson is valid conditional on the subset**. It is still the "
        "narrower statement: Wilson treats the subset as fixed, while the bootstrap "
        "also carries the uncertainty in which sessions land in it. Both are printed.", "",
        f"The human side of denominator 1: {human_counts['A']} sessions labelled A, "
        f"{human_counts['B']} B and {human_counts['TIE']} TIE, out of {n_sessions} — "
        f"{(human_counts['A'] + human_counts['B']) / n_sessions:.1%} directional.", "",
        "## How many sessions fall in each outcome cell", "",
        C.md_table(["evaluator"] + [f"H={h}, E={j}" for h in OUTCOMES for j in OUTCOMES]
                   + ["total"], cell_rows), "",
        "These nine counts are the whole of Table 4: every number in it is a ratio of "
        "sums of these cells. Denominator 1 is the row total; denominator 2 is the "
        "four corner cells (`H=A,E=A`, `H=A,E=B`, `H=B,E=A`, `H=B,E=B`).", "",
        "## Table 4, recomputed", "",
        block(list(TABLE4)), "",
        "The appendix arms the same section quotes, treated identically:", "",
        block(list(EXTRA)), "",
        "## The same table under a rater-clustered bootstrap", "",
        "Not requested, and reported because A3 shows it changes the reading: "
        "sessions are not independent, and one rater supplies 53.7% of them.", "",
        C.md_table(["evaluator", "non-tie rate [95% rater bootstrap]",
                    "accuracy half-credit [95% rater bootstrap]",
                    "accuracy both commit [95% rater bootstrap]"], rater_rows), "",
        "## One cell where the bootstrap is the wrong tool and Wilson is the right one", "",
        "SigLIP2's score is a continuous cosine, so it never ties: its non-tie rate is "
        f"{sig['non_tie_rate']:.3f} on all {sig['n_sessions']} sessions. The statistic "
        "is constant, so every bootstrap draw returns the same value and the "
        "percentile interval collapses to "
        f"{K.rate_ci(*sig['non_tie_bootstrap_ci'])}, which claims certainty the data "
        f"do not support. Wilson gives {K.rate_ci(*sig['non_tie_wilson_ci'])}, which "
        "is the honest statement for a proportion at the boundary. **The rule is "
        "therefore not \"bootstrap everywhere\": it is Wilson for a proportion over a "
        "stated denominator, bootstrap for the fractional-credit mean, and Wilson "
        "again wherever the proportion sits at 0 or 1.**", "",
        "## Two readings the corrected table supports", "",
        f"**SigLIP2 is below chance and the interval says so.** Half-credit accuracy "
        f"{sig['accuracy_ties_half']:.3f} "
        f"{K.rate_ci(*sig['accuracy_ties_half_bootstrap_ci'])} on all "
        f"{sig['n_sessions']} sessions, and {sig['accuracy_both_commit']:.3f} "
        f"{K.rate_ci(*sig['accuracy_both_commit_bootstrap_ci'])} where both sides "
        "commit. Both are below 0.5 with intervals that exclude it.", "",
        "**A high accuracy beside a low non-tie rate is not skill.** An evaluator that "
        "never commits collects 0.5 on every human tie, and 14.5% of sessions are "
        "human ties, so a mute evaluator would score about 0.5 on the middle column "
        "without looking at anything. The middle column must always be read with the "
        "first, which is why both denominators are printed here.",
    ]

    C.write_outputs("a4", markdown="\n".join(md),
                    payload={"arms": res, "gate_pass": bool(gate_ok),
                             "paper_values": PAPER,
                             "human_label_counts": dict(human_counts),
                             "wilson_valid": {
                                 "non_tie_rate": True,
                                 "accuracy_ties_half": False,
                                 "accuracy_both_commit": True}},
                    inputs=[C.SESSIONS_PARQUET],
                    config={"credit_rule": "1 - |w(human) - w(evaluator)|, "
                                           "w = 1 / 0.5 / 0 for A / TIE / B",
                            "n_bootstrap": n_draws,
                            "interval": "paired session bootstrap for every cell; "
                                        "Wilson printed only where the outcome is "
                                        "Bernoulli over a stated denominator"},
                    row_counts={"arms": len(res)})
    print(f"[a4] gate={'PASS' if gate_ok else 'FAIL'}")


if __name__ == "__main__":
    main()
