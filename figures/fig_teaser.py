#!/usr/bin/env python3
"""Figure 1: (a) ArmnetBench, Kendall tau against the frozen cost of each
evaluator's pick, both with 95% intervals; (b) among all orderings of seven
policies, the share that put the best policy first, at each tau.

Panel (a) copies the values of Table tab:armnet (appendix.tex, section
"ArmnetBench", strict reference, frozen-choice regret with the rollout 95%
interval; tau with its 95% bootstrap interval). No aggregated ArmnetBench
result file exists in robojudge/runs/armnet-2026-11 (only per-episode scores),
so the table is the source. Panel (b) is computed here by enumerating all
5,040 orderings and is checked against Table tab:taucount.

Run:  uv run --with matplotlib --with numpy python fig_teaser.py
"""
from itertools import combinations, permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent

# Source: appendix.tex, Table tab:armnet (ArmnetBench, strict reference).
# name, tau, tau 95% CI, frozen cost (points), rollout 95% CI, pick rank, colour, marker
ARMNET = [
    ("LLM-as-a-Verifier", 0.714, (0.619, 1.000), 0.0, (0.0, 0.0), 1, "#000000", "D"),
    ("Cosmos-Reason2", 0.905, (0.524, 1.000), 0.0, (0.0, 0.0), 1, "#D55E00", "s"),
    ("RoboReward-8B", 0.683, (0.390, 0.905), 0.0, (0.0, 0.0), 1, "#56B4E9", "o"),
    ("InternVL3", 0.619, (0.333, 0.810), 0.0, (0.0, 0.0), 1, "#CC79A7", "s"),
    ("Qwen2.5-VL-72B", 0.524, (0.143, 0.683), 0.0, (0.0, 0.0), 1, "#009E73", "D"),
    ("RoboReward-4B", 0.429, (0.238, 0.714), 12.5, (6.1, 18.7), 2, "#0072B2", "o"),
    ("SigLIP2", 0.333, (0.048, 0.488), 21.0, (15.1, 26.8), 4, "#999999", "v"),
    ("Qwen2.5-VL-7B", 0.143, (-0.048, 0.429), 32.6, (26.8, 38.2), 7, "#E69F00", "s"),
]
CLIP = ("clip length", 0.333, (0.143, 0.524), 18.2, (12.1, 24.3), 3)

# Source: appendix.tex, Table tab:taucount (orderings, best first, lowest rank, at or above).
TAUCOUNT = {
    0.905: (6, 5, 2, 7), 0.810: (20, 14, 3, 27), 0.714: (49, 29, 4, 76),
    0.619: (98, 49, 5, 174), 0.524: (169, 71, 6, 343), 0.429: (259, 90, 7, 602),
    0.333: (359, 101, 7, 961),
}


def tau_counts(n=7):
    """For each Kendall tau against the true order, count orderings, orderings
    whose top policy is the true best, and the worst true rank of the top policy."""
    pairs = n * (n - 1) // 2
    out = {}
    for perm in permutations(range(n)):  # perm[k] = true rank of the policy placed k-th
        disc = sum(perm[i] > perm[j] for i, j in combinations(range(n), 2))
        tau = round((pairs - 2 * disc) / pairs, 3)
        c = out.setdefault(tau, [0, 0, 0])
        c[0] += 1
        c[1] += perm[0] == 0
        c[2] = max(c[2], perm[0] + 1)
    return out


def check_taucount(counts):
    assert sum(v[0] for v in counts.values()) == 5040
    for tau, (n_ord, n_best, low, at_above) in TAUCOUNT.items():
        got = counts[tau]
        assert (got[0], got[1], got[2]) == (n_ord, n_best, low), (tau, got)
        assert sum(v[0] for t, v in counts.items() if t >= tau) == at_above, tau


def main():
    counts = tau_counts()
    check_taucount(counts)

    plt.rcParams.update({"font.size": 8.5, "font.family": "serif", "axes.titlesize": 8.5,
                         "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig = plt.figure(figsize=(5.5, 2.35))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[2.6, 1], hspace=0.08,
                          wspace=0.38)
    a = fig.add_subplot(gs[0, 0])
    a0 = fig.add_subplot(gs[1, 0], sharex=a)
    b = fig.add_subplot(gs[:, 1])

    # (a, top) picks with a cost; (a, bottom) the five picks of the winner, cost 0.
    def label(ax, x, y, text, col, ha, bold=False):
        ax.text(x, y, text, fontsize=6.3, color="#222222" if col == "#000000" else col,
                ha=ha, va="center", fontweight="bold" if bold else None)

    for lab, t, (tlo, thi), c, (clo, chi), rank, col, mk in [r for r in ARMNET if r[3] > 0]:
        a.errorbar(t, c, xerr=[[t - tlo], [thi - t]], yerr=[[c - clo], [chi - c]], fmt=mk,
                   color=col, ms=4, elinewidth=0.8, capsize=0)
        if lab == "RoboReward-4B":
            label(a, tlo - 0.03, c, f"{lab} #{rank}", col, "right", True)
        else:
            label(a, thi + 0.03, c, f"{lab} #{rank}", col, "left")
    lab, t, (tlo, thi), c, (clo, chi), rank = CLIP
    eb = a.errorbar(t, c, xerr=[[t - tlo], [thi - t]], yerr=[[c - clo], [chi - c]], fmt="o",
                    mfc="white", mec="#444444", color="#444444", ms=4, elinewidth=0.7,
                    capsize=0)
    for bar in eb[2]:
        bar.set_linestyle((0, (2, 1)))
    label(a, tlo - 0.03, c, f"{lab} #{rank}", "#444444", "right")
    a.set_ylim(0, 41)
    a.set_yticks([10, 20, 30, 40])
    a.set_ylabel("cost of the pick\n(points, 95% CI)")
    a.tick_params(axis="x", labelbottom=False, length=0)
    a.spines["bottom"].set_visible(False)
    a.set_title(r"(a) ArmnetBench: $\tau$ and the cost of the pick", fontsize=8.5)

    winners = [r for r in ARMNET if r[3] == 0.0]
    for k, (lab, t, (tlo, thi), c, _, _, col, mk) in enumerate(winners):
        y = -k
        a0.errorbar(t, y, xerr=[[t - tlo], [thi - t]], fmt=mk, color=col, ms=3.4,
                    elinewidth=0.8, capsize=0)
        label(a0, tlo - 0.03, y, lab, col, "right", lab == "Qwen2.5-VL-72B")
    a0.set_ylim(-len(winners) + 0.4, 0.6)
    a0.set_yticks([-(len(winners) - 1) / 2])
    a0.set_yticklabels(["0"])
    a0.set_facecolor("#f4f4f4")
    a0.set_xlim(-0.75, 1.05)
    a0.set_xlabel(r"Kendall $\tau$ with the reference (95% CI)")
    for ax in (a, a0):
        ax.axvline(0, color="#bbbbbb", lw=0.5, zorder=0)

    # (b) share of orderings with the best policy first, computed above.
    taus = sorted(TAUCOUNT)
    share = [100.0 * counts[t][1] / counts[t][0] for t in taus]
    cols = ["#0072B2" if t in (0.429, 0.524) else "#bdbdbd" for t in taus]
    b.bar(range(len(taus)), share, color=cols, width=0.7)
    for i, (t, s) in enumerate(zip(taus, share)):
        b.text(i, s + 2, f"{s:.0f}%", ha="center", fontsize=6.8)
    b.set_xticks(range(len(taus)))
    b.set_xticklabels([f"{t:.3f}".lstrip("0") for t in taus], fontsize=6.8, rotation=45)
    b.set_ylim(0, 100)
    b.set_xlabel(r"Kendall $\tau$ with the true order")
    b.set_ylabel("orderings with the\nbest policy first (%)")
    b.set_title("(b) all orderings of seven policies", fontsize=8.5)

    for ax in (a, a0, b):
        ax.spines[["top", "right"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"teaser.{ext}", dpi=300, bbox_inches="tight")
    print("taucount check passed; shares:", [f"{s:.1f}" for s in share])


if __name__ == "__main__":
    main()
