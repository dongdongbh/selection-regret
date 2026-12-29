#!/usr/bin/env python3
"""Figure: (a) regret distribution per evaluator, matched cohort; (b) held-out
regret against the number of selection sessions, six competitive policies. Reads the archived analyses; nothing hardcoded but names.

Run:  uv run --with matplotlib --with numpy python fig_regret_aggregation.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1] / "runs/review3-2026-09-22"
OUT = Path(__file__).resolve().parent

ARMS = [
    ("roboreward_4b/video", "RoboReward-4B", "#0072B2", "o"),
    ("roboreward_8b/video", "RoboReward-8B", "#56B4E9", "o"),
    ("cosmos_reason2_8b/video", "Cosmos-Reason2", "#D55E00", "s"),
    ("qwen25vl_7b/video", "Qwen2.5-VL-7B", "#E69F00", "s"),
    ("internvl3_8b/video", "InternVL3", "#CC79A7", "s"),
    ("qwen25vl_72b/video", "Qwen2.5-VL-72B", "#009E73", "D"),
    ("llmv_qwen35_9b/video", "LLM-as-a-Verifier", "#000000", "D"),
    ("HUMAN partial_success", "human progress score", "#666666", "*"),
]
DELTAS = ["0.05", "0.10", "0.20", "0.30", "0.50"]


def main():
    c1 = json.loads((R / "c1/c1.json").read_text())["schemes"]["session"]["matched"]["arms"]
    plt.rcParams.update({"font.size": 8.5, "font.family": "serif", "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.3))

    xs = [0.0] + [float(d) for d in DELTAS]
    for key, lab, col, mk in ARMS:
        r = c1[key]
        ys = [r["p_agree"]] + [r["p_regret_le"][d] for d in DELTAS]
        a.plot(xs, ys, color=col, lw=0.9, marker=mk, ms=2.8 if mk != "*" else 5,
               ls="--" if key.startswith("HUMAN") else "-", label=lab,
               mfc="white" if key.startswith("HUMAN") else col)
    a.axvline(0.179, color="#bbbbbb", lw=0.6, zorder=0)
    a.text(0.186, 0.03, "reference #1 vs #2 gap", fontsize=7, color="#777777")
    a.set_xlim(-0.01, 0.51)
    a.set_xlabel(r"regret tolerance $\delta$ (reference log-strength)")
    a.set_ylabel(r"P(regret $\leq\delta$)")
    a.set_ylim(0, 1.03)
    a.set_title("(a) most wrong picks are near-ties", fontsize=8.5)

    import csv
    rows = [r for r in csv.DictReader(open(R.parent / "review5-2026-09-24/c19/_sens_B1000/c19_regret.csv"))
            if r["cohort"] == "six"]
    def series(sel):
        rr = sorted((int(r["m"]), float(r["mean"])) for r in rows if r["selector"] == sel)
        return [x for x, _ in rr], [y for _, y in rr]
    rnd = [r for r in rows if r["selector"] == "uniform random (expected)"][0]
    b.axhspan(float(rnd["lo"]), float(rnd["hi"]), color="#eeeeee", zorder=0)
    b.axhline(float(rnd["mean"]), color="#999999", lw=0.8, ls=":", zorder=1)
    b.text(52, float(rnd["mean"]) + 0.006, "random pick", fontsize=7, color="#777777")
    for key, lab, col, mk in ARMS:
        xs_, ys_ = series(key)
        b.plot(xs_, ys_, color=col, lw=0.9, marker=mk, ms=2.8 if mk != "*" else 5,
               ls="--" if key.startswith("HUMAN") else "-",
               mfc="white" if key.startswith("HUMAN") else col)
    xs_, ys_ = series("human preferences (same budget)")
    b.plot(xs_, ys_, color="#666666", lw=0.9, ls="-.", marker="x", ms=3, label="human preferences")
    b.set_xscale("log")
    b.set_xticks([50, 100, 200, 400, 977])
    b.set_xticklabels(["50", "100", "200", "400", "977"])
    b.minorticks_off()
    b.set_xlabel("selection sessions $m$")
    b.set_ylabel("held-out regret")
    b.set_ylim(0, 0.38)
    b.set_title("(b) held-out, six competitive policies", fontsize=8.5)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    h, l = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    h, l = h + h2, l + l2
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.13), handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"regret_aggregation.{ext}", dpi=300, bbox_inches="tight")


def find(c6, key):
    """(tau, winner agreement) under paired BT and under mean score, session target."""
    blk = c6["parts"]["session"]["arms"][key]
    bt, ms = blk["bt"], blk["mean"]
    return (bt["tau"], bt["p_top1_agree"]), (ms["tau"], ms["p_top1_agree"])


if __name__ == "__main__":
    main()
