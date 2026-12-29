#!/usr/bin/env python3
"""Figure: rank agreement does not determine selection, and selection depends
on the reference population. Reads the archived selection analysis; nothing is
hardcoded except display names.

Run:  uv run --with matplotlib --with numpy python fig_selection.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path(__file__).resolve().parents[1] / "runs/review3-2026-09-22/c1/c1.json"
OUT = Path(__file__).resolve().parent

ARMS = [  # key, label, colour, marker
    ("roboreward_4b/video", "RoboReward-4B", "#0072B2", "o"),
    ("roboreward_8b/video", "RoboReward-8B", "#56B4E9", "o"),
    ("cosmos_reason2_8b/video", "Cosmos-Reason2", "#D55E00", "s"),
    ("qwen25vl_7b/video", "Qwen2.5-VL-7B", "#E69F00", "s"),
    ("internvl3_8b/video", "InternVL3", "#CC79A7", "s"),
    ("siglip2_b16/video", "SigLIP2", "#999999", "v"),
    ("qwen25vl_72b/video", "Qwen2.5-VL-72B", "#009E73", "D"),
    ("llmv_qwen35_9b/video", "LLM-as-a-Verifier", "#000000", "D"),
    ("HUMAN partial_success", "human progress score", "#666666", "*"),
]
POLICY_NAMES = {  # RoboArena code name -> display name used in the paper (Section 3.1)
    "pi0_fast_droid": r"$\pi_0$-FAST", "pi0_droid": r"$\pi_0$",
    "paligemma_diffusion_droid": "PG-diffusion", "paligemma_vq_droid": "PG-FSQ",
    "paligemma_fast_specialist_droid": "PG-FAST-DROID", "paligemma_fast_droid": "PG-FAST+",
    "paligemma_binning_droid": "PG-binning",
}
TARGETS = [("session", "session"), ("rater", "rater"), ("site", "site"),
           ("site-equal", "sites equal"), ("rater-equal", "raters equal"),
           ("drop-dominant", "w/o dominant")]


def main():
    S = json.loads(SRC.read_text())["schemes"]
    CI = {k: tuple(v["p_agree_session_double_ci"]) for k, v in json.loads(
        (Path(__file__).resolve().parents[1] / "runs/review5-2026-09-24/c18/c18.json"
             ).read_text())["arms"].items()}
    plt.rcParams.update({"font.size": 8.5, "font.family": "serif", "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.6),
                               gridspec_kw={"width_ratios": [1, 1.35]})

    for key, lab, col, mk in ARMS:
        r = S["session"]["matched"]["arms"][key]
        lo, hi = CI[key]
        a.errorbar(r["tau"], r["p_agree"], xerr=[[r["tau"] - r["tau_ci"][0]], [r["tau_ci"][1] - r["tau"]]],
                   yerr=[[r["p_agree"] - lo], [hi - r["p_agree"]]],
                   fmt=mk, color=col, ms=4 if mk != "*" else 7, elinewidth=0.6, capsize=0,
                   alpha=0.9, mfc="white" if key.startswith("HUMAN") else col)
    r = S["session"]["matched"]["arms"]["siglip2_b16/video"]
    a.annotate("SigLIP2", (r["tau"], r["p_agree"]), xytext=(r["tau"] + 0.05, 0.08), fontsize=7,
               color="#666666")
    a.set_xlabel(r"Kendall $\tau$ with the reference (95% CI)")
    a.set_ylabel("winner agreement")
    a.set_xlim(-1.0, 1.0)
    a.set_ylim(-0.03, 1.03)
    a.axvline(0, color="#bbbbbb", lw=0.5, zorder=0)
    a.set_title("(a) $\\tau$ and winner agreement, 95% intervals", fontsize=8.5)

    xs = range(len(TARGETS))
    for key, lab, col, mk in ARMS:
        if key.startswith("siglip"):
            continue
        ys = [S[t]["matched"]["arms"][key]["p_agree"] for t, _ in TARGETS]
        b.plot(xs, ys, marker=mk, color=col, ms=3.5 if mk != "*" else 6, lw=0.9,
               ls="--" if key.startswith("HUMAN") else "-", label=lab,
               mfc="white" if key.startswith("HUMAN") else col)
    winners = [POLICY_NAMES[S[t]["matched"]["human"]["top1"]] for t, _ in TARGETS]
    b.set_xticks(list(xs))
    b.set_xticklabels([f"{t}\n({w})" for (_, t), w in zip(TARGETS, winners)],
                      fontsize=6.8, rotation=35, ha="right", rotation_mode="anchor",
                      linespacing=1.0)
    b.set_ylim(-0.03, 1.03)
    b.axvline(2.5, color="#999999", lw=0.7, ls=":", zorder=0)
    b.set_title("(b) resampling units | reweighted targets\n(reference winner in parentheses)",
                fontsize=8.5)
    h, l = b.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, -0.17), handlelength=1.8, columnspacing=1.2)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"selection.{ext}", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
