#!/usr/bin/env python3
"""Figure 1: published sim/real correlations, drawn by interval tier.

Reads the corrected coefficient table (review3 C5); nothing is hardcoded.
  T1 policy-level interval       solid line (Fisher-z), or a diamond when the
                                 row carries an exact permutation p-value
  T2 sensitivity approximation   hatched, lighter bar; not a policy-ranking interval
  T3 no interval                 grey point only
Colour of T1 marks: orange = compatible with zero (interval includes 0, or p > 0.05),
blue = not.  Filled square = headline claim.

Run:
  uv run --with matplotlib --with numpy python fig1_literature_tiers.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

SRC = Path(str(Path(__file__).resolve().parents[1]) + "/runs/review3-2026-09-22/c5/"
           "c5_coefficient_table.csv")
OUT = Path(__file__).resolve().parent

# Okabe-Ito
C_INCLUDE = "#D55E00"
C_EXCLUDE = "#0072B2"
C_T2 = "#9E9E9E"
C_T3 = "#555555"
C_RULE = "#444444"
T1, T2, T3 = ("T1 policy-level interval", "T2 sensitivity approximation",
              "T3 no interval")


def load():
    with open(SRC, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 82, len(rows)
    for r in rows:
        r["r"] = float(r["printed value"])
        r["lo"] = float(r["tier interval lo"]) if r["tier interval lo"] else None
        r["hi"] = float(r["tier interval hi"]) if r["tier interval hi"] else None
        p = r["exact permutation p (two-sided)"]
        r["p"] = float(p) if p else None
        r["headline"] = "HEADLINE" in r["coefficient"]
    return rows


def main():
    rows = load()
    t1f = [r for r in rows if r["tier"] == T1 and r["lo"] is not None]
    t1p = [r for r in rows if r["tier"] == T1 and r["p"] is not None]
    n_t2 = sum(r["tier"] == T2 for r in rows)
    n_t3 = sum(r["tier"] == T3 for r in rows)
    inc0 = sum(r["lo"] <= 0 <= r["hi"] for r in t1f)
    med_w = float(np.median([r["hi"] - r["lo"] for r in t1f]))
    p_ns = sum(r["p"] > 0.05 for r in t1p)
    assert len(t1f) + len(t1p) + n_t2 + n_t3 == 82

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.0, "ytick.major.width": 0.6,
        "hatch.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(5.5, 3.0))

    order = {T1: 0, T2: 1, T3: 2}
    papers = sorted({r["paper"] for r in rows})
    GAP = 2.0
    MIN_W = 4.0
    x = 0.0
    ticks, labels, seps = [], [], []
    for gi, paper in enumerate(papers):
        grp = sorted((r for r in rows if r["paper"] == paper),
                     key=lambda r: (order[r["tier"]], -r["r"]))
        pad = max(0.0, (MIN_W - len(grp)) / 2.0)  # small groups get room for a label
        x0 = x
        x += pad
        for r in grp:
            if r["tier"] == T1 and r["lo"] is not None:
                col = C_INCLUDE if r["lo"] <= 0 <= r["hi"] else C_EXCLUDE
                ax.vlines(x, r["lo"], r["hi"], color=col, lw=1.3, zorder=2)
                mk = "o"
            elif r["tier"] == T1:
                col = C_INCLUDE if r["p"] > 0.05 else C_EXCLUDE
                mk = "D"
            elif r["tier"] == T2:
                col = C_T2
                mk = "o"
            else:
                col, mk = C_T3, "x"
            if r["headline"]:
                ax.plot(x, r["r"], marker="s", ms=4.0, mfc=col, mec=col, mew=0.6,
                        ls="none", zorder=3)
            else:
                ax.plot(x, r["r"], marker=mk, ms=3.2,
                        mfc="white", mec=col, mew=0.9, ls="none", zorder=3)
            x += 1.0
        x += pad
        ticks.append((x0 + x - 1.0) / 2.0)
        labels.append(paper)
        if gi < len(papers) - 1:
            seps.append(x - 1.0 + GAP / 2.0)
            x += GAP
    for s in seps:
        ax.axvline(s, color="0.85", lw=0.5, zorder=0)
    ax.axhline(0.0, color=C_RULE, lw=0.8, ls="--", zorder=1)

    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(-1.0, x - 0.2)
    ax.set_ylim(-1.05, 1.05)
    ax.set_yticks(np.arange(-1.0, 1.01, 0.5))
    ax.set_ylabel("Correlation $r$ (95% CI)")
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.tick_params(axis="y", pad=1.5)

    handles = [
        Line2D([0], [0], color=C_EXCLUDE, lw=1.5, marker="o", ms=3.2, mfc="white",
               mec=C_EXCLUDE, mew=0.9, label="policy-level interval, excludes 0"),
        Line2D([0], [0], color=C_INCLUDE, lw=1.5, marker="o", ms=3.2, mfc="white",
               mec=C_INCLUDE, mew=0.9, label="policy-level interval, includes 0"),
        (Line2D([0], [0], color=C_EXCLUDE, lw=0, marker="D", ms=3.2, mfc="white",
                mec=C_EXCLUDE, mew=0.9),
         Line2D([0], [0], color=C_INCLUDE, lw=0, marker="D", ms=3.2, mfc="white",
                mec=C_INCLUDE, mew=0.9)),
        Line2D([0], [0], color=C_T2, lw=0, marker="o", ms=3.2, mfc="white",
               mec=C_T2, mew=0.9, label=f"pooled or averaged, no interval shown (n={n_t2})"),
        Line2D([0], [0], color=C_T3, lw=0, marker="x", ms=3.2,
               mec=C_T3, mew=0.9, label=f"no policy-level interval (n={n_t3})"),
        Line2D([0], [0], color=C_RULE, lw=0, marker="s", ms=4.0,
               label="headline claim"),
    ]
    labels = ["policy-level interval, excludes 0", "policy-level interval, includes 0",
              "exact permutation test, $p \\leq 0.05$ / $p > 0.05$",
              f"pooled or averaged, no interval shown (n={n_t2})",
              f"no policy-level interval (n={n_t3})", "headline claim"]
    ax.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.5, -0.25),
              ncol=3, frameon=False, handlelength=1.6, columnspacing=1.0,
              handletextpad=0.5, borderaxespad=0.0,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    note = (f"{len(t1f) + len(t1p)} policy-level coefficients: {inc0 + p_ns} cannot rule out 0 "
            f"({inc0} of {len(t1f)} intervals include 0; "
            f"{p_ns} of {len(t1p)} permutation tests have $p$ > 0.05)")
    ax.text(0.5, 1.02, note, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.5, color="0.15")

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fisherz_intervals.{ext}", dpi=400, bbox_inches="tight",
                    pad_inches=0.02)
    plt.close(fig)
    print(note)
    print(f"T1 fisher={len(t1f)} include0={inc0} median_width={med_w:.4f} "
          f"perm={len(t1p)} p>0.05={p_ns} T2={n_t2} T3={n_t3}")


if __name__ == "__main__":
    main()
