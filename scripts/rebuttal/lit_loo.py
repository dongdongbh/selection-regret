#!/usr/bin/env python3
"""Literature coefficients: leave-one-study-out and equal-paper counts.

Reads the frozen coefficient table of the ICLR paper (c5, 82 rows) and
recounts the policy-level class (tier T1, 36 rows) with and without the
study that supplies most of them. Writes readout_lit_loo.json beside the
result file. Changes no artifact.
"""
import csv, json, statistics, sys, collections, datetime

import pathlib
REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / "runs/review3-2026-09-22/c5/c5_coefficient_table.csv"
OUT = sys.argv[1] if len(sys.argv) > 1 else "readout_lit_loo.json"

rows = list(csv.DictReader(open(SRC)))
assert len(rows) == 82, len(rows)


def zero_compatible(r):
    """True when the row's own test cannot rule out zero: interval contains 0,
    or two-sided exact permutation p > 0.05 (the paper's rule)."""
    p = r["exact permutation p (two-sided)"].strip()
    if p:
        return float(p) > 0.05, "permutation"
    lo, hi = float(r["tier interval lo"]), float(r["tier interval hi"])
    return lo <= 0.0 <= hi, "interval"


def width(r):
    if r["exact permutation p (two-sided)"].strip() or not r["tier interval lo"]:
        return None
    return float(r["tier interval hi"]) - float(r["tier interval lo"])


t1 = [r for r in rows if r["tier"].startswith("T1")]
assert len(t1) == 36, len(t1)

per_paper = collections.OrderedDict()
for paper in sorted({r["paper"] for r in rows}):
    pr = [r for r in rows if r["paper"] == paper]
    pt1 = [r for r in pr if r["tier"].startswith("T1")]
    zc = [zero_compatible(r)[0] for r in pt1]
    kinds = collections.Counter(zero_compatible(r)[1] for r in pt1)
    per_paper[paper] = {
        "coefficients": len(pr),
        "policy_level": len(pt1),
        "approximation": sum(r["tier"].startswith("T2") for r in pr),
        "no_interval": sum(r["tier"].startswith("T3") for r in pr),
        "policy_level_zero_compatible": sum(zc),
        "policy_level_excludes_zero": len(pt1) - sum(zc),
        "policy_level_by_test": dict(kinds),
        "has_any_policy_level": len(pt1) > 0,
        "has_any_significant_policy_level": (len(pt1) - sum(zc)) > 0,
    }

dominant = max(per_paper, key=lambda p: per_paper[p]["policy_level"])
assert dominant == "SimRealRecipe", dominant


def summary(subset, label):
    zc = [zero_compatible(r) for r in subset]
    ws = [w for w in (width(r) for r in subset) if w is not None]
    return {
        "label": label,
        "policy_level": len(subset),
        "zero_compatible": sum(z for z, _ in zc),
        "excludes_zero": len(subset) - sum(z for z, _ in zc),
        "fisher_intervals": sum(k == "interval" for _, k in zc),
        "fisher_intervals_contain_zero": sum(z for z, k in zc if k == "interval"),
        "permutation_tests": sum(k == "permutation" for _, k in zc),
        "permutation_p_gt_0_05": sum(z for z, k in zc if k == "permutation"),
        "median_interval_width": round(statistics.median(ws), 3) if ws else None,
        "papers": sorted({r["paper"] for r in subset}),
    }


all36 = summary(t1, "all nine papers")
loo = summary([r for r in t1 if r["paper"] != dominant], f"without {dominant}")
loo_each = {p: summary([r for r in t1 if r["paper"] != p], f"without {p}") for p in per_paper if per_paper[p]["policy_level"] > 0}

papers_total = len(per_paper)
papers_no_policy_level = [p for p, v in per_paper.items() if not v["has_any_policy_level"]]
papers_no_significant = [p for p, v in per_paper.items() if not v["has_any_significant_policy_level"]]
papers_all_significant = [p for p, v in per_paper.items() if v["policy_level"] > 0 and v["policy_level_zero_compatible"] == 0]
papers_mixed = [p for p, v in per_paper.items() if v["policy_level"] > 0 and 0 < v["policy_level_zero_compatible"] < v["policy_level"]]

remaining_rows = [r for r in rows if r["paper"] != dominant]
without_dominant_all = {
    "coefficients": len(remaining_rows),
    "policy_level": sum(r["tier"].startswith("T1") for r in remaining_rows),
    "approximation": sum(r["tier"].startswith("T2") for r in remaining_rows),
    "no_interval": sum(r["tier"].startswith("T3") for r in remaining_rows),
    "policy_level_excludes_zero": loo["excludes_zero"],
}

out = {
    "source": str(SRC.relative_to(REPO)),
    "rows": len(rows),
    "rule": "zero-compatible = Fisher-z 95% interval contains 0, or two-sided exact permutation p > 0.05 (the paper's protocol)",
    "all_36": all36,
    "abstract_wording_check": {
        "abstract_says": "25 have a 95% interval that includes zero",
        "true_split": f"{all36['fisher_intervals_contain_zero']} of {all36['fisher_intervals']} intervals contain zero, plus {all36['permutation_p_gt_0_05']} of {all36['permutation_tests']} permutation tests with p > 0.05 = {all36['zero_compatible']} of 36",
    },
    "dominant_study": dominant,
    "without_dominant": loo,
    "without_dominant_all_classes": without_dominant_all,
    "leave_one_out_each": loo_each,
    "per_paper": per_paper,
    "equal_paper_weight": {
        "papers": papers_total,
        "no_policy_level_coefficient": papers_no_policy_level,
        "no_significant_policy_level": papers_no_significant,
        "all_policy_level_significant": papers_all_significant,
        "mixed": papers_mixed,
    },
    "computed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("all_36", "without_dominant", "without_dominant_all_classes", "equal_paper_weight")}, indent=1))
for p, v in per_paper.items():
    print(f"{p:15s} total={v['coefficients']:2d} policy-level={v['policy_level']:2d} zero-compatible={v['policy_level_zero_compatible']:2d} approx={v['approximation']:2d} none={v['no_interval']:2d}")
