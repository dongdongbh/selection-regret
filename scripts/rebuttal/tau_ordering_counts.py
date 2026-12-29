"""Count all 5,040 orderings of seven policies by Kendall tau against the true order (Table tab:taucount).

    uv run python scripts/rebuttal/tau_ordering_counts.py [--n 7] [--out runs/rebuttal-2026-11/taucount]

Written for this release; the paper's table was computed with the same enumeration.
For each ordering (the evaluator's ranking of the policies, no ties) it records
tau = (concordant - discordant) / C(n, 2) against the true order, whether the
evaluator's top-ranked policy is the true best, and the true rank of that policy.
The share of orderings with tau at or above a value is the one-sided exact
permutation p of that value.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def table(n: int) -> list[dict]:
    pairs = n * (n - 1) // 2
    by = defaultdict(lambda: {"orderings": 0, "best_first": 0, "lowest_rank": 1})
    for perm in itertools.permutations(range(n)):  # perm[k] = true rank (0 = best) of the k-th placed policy
        s = sum(1 if perm[i] < perm[j] else -1 for i in range(n) for j in range(i + 1, n))
        b = by[s]
        b["orderings"] += 1
        b["best_first"] += perm[0] == 0
        b["lowest_rank"] = max(b["lowest_rank"], perm[0] + 1)
    total = sum(v["orderings"] for v in by.values())
    rows, at_or_above = [], 0
    for s in sorted(by, reverse=True):
        at_or_above += by[s]["orderings"]
        rows.append({"tau": round(float(Fraction(s, pairs)), 3), **by[s],
                     "at_or_above": at_or_above, "p_one_sided": round(at_or_above / total, 3)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--out", type=Path, default=REPO / "runs/rebuttal-2026-11/taucount")
    a = ap.parse_args()
    rows = table(a.n)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "taucount.json").write_text(json.dumps({"n": a.n, "rows": rows}, indent=1) + "\n")
    lines = ["| tau | orderings | best policy first | lowest rank | at or above (p) |",
             "|---|---|---|---|---|"]
    for r in rows:
        if r["tau"] < 0.3:
            break
        lines.append(f"| {r['tau']:+.3f} | {r['orderings']} | {r['best_first']} "
                     f"({100 * r['best_first'] / r['orderings']:.0f}%) | {r['lowest_rank']} | "
                     f"{r['at_or_above']} ({r['p_one_sided']:.3f}) |")
    (a.out / "taucount.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
