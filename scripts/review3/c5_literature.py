"""C5 — literature coefficients in honest tiers, plus a small-n coverage check.

    uv run python scripts/review3/c5_literature.py

Input: runs/review2-2026-09-07/literature/B1_coefficient_table.csv (82 rows).
Output: runs/review3-2026-09-22/c5/{c5_coefficient_table.csv, c5.json, c5.md,
manifest.json}.

Tiers
  T1 policy-level interval   type A, n >= 4: Fisher-z (Pearson) / Fisher-z with the
                             table's Spearman SE, or an exact permutation p-value.
  T2 sensitivity approx.     type B and type C rows that carry a number, and
                             WorldGym's task-cluster interval. Shown, never counted
                             as a policy-ranking interval.
  T3 no interval             type E, n < 4, degenerate |r| = 1 without a permutation
                             test, and type D (unit is not a policy).
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LIT = REPO / "runs/review2-2026-09-07/literature"
SRC = LIT / "B1_coefficient_table.csv"
RECOMP = LIT / "b1_recompute.json"
OUT = REPO / "runs/review3-2026-09-22/c5"
SEED = 20260802
sys.path.insert(0, str(LIT))
from b1_recompute import fisher_ci  # noqa: E402  (the table's own interval function)

NEW_COLS = ["estimand", "tier", "tier interval lo", "tier interval hi",
            "tier interval source", "exact permutation p (two-sided)", "tier reason"]
CI_RE = re.compile(r"\[([+-]?\d*\.?\d+), ([+-]?\d*\.?\d+)\]")


def parse_ci(s: str) -> tuple[float, float] | None:
    m = CI_RE.search(s)
    return (float(m.group(1)), float(m.group(2))) if m else None


def estimand(row: dict, t: str) -> str:
    n, unit, stat = row["corrected n"], row["unit of analysis (source)"], row["statistic"]
    kind = "Spearman rank correlation" if stat == "spearman" else "Pearson correlation"
    if t == "A":
        return f"{kind} across {n} policies: one (proxy score, real score) pair per policy"
    if t == "B":
        return (f"mean of several {kind}s, each across the same {n} policies "
                "(per task, environment or dimension); an average, not itself a correlation")
    if t == "C" and row["paper"] == "WorldGym":
        return (f"{kind} pooled over 51 (task, policy) points: 17 tasks x 3 policies; "
                "points within a policy or a task are dependent")
    if t == "C":
        return (f"{kind} pooled over (checkpoint, criterion) points: {n} checkpoints x "
                "3 criteria; the 3 points of one checkpoint are dependent")
    if t == "D":
        return f"{kind} across units of type '{unit}', not across policies"
    return f"{kind} over an unstated number of points (unit: {unit})"


def classify(row: dict, perm_p: dict, worldgym_ci: list[float]) -> dict:
    t = row["coefficient type"][0]
    n = int(row["corrected n"]) if row["corrected n"].strip() else None
    label = row["corrected interval or label"]
    stat = row["statistic"]
    r = float(row["printed value"])
    out = {"estimand": estimand(row, t), "tier interval lo": "", "tier interval hi": "",
           "tier interval source": "", "exact permutation p (two-sided)": ""}

    def put(ci, src):
        out["tier interval lo"], out["tier interval hi"] = f"{ci[0]:+.4f}", f"{ci[1]:+.4f}"
        out["tier interval source"] = src

    if t == "A" and n is not None and n >= 4:
        if "permutation" in row["valid-interval method"]:
            key = row["coefficient"].replace(" (Spearman rho)", "")
            env, dim = key.split(" ", 1)
            p = perm_p[f"{env} / {dim}"]
            out["exact permutation p (two-sided)"] = f"{p:.4f}"
            out.update(tier="T1 policy-level interval",
                       **{"tier reason": f"type A, n={n}; exact permutation p over all 120 orderings"})
            out["tier interval source"] = "exact permutation test (no interval)"
            return out
        ci = parse_ci(label)
        if ci is None:  # degenerate |r|=1 with no permutation test
            out.update(tier="T3 no interval", **{"tier reason": f"type A, n={n}, {label}"})
            return out
        put(ci, "Fisher-z, SE 1/sqrt(n-3)" if stat == "pearson"
            else "Fisher-z, Spearman SE 1.06/sqrt(n-3)")
        out.update(tier="T1 policy-level interval",
                   **{"tier reason": f"type A, n={n} independent policies"})
        return out
    if t == "A":
        out.update(tier="T3 no interval", **{"tier reason": f"type A but n={n} < 4"})
        return out
    if t == "B":
        ci = fisher_ci(r, n, stat)
        if ci is None or ci.get("degenerate"):
            out.update(tier="T3 no interval", **{"tier reason": f"type B, n={n}, no interval"})
            return out
        put((ci["lo"], ci["hi"]), f"Fisher-z at n={n} applied to an average of "
            "correlations (sensitivity approximation)")
        out.update(tier="T2 sensitivity approximation",
                   **{"tier reason": "type B: an average of correlations; the Fisher-z "
                      "interval treats it as one correlation"})
        return out
    if t == "C" and row["paper"] == "WorldGym":
        put(worldgym_ci, "task-cluster bootstrap over 17 tasks, 10,000 draws")
        out.update(tier="T2 sensitivity approximation",
                   **{"tier reason": "type C; the interval is over task clusters, "
                      "the policy-level n is 3"})
        return out
    if t == "C":
        ci = parse_ci(label)
        if ci is None:
            out.update(tier="T3 no interval",
                       **{"tier reason": f"type C with n={n} < 4 independent checkpoints"})
            return out
        put(ci, f"Fisher-z at n={n} checkpoints applied to a pooled correlation")
        out.update(tier="T2 sensitivity approximation",
                   **{"tier reason": "type C: only n was corrected; the coefficient is "
                      "still pooled over dependent (checkpoint, criterion) points"})
        return out
    out.update(tier="T3 no interval",
               **{"tier reason": "type D: the unit is not a policy" if t == "D"
                  else "type E: n is never stated"})
    return out


# ---------------------------------------------------------------- coverage check

def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    rx = x.argsort(1).argsort(1).astype(float)
    ry = y.argsort(1).argsort(1).astype(float)
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    return (rx * ry).sum(1) / np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))


def pearson_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    return (x * y).sum(1) / np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))


def covers(r: np.ndarray, se: np.ndarray, target: float) -> tuple[float, float, float]:
    """(coverage counting |r|=1 as a miss, coverage among finite, share degenerate)."""
    deg = np.abs(r) >= 1.0 - 1e-9
    z = np.arctanh(np.clip(r, -1 + 1e-12, 1 - 1e-12))
    lo, hi = np.tanh(z - 1.959963984540054 * se), np.tanh(z + 1.959963984540054 * se)
    hit = (lo <= target) & (target <= hi) & ~deg
    return float(hit.mean()), float(hit[~deg].mean()) if (~deg).any() else float("nan"), \
        float(deg.mean())


def coverage(reps: int = 20_000) -> list[dict]:
    rng = np.random.default_rng(SEED)
    rows = []
    for n in (4, 5, 6, 7, 8):
        for rho in (0.0, 0.5, 0.8, 0.9, 0.95):
            x = rng.standard_normal((reps, n))
            y = rho * x + math.sqrt(1 - rho ** 2) * rng.standard_normal((reps, n))
            rp, rs = pearson_rows(x, y), spearman_rows(x, y)
            rho_s = 6 / math.pi * math.asin(rho / 2)
            p_all, p_fin, p_deg = covers(rp, np.full(reps, 1 / math.sqrt(n - 3)), rho)
            s_all, s_fin, s_deg = covers(rs, np.full(reps, 1.06 / math.sqrt(n - 3)), rho_s)
            b_all, b_fin, _ = covers(rs, np.sqrt((1 + rs ** 2 / 2) / (n - 3)), rho_s)
            rows.append({"n": n, "rho": rho, "rho_spearman_target": rho_s,
                         "pearson_fisher": p_all, "pearson_degenerate_share": p_deg,
                         "spearman_se106": s_all, "spearman_se106_nondegenerate": s_fin,
                         "spearman_bonett_wright": b_all,
                         "spearman_bonett_wright_nondegenerate": b_fin,
                         "spearman_degenerate_share": s_deg})
    return rows


def _selfcheck() -> None:
    """Large-n sanity: Fisher-z must be close to nominal at n=200, rho=0.5."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4000, 200))
    y = 0.5 * x + math.sqrt(0.75) * rng.standard_normal((4000, 200))
    c, _, _ = covers(pearson_rows(x, y), np.full(4000, 1 / math.sqrt(197)), 0.5)
    assert 0.935 < c < 0.965, c
    assert abs(spearman_rows(np.array([[1., 2, 3, 4]]), np.array([[1., 3, 2, 4]]))[0] - 0.8) < 1e-12


# ---------------------------------------------------------------- main

def main() -> None:
    _selfcheck()
    rec = json.loads(RECOMP.read_text())
    perm_p = {k: v["exact_permutation_p_two_sided"]
              for k, v in rec["simrealrecipe_spearman"]["cells"].items()}
    wg_ci = rec["worldgym"]["task_cluster_bootstrap"]["ci95"]

    with open(SRC, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = list(reader.fieldnames)
        rows = list(reader)
    assert len(rows) == 82
    for r in rows:
        r.update(classify(r, perm_p, wg_ci))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "c5_coefficient_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols + NEW_COLS)
        w.writeheader()
        w.writerows(rows)

    tiers = ["T1 policy-level interval", "T2 sensitivity approximation", "T3 no interval"]
    counts = {t: sum(r["tier"] == t for r in rows) for t in tiers}
    assert sum(counts.values()) == 82
    t1 = [r for r in rows if r["tier"] == tiers[0]]
    t1_fish = [r for r in t1 if r["tier interval lo"]]
    t1_perm = [r for r in t1 if r["exact permutation p (two-sided)"]]
    lo = np.array([float(r["tier interval lo"]) for r in t1_fish])
    hi = np.array([float(r["tier interval hi"]) for r in t1_fish])
    inc0 = int(((lo <= 0) & (hi >= 0)).sum())
    med_w = float(np.median(hi - lo))
    perm_ns = int(sum(float(r["exact permutation p (two-sided)"]) > 0.05 for r in t1_perm))
    t2 = [r for r in rows if r["tier"] == tiers[1]]
    t2_inc0 = sum(float(r["tier interval lo"]) <= 0 <= float(r["tier interval hi"]) for r in t2)
    by_type = {t: {ty: sum(r["tier"] == t and r["coefficient type"][0] == ty for r in rows)
                   for ty in "ABCDE"} for t in tiers}

    cov = coverage()

    summary = {"tier_counts": counts, "tier_by_type": by_type,
               "t1_fisher_rows": len(t1_fish), "t1_fisher_include_zero": inc0,
               "t1_fisher_median_width": med_w, "t1_permutation_rows": len(t1_perm),
               "t1_permutation_p_gt_0_05": perm_ns,
               "t2_rows_with_interval": len(t2), "t2_include_zero": int(t2_inc0),
               "coverage": cov, "coverage_reps": 20_000, "seed": SEED}
    (OUT / "c5.json").write_text(json.dumps(summary, indent=2) + "\n")

    def pct(x):
        return f"{100 * x:.1f}"

    cov_tab = ["| n | rho | Spearman target | Pearson Fisher-z | Spearman, SE 1.06/√(n−3) "
               "(used in table) | same, excluding \\|r_s\\|=1 | Spearman, Bonett–Wright SE | "
               "share with \\|r_s\\|=1 |", "|" + "---|" * 8]
    for c in cov:
        cov_tab.append(f"| {c['n']} | {c['rho']:.2f} | {c['rho_spearman_target']:.3f} | "
                       f"{pct(c['pearson_fisher'])} | {pct(c['spearman_se106'])} | "
                       f"{pct(c['spearman_se106_nondegenerate'])} | "
                       f"{pct(c['spearman_bonett_wright'])} | {pct(c['spearman_degenerate_share'])} |")

    listed = lambda sel: ", ".join(f"#{r['#']}" for r in rows if sel(r))  # noqa: E731
    md = [
        "# C5 — literature coefficients in honest tiers", "",
        f"**{counts[tiers[0]]} of 82 coefficients carry a policy-level interval (T1). "
        f"{counts[tiers[1]]} carry only a sensitivity approximation (T2). "
        f"{counts[tiers[2]]} carry no interval (T3).**", "",
        "## Tiers", "",
        "* **T1 policy-level interval.** Type A (an ordinary correlation across n "
        "independent policies) with n ≥ 4. The interval is Fisher-z for Pearson, or "
        "Fisher-z with the table's Spearman standard error. Where the source prints only "
        "ranks at n = 5, the row carries an exact permutation p-value instead.",
        "* **T2 sensitivity approximation.** Type B (an average of several correlations) "
        "and type C (one correlation pooled over dependent task × policy or checkpoint × "
        "criterion points) rows that carry a number, plus WorldGym's task-cluster "
        "interval. The number is shown but is not a policy-ranking interval: correcting "
        "n does not change what the coefficient correlates.",
        "* **T3 no interval.** Type E (n never stated), n < 4, and type D (the unit is "
        "not a policy).", "",
        "| tier | rows | A | B | C | D | E |", "|---|---|---|---|---|---|---|"] + [
        f"| {t} | {counts[t]} | " + " | ".join(str(by_type[t][ty]) for ty in "ABCDE") + " |"
        for t in tiers] + ["",
        "## T1 summary", "",
        f"* **{len(t1_fish)} Fisher-z rows** (Pearson and Spearman): **{inc0} include zero**; "
        f"**median width {med_w:.3f}**.",
        f"* **{len(t1_perm)} exact-permutation rows** (SimRealRecipe Spearman, n = 5): "
        f"**{perm_ns} have p > 0.05**.",
        f"* For reference, T2: {len(t2)} rows carry a number; {t2_inc0} of those intervals "
        "include zero. They are not counted above.", "",
        "## Rows that needed a judgment call", "",
        f"* **#48 (VLA-Arena Language, Spearman ρ = 1)** is placed in T1, not T3. Its "
        "Fisher-z interval is degenerate, but the row's method is the exact permutation "
        "test, which is valid at |ρ| = 1 (p = 0.0167).",
        "* **#40 (PolaRiS average over environments)** is type B: T2, with Fisher-z at "
        "the corrected n = 4 as the sensitivity number.",
        f"* **Type C rows with n = 3 checkpoints** ({listed(lambda r: r['coefficient type'][0] == 'C' and r['tier'].startswith('T3'))}) "
        "carry no number (Fisher-z needs n ≥ 4), so they go to T3, not T2.",
        f"* **Type D rows with a Fisher-z interval over tasks** (#9, #10, #11) go to T3 as "
        "the analysis plan specifies: the interval is over tasks, not policies.",
        "* **#78 (dWorldEval RoboTwin)** is type A but n = 3: T3.", "",
        "## Coverage of the small-n intervals used in T1", "",
        "Bivariate normal data, 20,000 replicates per cell, seed 20260802. Numbers are "
        "the percent of nominal-95% intervals that contain the true value. Pearson target "
        "= ρ. Spearman target = the population Spearman correlation, 6/π·asin(ρ/2). A "
        "sample with |r_s| = 1 has no finite Fisher-z interval; the main Spearman columns "
        "count it as a miss.", "",
        "**Naming note.** The table labels its Spearman SE \"Bonett–Wright\", but the "
        "code (`b1_recompute.fisher_ci`) uses 1.06/√(n−3), the Fieller–Hartley–Pearson "
        "SE. Bonett and Wright (2000) proposed √((1 + r²/2)/(n−3)). Both are shown.", "",
        *cov_tab, "",
        "## Files", "",
        "`c5_coefficient_table.csv` keeps every original column of "
        "`B1_coefficient_table.csv` and adds: " + ", ".join(f"`{c}`" for c in NEW_COLS) + ".",
    ]
    (OUT / "c5.md").write_text("\n".join(md) + "\n")

    sys.path.insert(0, str(REPO / "src"))
    from robojudge import io as rjio
    rjio.write_manifest(OUT, inputs=[rjio.file_input(SRC), rjio.file_input(RECOMP),
                                     rjio.file_input(LIT / "b1_recompute.py")],
                        config={"analysis": "c5_literature", "seed": SEED,
                                "coverage_reps": 20_000,
                                "coverage_n": [4, 5, 6, 7, 8],
                                "coverage_rho": [0, 0.5, 0.8, 0.9, 0.95]},
                        row_counts={"coefficients": 82, **counts})
    print(json.dumps({k: v for k, v in summary.items() if k != "coverage"}, indent=1))
    print("\n".join(cov_tab))


if __name__ == "__main__":
    main()
