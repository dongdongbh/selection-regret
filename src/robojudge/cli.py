"""RoboJudge audit CLI.

    uv run python -m robojudge.cli parse --dump data/dump --out runs/parse/<date>
    uv run python -m robojudge.cli rank  --sessions runs/parse/<date>/sessions.parquet \
                                        --out runs/ranking_freeze/<date> [--force]
    uv run python -m robojudge.cli h3    --ranking runs/ranking_freeze/<date> \
                                        --out runs/h3_figure/<date>

Every run directory gets a ``manifest.json``.  *Every* command refuses, without
``--force``, to write into a directory that already holds a manifest or any
freeze artifact (``bt_scores*.csv``, ``bootstrap_draws.npz``) -- including a
partial freeze left by an interrupted run -- and every command builds its
output in ``<out>.tmp`` and publishes it with a single rename, so frozen
evidence is never half-overwritten.

``parse`` exits 2 if it meets a preference value outside {A, B, TIE}.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from . import h3 as h3mod
from . import io as rjio
from . import parse as parsemod
from . import ranking as rankmod

#: exit code for "the dump contains preference values the protocol cannot encode"
EXIT_UNKNOWN_PREFERENCE = 2


# --------------------------------------------------------------------------
# parse
# --------------------------------------------------------------------------


def cmd_parse(args: argparse.Namespace) -> int:
    t0 = time.time()
    print(f"[parse] dump   : {args.dump}")
    print(f"[parse] out    : {args.out}")
    sessions_path, stats = parsemod.parse_dump(
        args.dump, args.out, force=args.force, progress=not args.quiet
    )
    dt = time.time() - t0
    print(f"[parse] sessions parsed : {stats.parsed}")
    print(f"[parse] sessions skipped: {stats.skipped}")
    if stats.reasons:
        for reason, count in sorted(stats.reasons.items()):
            print(f"[parse]   skip reason {reason}: {count}")
    if stats.exception_classes:
        print(f"[parse]   unhandled exception classes: {stats.exception_classes}")
    print(f"[parse] preference counts: "
          f"{ {k: stats.preference_counts[k] for k in sorted(stats.preference_counts)} }")
    print(f"[parse] total policy episodes: {stats.total_episodes}")
    print(f"[parse] distinct policies    : {len(stats.episode_counts)}")
    print(f"[parse] slot-vs-episode-dir reconciliation: "
          f"{dict(sorted(stats.slot_dir_pairs.items()))}; "
          f"mismatched sessions: {stats.slot_dir_mismatches}")
    if stats.missing_numeric_fields:
        print(f"[parse] absent numeric slot fields (stored null): "
              f"{stats.missing_numeric_fields}")
    print(f"[parse] wrote {sessions_path}")
    print(f"[parse] wrote {Path(args.out) / parsemod.FAILURES_FILE}")
    print(f"[parse] wrote {Path(args.out) / rjio.MANIFEST_NAME}")
    print(f"[parse] elapsed: {dt:.1f}s")
    if stats.unexpected_preferences:
        print(f"[parse] !! UNEXPECTED preference values (outside "
              f"{list(parsemod.VALID_PREFERENCES)}): {stats.unexpected_preferences}",
              file=sys.stderr)
        print(f"[parse] !! those sessions are in {parsemod.FAILURES_FILE} and are "
              f"NOT in sessions.parquet; the preference encoding is a "
              f"pre-registered protocol decision, so this exits "
              f"{EXIT_UNKNOWN_PREFERENCE} rather than silently dropping them",
              file=sys.stderr)
        return EXIT_UNKNOWN_PREFERENCE
    return 0


# --------------------------------------------------------------------------
# rank
# --------------------------------------------------------------------------


def _write_comments(fh, comments: Sequence[str]) -> None:
    for line in comments:
        fh.write(f"# {line}\n")


def _write_scores_csv(path: Path, policies, episodes, tallies, point, lo, hi,
                      draws, *, estimand: str, estimand_token: str,
                      comments: Sequence[str] = ()) -> None:
    order = np.argsort(-point)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        _write_comments(fh, list(comments) + [f"ci_estimand: {estimand}"])
        w = csv.writer(fh)
        w.writerow([
            "rank", "policy", "episodes", "n_comparisons", "wins", "losses",
            "ties", "half_wins", "bt_log_strength", "bt_ci_lo", "bt_ci_hi",
            "bootstrap_mean", "bootstrap_sd", "bt_strength", "ci_estimand",
        ])
        for rank, i in enumerate(order, start=1):
            w.writerow([
                rank, policies[i], int(episodes[i]),
                f"{tallies['n_comparisons'][i]:.1f}",
                int(tallies["wins"][i]), int(tallies["losses"][i]),
                int(tallies["ties"][i]), f"{tallies['half_wins'][i]:.1f}",
                f"{point[i]:.6f}", f"{lo[i]:.6f}", f"{hi[i]:.6f}",
                f"{draws[:, i].mean():.6f}", f"{draws[:, i].std(ddof=1):.6f}",
                f"{np.exp(point[i]):.6f}", estimand_token,
            ])


def _write_matrix_csv(path: Path, policies, mat, point, *,
                      comments: Sequence[str] = ()) -> None:
    """Square matrix CSV, rows and columns in point-ranking order (best first)."""
    order = np.argsort(-point)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        _write_comments(fh, comments)
        w = csv.writer(fh)
        w.writerow(["policy"] + [policies[j] for j in order])
        for i in order:
            w.writerow([policies[i]] +
                       ["NaN" if not np.isfinite(mat[i, j]) else f"{mat[i, j]:.4f}"
                        for j in order])


def _print_table(title, policies, episodes, tallies, point, lo, hi) -> None:
    order = np.argsort(-point)
    print(f"\n{title}")
    print(f"{'rank':>4}  {'policy':<34} {'episodes':>8} {'comps':>6} "
          f"{'W':>5} {'L':>5} {'T':>5}  {'BT log-strength':>15}  {'95% CI':>20}")
    for rank, i in enumerate(order, start=1):
        print(f"{rank:>4}  {policies[i]:<34} {int(episodes[i]):>8} "
              f"{tallies['n_comparisons'][i]:>6.0f} {int(tallies['wins'][i]):>5} "
              f"{int(tallies['losses'][i]):>5} {int(tallies['ties'][i]):>5}  "
              f"{point[i]:>15.4f}  [{lo[i]:>8.4f}, {hi[i]:>8.4f}]")


FLIP_HEADER = (
    "rank_flip_matrix: F[row, col] = P(the row policy is OUTRANKED BY the "
    "column policy) in a session-level bootstrap draw.",
    "Rows and columns are in point-ranking order, best first, so the defined "
    "cells are the UPPER triangle: F is written only where the row policy is "
    "ranked ABOVE the column policy in the frozen point ranking.",
    "Every other cell (diagonal and the whole lower triangle) is NaN: below "
    "the diagonal the value would be the complement 1 - F[col, row], and "
    "printing it invites reading a flip probability in the wrong direction.",
    "Exact ties within a draw split 0.5/0.5.  P(row beats col) for every "
    "ordered pair is in pairwise_p_row_beats_col*.csv.",
)

PAIRWISE_HEADER = (
    "pairwise_p_row_beats_col: P[row, col] = P(strength_row > strength_col) "
    "across the session-level bootstrap draws; exact ties split 0.5/0.5, "
    "diagonal 0.",
    "Full square matrix: P[i, j] + P[j, i] = 1.  This is NOT a flip "
    "probability -- for the flip probability of a pair see rank_flip_matrix*.csv.",
)


def cmd_rank(args: argparse.Namespace) -> int:
    t0 = time.time()
    sessions_path = Path(args.sessions)
    final_out = Path(args.out)
    # fail fast: check the freeze guard before spending ~10 minutes on bootstraps
    rjio.check_out_dir(final_out, force=args.force)
    print(f"[rank] sessions: {sessions_path}")
    print(f"[rank] out     : {final_out}")

    cols = rankmod.load_sessions(sessions_path)
    counts = rankmod.episode_counts(cols["episode_policies"])
    all_policies = rankmod.order_policies(counts)
    primary = [p for p in all_policies if counts[p] >= args.min_episodes]

    print(f"\n[rank] episodes per policy (all {len(all_policies)} policies in the dump):")
    for p in all_policies:
        mark = "PRIMARY" if p in primary else ""
        print(f"       {p:<34} {counts[p]:>6}  {mark}")
    print(f"\n[rank] primary set = policies with >= {args.min_episodes} episodes: "
          f"{len(primary)} policies")
    for p in primary:
        print(f"       {p:<34} {counts[p]:>6} episodes")

    results = {}
    for name, pols in (("primary", primary), ("all", all_policies)):
        cmp = rankmod.build_comparisons(cols["policy_a"], cols["policy_b"],
                                        cols["preference"], pols)
        print(f"\n[rank] {name} set: {len(pols)} policies, "
              f"{cmp.n_sessions} sessions contribute comparisons")
        print(f"[rank] {name} set: running {args.n_bootstrap} session-level "
              f"bootstrap draws (seed={args.seed}, ridge={args.ridge})")
        res = rankmod.bootstrap_bt(cmp, n_draws=args.n_bootstrap, seed=args.seed,
                                   ridge=args.ridge,
                                   progress_every=0 if args.quiet else 2000)
        tallies = rankmod.comparison_tallies(cmp)
        lo, hi = rankmod.strength_cis(res.draws)
        flip = rankmod.rank_flip_matrix(res.draws, res.point)
        beats = rankmod.pairwise_win_prob(res.draws)
        # ridge sensitivity of the point estimate
        theta0 = rankmod.bt_log_strengths(rankmod.win_matrix(cmp), ridge=0.0)
        max_dev = float(np.max(np.abs(theta0 - res.point)))
        diag = rankmod.bootstrap_diagnostics(res.draws, converged=res.converged,
                                             grad_max=res.grad_max)
        estimand = rankmod.estimand_label(diag, args.ridge)
        token = rankmod.estimand_token(diag, args.ridge)
        results[name] = dict(policies=pols, cmp=cmp, res=res, tallies=tallies,
                             lo=lo, hi=hi, flip=flip, beats=beats,
                             max_ridge_dev=max_dev, diagnostics=diag,
                             estimand=estimand, token=token)
        print(f"[rank] {name} set: max |theta(ridge={args.ridge}) - theta(ridge=0)| "
              f"= {max_dev:.3e}")
        print(f"[rank] {name} set: separated draws (max|theta| > "
              f"{diag['threshold']:.0f}): {diag['n_draws_above_threshold']} "
              f"({100 * diag['frac_draws_above_threshold']:.2f}%), "
              f"max|theta| = {diag['max_abs_theta']:.2f}")
        print(f"[rank] {name} set: fits not converged (res.success false or "
              f"|grad| > {rankmod.GRAD_TOL:g}): {diag['n_draws_not_converged']}"
              f"/{diag['n_draws']}; worst |grad| = {diag['grad_max_over_draws']:.2e}")
        print(f"[rank] {name} set: CI estimand = {estimand}")

    sensitivity = None
    if args.ridge_sensitivity:
        sensitivity = {}
        for name in ("all", "primary"):
            print(f"\n[rank] ridge sensitivity ({name} set): "
                  f"{args.ridge_sensitivity_draws} draws at ridge "
                  f"{args.ridge_sensitivity_values}")
            sens = rankmod.ridge_sensitivity(
                results[name]["cmp"],
                ridges=args.ridge_sensitivity_values,
                n_draws=args.ridge_sensitivity_draws,
                seed=args.seed,
                progress_every=0 if args.quiet else 1000,
            )
            sensitivity[name] = sens
            print(f"[rank] {name} set: max CI-endpoint movement between ridge "
                  f"{sens['ridges'][0]:g} and {sens['ridges'][-1]:g} = "
                  f"{sens['max_ci_endpoint_movement']:.6f} "
                  f"(policy: {sens['max_ci_endpoint_movement_policy']})")

    with rjio.staged_out_dir(final_out, force=args.force) as out:
        for name, files in (
            ("primary", (rankmod.BT_SCORES_FILE, rankmod.RANK_FLIP_FILE,
                         rankmod.PAIRWISE_FILE)),
            ("all", (rankmod.BT_SCORES_ALL_FILE, rankmod.RANK_FLIP_ALL_FILE,
                     rankmod.PAIRWISE_ALL_FILE)),
        ):
            r = results[name]
            eps = np.array([counts[p] for p in r["policies"]], dtype=np.int64)
            _write_scores_csv(
                out / files[0], r["policies"], eps, r["tallies"], r["res"].point,
                r["lo"], r["hi"], r["res"].draws,
                estimand=r["estimand"], estimand_token=r["token"],
                comments=(
                    f"{name} policy set; Bradley-Terry, ties = 0.5 wins to each "
                    f"side; mean log-strength = 0.",
                    f"CIs: {int(round(100 * rankmod.CI_LEVEL))}% percentile "
                    f"interval over {args.n_bootstrap} session-level bootstrap "
                    f"draws (seed {args.seed}, ridge {args.ridge}).",
                ),
            )
            _write_matrix_csv(out / files[1], r["policies"], r["flip"],
                              r["res"].point, comments=FLIP_HEADER)
            _write_matrix_csv(out / files[2], r["policies"], r["beats"],
                              r["res"].point, comments=PAIRWISE_HEADER)
            _print_table(
                f"[rank] {name.upper()} SET Bradley-Terry ranking "
                f"(ties = half a win to each side; mean log-strength = 0)",
                r["policies"], eps, r["tallies"], r["res"].point, r["lo"], r["hi"],
            )

        np.savez_compressed(
            out / rankmod.DRAWS_FILE,
            primary_policies=np.array(results["primary"]["policies"]),
            primary_episodes=np.array([counts[p] for p in results["primary"]["policies"]]),
            primary_point=results["primary"]["res"].point,
            primary_draws=results["primary"]["res"].draws,
            primary_converged=results["primary"]["res"].converged,
            primary_grad_max=results["primary"]["res"].grad_max,
            primary_separated=results["primary"]["res"].separated,
            all_policies=np.array(results["all"]["policies"]),
            all_episodes=np.array([counts[p] for p in results["all"]["policies"]]),
            all_point=results["all"]["res"].point,
            all_draws=results["all"]["res"].draws,
            all_converged=results["all"]["res"].converged,
            all_grad_max=results["all"]["res"].grad_max,
            all_separated=results["all"]["res"].separated,
            seed=np.array(args.seed),
            ridge=np.array(args.ridge),
            separation_threshold=np.array(rankmod.SEPARATION_THRESHOLD),
            grad_tol=np.array(rankmod.GRAD_TOL),
        )

        inputs = [rjio.file_input(sessions_path)]
        src_manifest = sessions_path.parent / rjio.MANIFEST_NAME
        if src_manifest.is_file():
            inputs.append(rjio.file_input(src_manifest))

        extra = {
            "results": {
                name: {
                    "policies": results[name]["policies"],
                    "bt_log_strength": results[name]["res"].point.tolist(),
                    "ci_lo": results[name]["lo"].tolist(),
                    "ci_hi": results[name]["hi"].tolist(),
                    "ci_estimand": results[name]["estimand"],
                    "ci_estimand_token": results[name]["token"],
                    "max_abs_dev_vs_ridge0": results[name]["max_ridge_dev"],
                    "bootstrap_diagnostics": results[name]["diagnostics"],
                }
                for name in ("primary", "all")
            },
            "matrix_semantics": {
                rankmod.RANK_FLIP_FILE: " ".join(FLIP_HEADER),
                rankmod.PAIRWISE_FILE: " ".join(PAIRWISE_HEADER),
            },
        }
        if sensitivity is not None:
            extra["ridge_sensitivity"] = sensitivity

        rjio.write_manifest(
            out,
            inputs=inputs,
            config={
                "command": "rank",
                "sessions": str(sessions_path),
                "min_episodes": args.min_episodes,
                "n_bootstrap": args.n_bootstrap,
                "seed": args.seed,
                "ridge": args.ridge,
                "ci_level": rankmod.CI_LEVEL,
                "tie_handling": "TIE contributes 0.5 wins to each side",
                "identifiability": "mean log-strength = 0",
                "bootstrap_unit": "session (resampled with replacement)",
                "episode_definition": "one policy slot (A..G) in a session's metadata.yaml",
                "primary_set_rule": f"episodes >= {args.min_episodes}",
                "separation_threshold": rankmod.SEPARATION_THRESHOLD,
                "grad_tol": rankmod.GRAD_TOL,
                "ci_estimand_primary": results["primary"]["estimand"],
                "ci_estimand_all": results["all"]["estimand"],
                "forced_overwrite": bool(args.force),
                "ridge_sensitivity_run": bool(args.ridge_sensitivity),
            },
            row_counts={
                "n_sessions_table": len(cols["session_id"]),
                "n_policies_all": len(all_policies),
                "n_policies_primary": len(primary),
                "primary_policies": {p: counts[p] for p in primary},
                "all_policies": {p: counts[p] for p in all_policies},
                "n_sessions_primary_comparisons": results["primary"]["cmp"].n_sessions,
                "n_sessions_all_comparisons": results["all"]["cmp"].n_sessions,
            },
            extra=extra,
        )
    for f in (rankmod.BT_SCORES_FILE, rankmod.BT_SCORES_ALL_FILE,
              rankmod.RANK_FLIP_FILE, rankmod.RANK_FLIP_ALL_FILE,
              rankmod.PAIRWISE_FILE, rankmod.PAIRWISE_ALL_FILE,
              rankmod.DRAWS_FILE, rjio.MANIFEST_NAME):
        print(f"[rank] wrote {final_out / f}")
    print(f"[rank] elapsed: {time.time() - t0:.1f}s")
    return 0


# --------------------------------------------------------------------------
# h3
# --------------------------------------------------------------------------


def cmd_h3(args: argparse.Namespace) -> int:
    t0 = time.time()
    ranking_dir = Path(args.ranking)
    draws_path = ranking_dir / rankmod.DRAWS_FILE
    final_out = Path(args.out)
    rjio.check_out_dir(final_out, force=args.force)
    print(f"[h3] ranking freeze: {ranking_dir}")
    print(f"[h3] out           : {final_out}")

    npz = np.load(draws_path, allow_pickle=False)
    pool_policies = [str(p) for p in npz["all_policies"]]
    pool_episodes = np.asarray(npz["all_episodes"], dtype=np.float64)
    pool_draws = np.asarray(npz["all_draws"], dtype=np.float64)
    print(f"[h3] pool: {len(pool_policies)} policies "
          f"(primary+secondary), {pool_draws.shape[0]} bootstrap draws")

    n_values = list(range(args.n_min, args.n_max + 1))
    if max(n_values) > len(pool_policies):
        raise SystemExit(
            f"[h3] n_max={args.n_max} exceeds pool size {len(pool_policies)}"
        )
    r_stars = [float(x) for x in args.r_star]
    print(f"[h3] n = {n_values[0]}..{n_values[-1]}, r* = {r_stars}, "
          f"{args.n_iter} iterations per (n, r*), seed={args.seed}")

    result = h3mod.simulate(pool_draws, pool_episodes, n_values=n_values,
                            r_stars=r_stars, n_iter=args.n_iter, seed=args.seed)

    bands = {}
    print(f"\n[h3] {int(round(100 * h3mod.CI_LEVEL))}% band of the measured "
          f"Pearson r, by n:")
    for ri, r_star in enumerate(result.r_stars):
        label = h3mod.R_STAR_LABELS.get(round(float(r_star), 3), "")
        print(f"  true r* = {r_star:.3f}" + (f"  ({label})" if label else ""))
        for ni, n in enumerate(result.n_values):
            print(f"    n={int(n):>2}  median={result.median[ri, ni]:+.4f}  "
                  f"95% band = [{result.lo[ri, ni]:+.4f}, {result.hi[ri, ni]:+.4f}]"
                  f"  width={result.hi[ri, ni] - result.lo[ri, ni]:.4f}")

    copula_bands = {}
    if h3mod.HIGHLIGHT_N in set(int(n) for n in result.n_values):
        highlight = h3mod.band_at(result, h3mod.HIGHLIGHT_N)
        copula_bands = h3mod.band_at(result, h3mod.HIGHLIGHT_N, scale="copula")
        print(f"\n[h3] === n = {h3mod.HIGHLIGHT_N} band endpoints (headline) ===")
        for r_star, (lo, med, hi) in highlight.items():
            label = h3mod.R_STAR_LABELS.get(round(r_star, 3), "")
            clo, cmed, chi = copula_bands[r_star]
            bands[f"{r_star:.3f}"] = {"lo": lo, "median": med, "hi": hi,
                                      "label": label,
                                      "contains_0.5": bool(lo <= 0.5 <= hi),
                                      "copula_scale": {"lo": clo, "median": cmed,
                                                       "hi": chi}}
            print(f"  r* = {r_star:.3f} ({label or 'n/a'}): "
                  f"95% band = [{lo:.4f}, {hi:.4f}]  median = {med:.4f}  "
                  f"contains 0.5: {lo <= 0.5 <= hi}")
            print(f"    copula scale (unit-variance normal scores): "
                  f"[{clo:.4f}, {chi:.4f}]  median = {cmed:.4f}")
    else:
        print(f"\n[h3] n = {h3mod.HIGHLIGHT_N} not in the requested range; "
              "no headline band printed")

    with rjio.staged_out_dir(final_out, force=args.force) as out:
        paths = h3mod.make_figure(result, out)
        np.savez_compressed(
            out / h3mod.DRAWS_FILE,
            n_values=result.n_values,
            r_stars=result.r_stars,
            measured_r=result.measured_r.astype(np.float32),
            copula_r=result.copula_r.astype(np.float32),
            band_lo=result.lo,
            band_hi=result.hi,
            band_median=result.median,
            pool_policies=np.array(pool_policies),
            pool_episodes=pool_episodes,
        )

        inputs = [rjio.file_input(draws_path)]
        freeze_manifest = ranking_dir / rjio.MANIFEST_NAME
        if freeze_manifest.is_file():
            inputs.append(rjio.file_input(freeze_manifest))

        rjio.write_manifest(
            out,
            inputs=inputs,
            config={
                "command": "h3",
                "ranking": str(ranking_dir),
                "n_values": [int(n) for n in result.n_values],
                "r_stars": [float(r) for r in result.r_stars],
                "n_iter": args.n_iter,
                "seed": args.seed,
                "ci_level": h3mod.CI_LEVEL,
                "forced_overwrite": bool(args.force),
                "pool": "primary+secondary (all policies), sampled without "
                        "replacement weighted by episode count",
                "copula": "bivariate normal on van der Waerden normal scores of "
                          "the bootstrap BT strengths, standardised to exact unit "
                          "variance (row-wise mean 0, population sd 1) so that "
                          "corr(z, e) = r* at every n; plotted r = "
                          "pearson(strengths, evaluator score), copula-scale r = "
                          "pearson(z, evaluator score) stored alongside",
                "scale_decision": "which scale the paper reports is pinned at "
                                  "prereg lock; both are stored here",
            },
            row_counts={
                "pool_policies": len(pool_policies),
                "bootstrap_draws_available": int(pool_draws.shape[0]),
                "iterations_per_cell": args.n_iter,
                "nan_iterations": {
                    f"r*={float(r):.3f}": {int(n): int(result.n_nan[ri, ni])
                                           for ni, n in enumerate(result.n_values)}
                    for ri, r in enumerate(result.r_stars)
                },
            },
            extra={
                "n7_bands": bands,
                "bands_by_n": {
                    f"r*={float(r):.3f}": {
                        int(n): {"lo": float(result.lo[ri, ni]),
                                 "median": float(result.median[ri, ni]),
                                 "hi": float(result.hi[ri, ni])}
                        for ni, n in enumerate(result.n_values)
                    }
                    for ri, r in enumerate(result.r_stars)
                },
            },
        )
    for p in paths:
        print(f"[h3] wrote {final_out / p.name}")
    print(f"[h3] wrote {final_out / h3mod.DRAWS_FILE}")
    print(f"[h3] wrote {final_out / rjio.MANIFEST_NAME}")
    print(f"[h3] elapsed: {time.time() - t0:.1f}s")
    return 0


# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="robojudge.cli",
                                description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    quiet = argparse.ArgumentParser(add_help=False)
    quiet.add_argument("--quiet", action="store_true", help="suppress progress lines")

    force_help = ("overwrite an existing manifest / freeze artifacts in --out "
                  "(refused without this flag, for every command)")

    sp = sub.add_parser("parse", parents=[quiet],
                        help="stream the RoboArena dump into a tidy table")
    sp.add_argument("--dump", required=True, help="dump root (contains evaluation_sessions/)")
    sp.add_argument("--out", required=True, help="run directory to write")
    sp.add_argument("--force", action="store_true", help=force_help)
    sp.set_defaults(func=cmd_parse)

    sr = sub.add_parser("rank", parents=[quiet],
                        help="frozen Bradley-Terry human ranking")
    sr.add_argument("--sessions", required=True, help="sessions.parquet from `parse`")
    sr.add_argument("--out", required=True, help="freeze directory (append-only)")
    sr.add_argument("--force", action="store_true", help=force_help)
    sr.add_argument("--min-episodes", type=int, default=rankmod.DEFAULT_MIN_EPISODES)
    sr.add_argument("--n-bootstrap", type=int, default=rankmod.DEFAULT_N_BOOTSTRAP)
    sr.add_argument("--seed", type=int, default=rankmod.DEFAULT_SEED)
    sr.add_argument("--ridge", type=float, default=rankmod.DEFAULT_RIDGE)
    sr.add_argument("--ridge-sensitivity", action="store_true",
                    help="also re-run the bootstrap at bracketing ridge values "
                         "and record the largest CI-endpoint movement")
    sr.add_argument("--ridge-sensitivity-values", type=float, nargs="+",
                    default=list(rankmod.DEFAULT_RIDGE_SENSITIVITY))
    sr.add_argument("--ridge-sensitivity-draws", type=int,
                    default=rankmod.DEFAULT_RIDGE_SENSITIVITY_DRAWS)
    sr.set_defaults(func=cmd_rank)

    sh = sub.add_parser("h3", parents=[quiet],
                        help="H3 n-sensitivity simulation + figure")
    sh.add_argument("--ranking", required=True, help="freeze directory from `rank`")
    sh.add_argument("--out", required=True, help="run directory to write")
    sh.add_argument("--force", action="store_true", help=force_help)
    sh.add_argument("--n-min", type=int, default=min(h3mod.DEFAULT_N_VALUES))
    sh.add_argument("--n-max", type=int, default=max(h3mod.DEFAULT_N_VALUES))
    sh.add_argument("--n-iter", type=int, default=h3mod.DEFAULT_N_ITER)
    sh.add_argument("--seed", type=int, default=h3mod.DEFAULT_SEED)
    sh.add_argument("--r-star", type=float, nargs="+", default=list(h3mod.DEFAULT_R_STARS))
    sh.set_defaults(func=cmd_h3)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
