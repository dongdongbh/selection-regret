"""Shared loading and bootstrap machinery for the review analyses.

The one rule this module lives by: the campaign's resampling stream is
reproduced *exactly*, so a number computed here is the number the campaign
would have printed.  ``paired_bootstrap_agreement`` seeds a fresh
``default_rng(20260802)`` per arm and draws ``sel = rng.integers(0, n, n)``
once per draw.  Arms that share an identical paired-session index therefore
share an identical resample sequence, which is what makes a *joint* pass over
several arms legitimate: it is not an approximation of the campaign, it is the
same draws.

Kendall's tau is recomputed from the fitted log-strengths rather than by
calling scipy 10,000 times per arm.  With 7 policies and continuous strengths
there are no ties, so tau-b collapses to (concordant - discordant) / 21.
:func:`check_tau_matches_scipy` asserts that equality before anything is read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from .. import ranking as rankmod
from ..judge import aggregate as aggmod
from ..judge import episodes as epmod
from ..judge import runner as runmod

REPO = Path(__file__).resolve().parents[3]
POLICIES: list[str] = list(epmod.PRIMARY_POLICIES)
N_POLICIES = len(POLICIES)
N_PAIRS = N_POLICIES * (N_POLICIES - 1) // 2  # 21

SESSIONS_PARQUET = REPO / "runs/parse/dev/sessions.parquet"
INDEX_DIR = REPO / "runs/judge/2026-08-08/index"
CLEAN_IDS = REPO / "runs/judge/2026-08-08/contamination/clean_episode_ids.txt"
CAMPAIGN_AGREEMENT = REPO / "runs/judge/full-2026-08/agreement/agreement.json"

SEED = aggmod.SEED           # 20260802
N_BOOTSTRAP = aggmod.N_BOOTSTRAP  # 10,000
RIDGE = aggmod.RIDGE
CI_LEVEL = aggmod.CI_LEVEL

#: parse_status values the widened rule D1 accepts but the locked regex does not
TAG_BARE = "ok_tag_bare"


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


@dataclass
class SessionTable:
    """The audit sessions, in the exact order ``judge aggregate`` uses them."""

    rows: list[tuple[str, str, str, str]]   # (session_id, policy_a, policy_b, preference)
    meta: dict[str, list[Any]]              # every parquet column, same row order

    @property
    def triples(self) -> list[tuple[str, str, str]]:
        return [(s, a, b) for s, a, b, _ in self.rows]

    @property
    def session_ids(self) -> list[str]:
        return [s for s, _, _, _ in self.rows]

    def human(self) -> aggmod.InducedPreferences:
        return aggmod.human_preferences_from_sessions(self.rows)


def load_sessions(sessions_path: Path = SESSIONS_PARQUET,
                  index_dir: Path = INDEX_DIR) -> SessionTable:
    """Audit sessions only, ordered exactly as ``cmd_aggregate`` orders them."""
    eps, _ = epmod.read_index(str(index_dir))
    keep = {e.session_id for e in eps}
    table = pq.read_table(str(sessions_path))
    cols = {name: table.column(name).to_pylist() for name in table.schema.names}
    sel = [i for i, s in enumerate(cols["session_id"]) if s in keep]
    meta = {name: [vals[i] for i in sel] for name, vals in cols.items()}
    rows = list(zip(meta["session_id"], meta["policy_a"], meta["policy_b"],
                    meta["preference"]))
    return SessionTable(rows=rows, meta=meta)


def read_clean_ids(path: Path = CLEAN_IDS) -> set[str]:
    return {ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()}


def arm_scores(tag: str, judge: str, arm: str, *,
               runs_root: Path | None = None,
               locked_regex: bool = False,
               clean_ids: Iterable[str] | None = None
               ) -> tuple[dict[str, float | None], dict[str, Any]]:
    """One judge-arm's episode scores, with the two optional restrictions.

    ``locked_regex`` re-derives the pre-D1 view: a row rescued by the widened
    tag rule becomes unparseable again.  ``clean_ids`` applies lock item 6.
    Both are recoverable from the stored rows with no GPU, which is exactly
    what deviation D1 promised.
    """
    root = Path(runs_root) if runs_root else (REPO / "runs")
    scores, stats = runmod.collect_scores(root, tag, judge, arm)
    stats = dict(stats)
    if locked_regex:
        base = root / "judge" / tag / judge / arm
        rescued = 0
        for shard in sorted(base.glob("shard-*")):
            if not (shard / "manifest.json").is_file():
                continue
            with open(shard / "scores.jsonl", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("parse_status") == TAG_BARE:
                        scores[row["episode_id"]] = None
                        rescued += 1
        stats["parse_failed"] = stats.get("parse_failed", 0) + rescued
        stats["parse_ok_tag_bare"] = 0
        stats["parse_rule"] = "locked regex only (pre-D1)"
    if clean_ids is not None:
        scores = aggmod.restrict_scores(scores, clean_ids)
        stats["rows"] = len(scores)
        stats["parse_failed"] = sum(1 for v in scores.values() if v is None)
    return scores, stats


def arm_preferences(scores: Mapping[str, float | None],
                    sessions: SessionTable) -> aggmod.InducedPreferences:
    return aggmod.induce_preferences(scores, sessions.triples)


# ---------------------------------------------------------------------------
# Kendall tau straight from log-strengths
# ---------------------------------------------------------------------------

_IU = np.triu_indices(N_POLICIES, k=1)


@lru_cache(maxsize=None)
def _pair_index(n_policies: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Upper-triangle pair index and pair count for ``n_policies`` policies."""
    iu = np.triu_indices(n_policies, k=1)
    return iu[0], iu[1], n_policies * (n_policies - 1) // 2


def tau_rows(a: np.ndarray, b: np.ndarray,
             n_policies: int = N_POLICIES) -> np.ndarray:
    """Kendall tau per row of two ``(D, K)`` strength arrays.

    Equivalent to ``scipy.stats.kendalltau`` when neither row has tied values,
    which is the case for Bradley-Terry log-strengths.  Rows with any tie in
    either input return NaN rather than a quietly wrong number.

    ``n_policies`` is the width ``K`` of the strength arrays.  It defaults to
    the RoboJudge roster size so existing callers are unchanged; the
    horizon-calibration work passes its own 8-12 policy count.
    """
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(b, dtype=np.float64))
    if a.shape[1] != n_policies or b.shape[1] != n_policies:
        raise ValueError(f"tau_rows: inputs are width {a.shape[1]}/{b.shape[1]} "
                         f"but n_policies={n_policies}")
    i0, i1, n_pairs = _pair_index(int(n_policies))
    da = np.sign(a[:, i0] - a[:, i1])
    db = np.sign(b[:, i0] - b[:, i1])
    tau = (da * db).sum(axis=1) / n_pairs
    bad = (da == 0).any(axis=1) | (db == 0).any(axis=1)
    tau[bad] = np.nan
    return tau


def spearman_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman rho per row, for the same ``(D, K)`` shape as :func:`tau_rows`."""
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(b, dtype=np.float64))
    ra = a.argsort(axis=1).argsort(axis=1).astype(np.float64)
    rb = b.argsort(axis=1).argsort(axis=1).astype(np.float64)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    num = (ra * rb).sum(axis=1)
    den = np.sqrt((ra * ra).sum(axis=1) * (rb * rb).sum(axis=1))
    return num / den


def check_tau_matches_scipy(rng_seed: int = 0, n_checks: int = 200) -> None:
    """Assert the closed form equals scipy on random strength vectors."""
    from scipy import stats as sps
    rng = np.random.default_rng(rng_seed)
    a = rng.normal(size=(n_checks, N_POLICIES))
    b = rng.normal(size=(n_checks, N_POLICIES))
    mine = tau_rows(a, b)
    theirs = np.array([sps.kendalltau(a[i], b[i]).statistic for i in range(n_checks)])
    assert np.allclose(mine, theirs, atol=1e-12), "tau_rows disagrees with scipy"
    mine_r = spearman_rows(a, b)
    theirs_r = np.array([sps.spearmanr(a[i], b[i]).statistic for i in range(n_checks)])
    assert np.allclose(mine_r, theirs_r, atol=1e-12), "spearman_rows disagrees with scipy"


# ---------------------------------------------------------------------------
# the joint paired bootstrap
# ---------------------------------------------------------------------------


@dataclass
class ArmSpec:
    """One row of the analysis: a label plus its induced preferences."""

    label: str
    induced: aggmod.InducedPreferences
    stats: dict[str, Any]


@dataclass
class GroupResult:
    """One joint bootstrap over arms that share a paired-session index."""

    labels: list[str]
    session_ids: list[str]          # the paired sessions, in comparison order
    human_point: np.ndarray         # (K,)
    human_draws: np.ndarray         # (D, K)
    arm_point: dict[str, np.ndarray]
    arm_draws: dict[str, np.ndarray]
    n_sessions: int
    n_draws: int
    seed: int


def _aligned(human: aggmod.InducedPreferences,
             judge: aggmod.InducedPreferences) -> tuple[list[int], list[int]]:
    """The index alignment ``paired_bootstrap_agreement`` computes internally."""
    keep = set(judge.session_ids)
    idx = [i for i, s in enumerate(human.session_ids) if s in keep]
    order = {s: i for i, s in enumerate(judge.session_ids)}
    j_idx = [order[human.session_ids[i]] for i in idx]
    return idx, j_idx


def group_key(human: aggmod.InducedPreferences,
              judge: aggmod.InducedPreferences) -> tuple[str, ...]:
    """Arms with the same key share an identical resample stream."""
    idx, _ = _aligned(human, judge)
    return tuple(human.session_ids[i] for i in idx)


def group_bootstrap(human: aggmod.InducedPreferences, arms: Sequence[ArmSpec], *,
                    n_draws: int = N_BOOTSTRAP, seed: int = SEED,
                    ridge: float = RIDGE,
                    draw_slice: tuple[int, int] | None = None,
                    clusters: Mapping[str, Any] | None = None) -> GroupResult:
    """Refit the human ranking and every arm on one shared session resample.

    Every arm must share the same paired-session index (checked, not assumed).
    ``draw_slice`` restricts the *work* to a half-open range of draws while
    still advancing the random stream over all of them, so a run split across
    processes produces exactly the draws a single process would.

    With ``clusters`` (session_id -> cluster label) the unit of resampling
    becomes the cluster: clusters are drawn with replacement, and every session
    of a drawn cluster comes with it.  The number of sessions therefore varies
    from draw to draw, which is the honest consequence of unequal clusters.
    Without it the unit is the session, exactly as in the campaign.
    """
    if not arms:
        raise ValueError("no arms")
    keys = {a.label: group_key(human, a.induced) for a in arms}
    ref = keys[arms[0].label]
    for a in arms[1:]:
        if keys[a.label] != ref:
            raise ValueError(f"{a.label} does not share the paired-session index "
                             f"of {arms[0].label}; put it in its own group")

    idx, _ = _aligned(human, arms[0].induced)
    h = rankmod.build_comparisons(
        [human.policy_a[i] for i in idx], [human.policy_b[i] for i in idx],
        [human.preference[i] for i in idx], POLICIES)
    j_cmp: dict[str, rankmod.Comparisons] = {}
    for a in arms:
        _, j_idx = _aligned(human, a.induced)
        j_cmp[a.label] = rankmod.build_comparisons(
            [a.induced.policy_a[i] for i in j_idx],
            [a.induced.policy_b[i] for i in j_idx],
            [a.induced.preference[i] for i in j_idx], POLICIES)

    h_point = rankmod.bt_log_strengths(rankmod.win_matrix(h), ridge=ridge)
    j_point = {k: rankmod.bt_log_strengths(rankmod.win_matrix(v), ridge=ridge)
               for k, v in j_cmp.items()}

    lo, hi = draw_slice if draw_slice else (0, n_draws)
    width = hi - lo
    h_draws = np.full((width, N_POLICIES), np.nan)
    a_draws = {k: np.full((width, N_POLICIES), np.nan) for k in j_cmp}

    rng = np.random.default_rng(seed)
    n = h.n_sessions
    paired_ids = [human.session_ids[i] for i in idx]
    flat = starts = lens = None
    n_clusters = 0
    if clusters is not None:
        by_cluster: dict[Any, list[int]] = {}
        for pos, sid in enumerate(paired_ids):
            by_cluster.setdefault(clusters[sid], []).append(pos)
        groups_ = [v for _, v in sorted(by_cluster.items(), key=lambda kv: str(kv[0]))]
        n_clusters = len(groups_)
        flat = np.concatenate([np.asarray(g, dtype=np.int64) for g in groups_])
        lens = np.array([len(g) for g in groups_], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])

    for d in range(n_draws):
        if flat is None:
            sel = rng.integers(0, n, size=n)
        else:
            pick = rng.integers(0, n_clusters, size=n_clusters)
            L = lens[pick]
            out_start = np.concatenate([[0], np.cumsum(L)[:-1]])
            which = np.repeat(np.arange(pick.size), L)
            sel = flat[starts[pick][which]
                       + (np.arange(int(L.sum())) - out_start[which])]
        if not (lo <= d < hi):
            continue
        w = d - lo
        h_draws[w] = rankmod.bt_log_strengths(rankmod.win_matrix(h, sel),
                                              ridge=ridge, init=h_point)
        for k, cmpk in j_cmp.items():
            a_draws[k][w] = rankmod.bt_log_strengths(
                rankmod.win_matrix(cmpk, sel), ridge=ridge, init=j_point[k])

    return GroupResult(
        labels=[a.label for a in arms],
        session_ids=[human.session_ids[i] for i in idx],
        human_point=h_point, human_draws=h_draws,
        arm_point=j_point, arm_draws=a_draws,
        n_sessions=n, n_draws=n_draws, seed=seed)


# ---------------------------------------------------------------------------
# small statistics helpers
# ---------------------------------------------------------------------------


def percentile_ci(values: np.ndarray, level: float = CI_LEVEL) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (float("nan"), float("nan"))
    q = 100.0 * (1.0 - level) / 2.0
    return (float(np.percentile(v, q)), float(np.percentile(v, 100.0 - q)))


def wilson_ci(successes: float, n: int, level: float = CI_LEVEL) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    from scipy import stats as sps
    if n <= 0:
        return (float("nan"), float("nan"))
    z = float(sps.norm.ppf(1.0 - (1.0 - level) / 2.0))
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def top1(theta: np.ndarray) -> str:
    return POLICIES[int(np.argmax(np.asarray(theta)))]


def top1_rows(draws: np.ndarray) -> np.ndarray:
    """Index of the top-1 policy per draw."""
    return np.asarray(draws).argmax(axis=1)


# ---------------------------------------------------------------------------
# output plumbing
# ---------------------------------------------------------------------------

REVIEW_ROOT = REPO / "runs/review/20260901"


def out_dir(analysis: str) -> Path:
    d = REVIEW_ROOT / analysis
    d.mkdir(parents=True, exist_ok=True)
    return d


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    esc = lambda c: "" if c is None else str(c).replace("|", "\\|")  # noqa: E731
    out = ["| " + " | ".join(esc(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(out)


def fmt(x: float | None, n: int = 3, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def write_outputs(analysis: str, *, markdown: str, payload: Mapping[str, Any],
                  inputs: Sequence[Path], config: Mapping[str, Any],
                  row_counts: Mapping[str, Any]) -> Path:
    """Table + JSON + manifest.  An artifact without a manifest is not evidence."""
    from .. import io as rjio
    d = out_dir(analysis)
    (d / f"{analysis}.md").write_text(markdown.rstrip() + "\n")
    (d / f"{analysis}.json").write_text(
        json.dumps(payload, indent=2, default=_jsonable) + "\n")
    rjio.write_manifest(
        d,
        inputs=[rjio.file_input(p) for p in inputs if Path(p).is_file()],
        config={"analysis": analysis, "seed": SEED, "n_bootstrap": N_BOOTSTRAP,
                "ridge": RIDGE, "ci_level": CI_LEVEL, "policies": POLICIES,
                **dict(config)},
        row_counts=dict(row_counts),
    )
    return d


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)
