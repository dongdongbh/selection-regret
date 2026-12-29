"""Shared loading for the 2026-09-07 review analyses A1-A4.

Nothing new is invented here.  The bootstrap stream, the Bradley-Terry fit, the
induced-preference rule and the cluster definitions are the ones already used by
the 2026-09-01 round; this module only points their output at a new directory
and adds the two things that round did not need: RoboArena's own human scores as
an evaluator arm, and a cluster bootstrap for a plain session-level mean.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

from robojudge.review import core as C  # noqa: E402
import review_a4 as A4                  # noqa: E402  (norm_site / norm_person / units)

#: this round's outputs; `core.out_dir` reads this global, so reassigning it
#: redirects every write without touching the library.
C.REVIEW_ROOT = REPO / "runs/review2-2026-09-07"

EPISODE_INDEX = C.INDEX_DIR / "episodes.jsonl"

#: pairwise credit weights, the campaign's tie rule read pairwise
W = {"A": 1.0, "TIE": 0.5, "B": 0.0}

#: the six registered judges, exactly as the headline table lists them
JUDGES: dict[str, tuple[str, str, str]] = {
    "roboreward_4b/video":     ("full-2026-08", "roboreward_4b", "video"),
    "roboreward_8b/video":     ("full-2026-08", "roboreward_8b", "video"),
    "cosmos_reason2_8b/video": ("full-2026-08", "cosmos_reason2_8b", "video"),
    "qwen25vl_7b/video":       ("full-2026-08", "qwen25vl_7b", "video"),
    "internvl3_8b/video":      ("full-2026-08", "internvl3_8b", "video"),
    "siglip2_b16/video":       ("full-2026-08", "siglip2_b16", "video"),
}


def index_field(field: str) -> dict[str, float | None]:
    """One per-episode column of the frozen index, keyed `<session_id>:<slot>`.

    This is where RoboArena's own human labels live at episode granularity: the
    index was built from each session's `metadata.yaml`, whose `policies.<slot>`
    block carries `binary_success`, `partial_success` and `duration`.
    """
    out: dict[str, float | None] = {}
    with open(EPISODE_INDEX, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["episode_id"]] = r.get(field)
    return out


def human_labels(st) -> dict[str, str]:
    """session_id -> the rater's own A / B / TIE preference."""
    return dict(zip(st.session_ids, [p for _, _, _, p in st.rows]))


def credit(induced, human: Mapping[str, str]) -> np.ndarray:
    """`1 - |w_human - w_arm|` per session, the pairwise reading of ties-as-half."""
    hj = np.array([W[human[s]] for s in induced.session_ids])
    jj = np.array([W[p] for p in induced.preference])
    return 1.0 - np.abs(hj - jj)


def cluster_positions(session_ids: Sequence[str],
                      clusters: Mapping[str, Any] | None) -> list[np.ndarray]:
    """Session positions grouped by cluster; one group per session if None."""
    if clusters is None:
        return [np.array([i]) for i in range(len(session_ids))]
    by: dict[Any, list[int]] = {}
    for i, s in enumerate(session_ids):
        by.setdefault(clusters[s], []).append(i)
    return [np.asarray(v, dtype=np.int64)
            for _, v in sorted(by.items(), key=lambda kv: str(kv[0]))]


def cluster_mean_ci(values: np.ndarray, session_ids: Sequence[str],
                    clusters: Mapping[str, Any] | None, *,
                    n_draws: int = 2000, seed: int = C.SEED
                    ) -> tuple[float, float]:
    """Percentile interval for a mean under the named resampling unit.

    A mean of values in {0, 0.5, 1} is not a proportion, so Wilson does not
    apply; and when the unit is a cluster the sessions inside it move together.
    Both facts are handled here and nowhere else.
    """
    groups = cluster_positions(session_ids, clusters)
    rng = np.random.default_rng(seed)
    k = len(groups)
    flat = np.concatenate(groups) if groups else np.array([], dtype=np.int64)
    lens = np.array([len(g) for g in groups], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]) if k else np.array([])
    out = np.empty(n_draws)
    for d in range(n_draws):
        pick = rng.integers(0, k, size=k)
        L = lens[pick]
        out_start = np.concatenate([[0], np.cumsum(L)[:-1]])
        which = np.repeat(np.arange(k), L)
        sel = flat[starts[pick][which] + (np.arange(int(L.sum())) - out_start[which])]
        out[d] = values[sel].mean()
    return C.percentile_ci(out)


def unit_maps(st) -> dict[str, dict[str, Any]]:
    """The cluster maps of the 2026-09-01 round, verbatim (`review_a4.units`)."""
    return A4.units(st)


def ci_str(lo: float, hi: float) -> str:
    """Signed interval, for quantities like tau that carry a direction."""
    return f"[{C.fmt(lo)}, {C.fmt(hi)}]"


def rate_ci(lo: float, hi: float) -> str:
    """Unsigned interval, for rates and accuracies, which cannot be negative."""
    return f"[{C.fmt(lo, sign=False)}, {C.fmt(hi, sign=False)}]"
