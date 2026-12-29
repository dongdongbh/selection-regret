"""Which audit episodes did RoboReward already train on?

RoboReward's own dataset (``teetone/RoboReward``) is built partly *from
RoboArena*.  The paper says so: "We aggregate real-robot videos from two
primary data sources: the Open X-Embodiment dataset (OXE) ... and RoboArena
(Atreya et al., 2025) evaluation data" (§4.1), with a RoboArena split of
7,337 train / 1,000 val / 1,000 test rows (Table 4).

Those rows keep RoboArena's own filenames, ``<session-uuid>_<SLOT>_<view>.mp4``,
so the overlap with our audit set can be computed exactly, on the CPU, without
downloading a single video: only the three ``metadata.jsonl`` files are needed.

This is not a side note.  A reward model that was fine-tuned on a quarter of
the episodes it is being audited on is not in the same position as a general
VLM judge that has never seen them, and the audit has to say so and measure
both subsets.  Measuring it is cheap; the run directory records it next to the
scores.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

#: RoboArena rows inside the RoboReward dataset keep the original filename
FILE_RE = re.compile(r"robo_arena/([0-9a-f-]{36})_([A-G])_([A-Za-z0-9]+)\.mp4$")

SPLITS = ("train", "val", "test")
DATASET_REPO = "teetone/RoboReward"
METADATA_FILES = tuple(f"{s}/metadata.jsonl" for s in SPLITS)


def parse_metadata(path: str | Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Map ``(session_uuid, slot)`` -> one row, for the RoboArena rows only."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            m = FILE_RE.match(row.get("file_name", ""))
            if not m:
                continue
            key = (m.group(1), m.group(2))
            out.setdefault(key, {"views": [], "reward": row.get("reward"),
                                 "task": row.get("task")})
            out[key]["views"].append(m.group(3))
    return out


def fetch_metadata(cache_dir: str | Path | None = None) -> dict[str, Path]:
    """Download the three ``metadata.jsonl`` files (a few MB, no videos)."""
    from huggingface_hub import hf_hub_download

    paths: dict[str, Path] = {}
    for split, name in zip(SPLITS, METADATA_FILES):
        paths[split] = Path(hf_hub_download(
            DATASET_REPO, name, repo_type="dataset",
            cache_dir=str(cache_dir) if cache_dir else None))
    return paths


def overlap(audit_episodes: Iterable[tuple[str, str, str]],
            metadata_paths: Mapping[str, str | Path]) -> dict[str, Any]:
    """Compare the audit episode set against RoboReward's own splits.

    ``audit_episodes`` yields ``(session_id, slot, policy)``.
    """
    audit = {(sid, slot): policy for sid, slot, policy in audit_episodes}
    per_split = {s: set(parse_metadata(p)) for s, p in metadata_paths.items()}
    union: set[tuple[str, str]] = set().union(*per_split.values()) if per_split else set()

    def _summarise(theirs: set[tuple[str, str]]) -> dict[str, Any]:
        hit = theirs & set(audit)
        by_policy: dict[str, int] = {}
        for key in hit:
            by_policy[audit[key]] = by_policy.get(audit[key], 0) + 1
        return {
            "their_rollouts": len(theirs),
            "overlapping_episodes": len(hit),
            "fraction_of_audit_set": round(len(hit) / len(audit), 4) if audit else 0.0,
            "overlapping_sessions": len({k[0] for k in hit}),
            "by_policy": dict(sorted(by_policy.items(), key=lambda kv: -kv[1])),
        }

    totals: dict[str, int] = {}
    for _, policy in [(k, v) for k, v in audit.items()]:
        totals[policy] = totals.get(policy, 0) + 1

    result: dict[str, Any] = {
        "audit_episodes": len(audit),
        "audit_sessions": len({k[0] for k in audit}),
        "episodes_per_policy": dict(sorted(totals.items(), key=lambda kv: -kv[1])),
        "per_split": {s: _summarise(v) for s, v in per_split.items()},
        "union_of_splits": _summarise(union),
        "source": {
            "dataset": DATASET_REPO,
            "files": list(METADATA_FILES),
            "matched_on": "robo_arena/<session-uuid>_<SLOT>_<view>.mp4",
        },
    }
    u = result["union_of_splits"]
    rates = {}
    for policy, n in totals.items():
        rates[policy] = round(u["by_policy"].get(policy, 0) / n, 4) if n else 0.0
    result["contamination_rate_per_policy"] = dict(
        sorted(rates.items(), key=lambda kv: -kv[1]))
    result["affects"] = ["roboreward_4b", "roboreward_8b"]
    result["note"] = (
        "These episodes are IN RoboReward's own dataset.  Judges outside the "
        "RoboReward family are not affected by this particular overlap (their "
        "base models may still have seen public data, which this check does "
        "not measure).  Report tau on the clean subset alongside tau on the "
        "full set for every judge."
    )
    return result


def clean_episode_ids(audit_episodes: Iterable[tuple[str, str, str]],
                      metadata_paths: Mapping[str, str | Path]) -> list[str]:
    """Episode ids NOT present in any RoboReward split."""
    theirs: set[tuple[str, str]] = set()
    for p in metadata_paths.values():
        theirs |= set(parse_metadata(p))
    return [f"{sid}:{slot}" for sid, slot, _ in audit_episodes
            if (sid, slot) not in theirs]
