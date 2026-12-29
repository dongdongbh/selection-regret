"""The episode index: what a judge is asked to score, and in what order.

An **episode** is one policy rollout inside one evaluation session: the pair
``(session_id, slot)`` with ``slot`` in ``{"A", "B"}``.  Those are the two
rollouts a human compared double-blind, so they are the only rollouts that can
enter the ranking.  The episode id is ``"<session_id>:<slot>"``.

Nothing here reads a video.  It reads the parsed session table
(``sessions.parquet``) written by ``robojudge.cli parse``, picks each episode's
camera view by the frozen view rule, and produces a deterministic, hashable
list.  The list is then cut into contiguous **shards** of a fixed size, which
is what maps one-to-one onto HTCondor submit files on the lab GPU pool: one shard is
one independent, resumable job.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import pyarrow.parquet as pq

from .. import io as rjio

#: the 7 policies with >= 600 episodes, frozen on 2026-08-02 (prereg §2/§4).
#: Kept as data, not as a rule to re-derive, so the judge arms can never end up
#: scoring a different policy set than the frozen human ranking used.
PRIMARY_POLICIES: tuple[str, ...] = (
    "pi0_droid",
    "paligemma_fast_specialist_droid",
    "paligemma_fast_droid",
    "paligemma_vq_droid",
    "paligemma_diffusion_droid",
    "pi0_fast_droid",
    "paligemma_binning_droid",
)

SLOTS = ("A", "B")

#: filename of the video whose suffix names the camera, e.g. ``..._video_wrist.mp4``
_VIEW_RE = re.compile(r"_video_([A-Za-z0-9]+)\.mp4$")

EPISODES_FILE = "episodes.jsonl"
SHARDS_FILE = "shards.json"


@dataclass(frozen=True)
class Episode:
    """One rollout to be scored.  Paths are relative to the dump root."""

    episode_id: str
    session_id: str
    slot: str
    policy: str
    instruction: str
    #: the view chosen by the judge's view rule, e.g. "right"
    view: str
    #: dump-relative path of that view's mp4
    video: str
    #: every view present for this episode, view -> dump-relative path
    videos_by_view: dict[str, str]
    #: RoboArena's own labels, carried for the A3/A4 arms and for diagnostics.
    #: They are NEVER shown to a judge.
    duration: float | None
    binary_success: float | None
    partial_success: float | None
    #: the human preference recorded for the session ("A", "B" or "TIE").
    #: Carried so a shard is self-describing; the aggregation step reads it
    #: from the frozen session table, not from here.
    session_preference: str
    #: the other side's policy in this session
    opponent_policy: str
    both_in_primary_set: bool

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def view_of(path: str) -> str:
    m = _VIEW_RE.search(path)
    return m.group(1).lower() if m else "unknown"


def pick_view(videos_by_view: dict[str, str], priority: Sequence[str]) -> str | None:
    """First view in ``priority`` that this episode actually has."""
    for v in priority:
        if v in videos_by_view:
            return v
    return None


def _load_columns(sessions_path: str | Path) -> dict[str, list[Any]]:
    table = pq.read_table(sessions_path)
    names = ("session_id", "policy_a", "policy_b", "preference",
             "language_instruction", "a_videos", "b_videos",
             "a_duration", "b_duration", "a_binary_success", "b_binary_success",
             "a_partial_success", "b_partial_success")
    return {n: table.column(n).to_pylist() for n in names}


def build_index(sessions_path: str | Path, *,
                view_priority: Sequence[str],
                primary_only: bool = True,
                policies: Iterable[str] | None = None) -> tuple[list[Episode], dict[str, Any]]:
    """Build the deterministic episode list plus its counts.

    ``primary_only`` keeps only sessions where BOTH compared policies are in
    :data:`PRIMARY_POLICIES`.  That is the set the frozen human ranking was fit
    on, so it is the default for every hypothesis in the pre-registration.
    """
    cols = _load_columns(sessions_path)
    primary = set(policies) if policies is not None else set(PRIMARY_POLICIES)

    episodes: list[Episode] = []
    stats: dict[str, Any] = {
        "sessions_in_table": len(cols["session_id"]),
        "sessions_kept": 0,
        "sessions_dropped_not_primary": 0,
        "episodes": 0,
        "episodes_per_policy": {},
        "view_chosen": {},
        "views_available": {},
        "episodes_without_any_view": 0,
        "episodes_missing_instruction": 0,
    }

    for i, sid in enumerate(cols["session_id"]):
        pa, pb = cols["policy_a"][i], cols["policy_b"][i]
        both = pa in primary and pb in primary
        if primary_only and not both:
            stats["sessions_dropped_not_primary"] += 1
            continue
        stats["sessions_kept"] += 1
        instruction = cols["language_instruction"][i] or ""
        if not instruction:
            stats["episodes_missing_instruction"] += 2
        for slot in SLOTS:
            low = slot.lower()
            vids = cols[f"{low}_videos"][i] or []
            by_view: dict[str, str] = {}
            for v in vids:
                by_view.setdefault(view_of(v), v)
            key = ",".join(sorted(by_view))
            stats["views_available"][key] = stats["views_available"].get(key, 0) + 1
            view = pick_view(by_view, view_priority)
            if view is None:
                stats["episodes_without_any_view"] += 1
                continue
            stats["view_chosen"][view] = stats["view_chosen"].get(view, 0) + 1
            policy = pa if slot == "A" else pb
            other = pb if slot == "A" else pa
            episodes.append(Episode(
                episode_id=f"{sid}:{slot}",
                session_id=sid,
                slot=slot,
                policy=policy,
                instruction=instruction,
                view=view,
                video=by_view[view],
                videos_by_view=dict(sorted(by_view.items())),
                duration=cols[f"{low}_duration"][i],
                binary_success=cols[f"{low}_binary_success"][i],
                partial_success=cols[f"{low}_partial_success"][i],
                session_preference=cols["preference"][i],
                opponent_policy=other,
                both_in_primary_set=both,
            ))
            stats["episodes_per_policy"][policy] = (
                stats["episodes_per_policy"].get(policy, 0) + 1)

    # deterministic order: session id, then slot.  Never depends on file-system
    # order, so the same shard number means the same episodes on every machine.
    episodes.sort(key=lambda e: (e.session_id, e.slot))
    stats["episodes"] = len(episodes)
    stats["episodes_per_policy"] = dict(
        sorted(stats["episodes_per_policy"].items(), key=lambda kv: (-kv[1], kv[0])))
    stats["views_available"] = dict(sorted(stats["views_available"].items()))
    stats["view_chosen"] = dict(sorted(stats["view_chosen"].items()))
    return episodes, stats


def index_digest(episodes: Sequence[Episode]) -> str:
    """Order-sensitive digest of the episode list (id + chosen video)."""
    payload = "".join(f"{e.episode_id}\t{e.video}\n" for e in episodes)
    return rjio.sha256_bytes(payload.encode("utf-8"))


def shard_bounds(n: int, shard_size: int) -> list[tuple[int, int]]:
    """Contiguous ``[start, stop)`` bounds, last shard may be short."""
    if shard_size <= 0:
        raise ValueError("shard_size must be positive")
    return [(s, min(s + shard_size, n)) for s in range(0, n, shard_size)]


def shard_name(k: int) -> str:
    return f"shard-{k:05d}"


def write_index(out_dir: str | Path, episodes: Sequence[Episode],
                shard_size: int) -> dict[str, Any]:
    """Write ``episodes.jsonl`` + ``shards.json`` into an already-created dir."""
    out = Path(out_dir)
    with open(out / EPISODES_FILE, "w", encoding="utf-8") as fh:
        for e in episodes:
            fh.write(e.to_json() + "\n")
    bounds = shard_bounds(len(episodes), shard_size)
    shards = {
        "shard_size": shard_size,
        "n_shards": len(bounds),
        "index_digest": index_digest(episodes),
        "shards": [
            {"k": k, "name": shard_name(k), "start": s, "stop": t,
             "n_episodes": t - s,
             "first_episode_id": episodes[s].episode_id,
             "last_episode_id": episodes[t - 1].episode_id}
            for k, (s, t) in enumerate(bounds)
        ],
    }
    (out / SHARDS_FILE).write_text(json.dumps(shards, indent=2) + "\n")
    return shards


def read_index(index_dir: str | Path) -> tuple[list[Episode], dict[str, Any]]:
    d = Path(index_dir)
    episodes = []
    with open(d / EPISODES_FILE, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                episodes.append(Episode(**json.loads(line)))
    shards = json.loads((d / SHARDS_FILE).read_text())
    got = index_digest(episodes)
    if got != shards["index_digest"]:
        raise ValueError(
            f"{d}: episodes.jsonl digest {got} does not match shards.json "
            f"{shards['index_digest']} -- the index was edited after it was written"
        )
    return episodes, shards


def episode_video_path(dump_root: str | Path, episode: Episode,
                       view: str | None = None) -> Path:
    rel = episode.video if view is None else episode.videos_by_view[view]
    return Path(dump_root) / rel
