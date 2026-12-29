"""The shard runner: one independent, resumable job per shard.

A **shard** is a contiguous block of the episode index (default 64 episodes).
It is the unit of work because that is what maps one-to-one onto an HTCondor
submit file on the lab GPU pool: N shards become N queued jobs, each of which loads
the model once, scores its episodes, writes its own manifest and exits.

Resumability is deliberately boring.  Scores are appended to ``scores.jsonl``
as they are produced.  Restarting a shard reads the ids already in that file
and skips them.  A shard is finished when, and only when, it has a
``manifest.json``; anything without one is an unfinished attempt, never
evidence.

Run directory layout::

    <runs>/judge/<tag>/index/           episodes.jsonl, shards.json, manifest.json
    <runs>/judge/<tag>/<judge>/<arm>/shard-00007/scores.jsonl
    <runs>/judge/<tag>/<judge>/<arm>/shard-00007/manifest.json
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .. import io as rjio
from . import backends as backmod
from . import media as mediamod
from . import prompts as promptmod
from .episodes import Episode, episode_video_path, shard_name
from .spec import JudgeSpec, Roster, roster_fingerprint

SCORES_FILE = "scores.jsonl"
INDEX_DIRNAME = "index"


def shard_dir(runs_root: str | Path, tag: str, judge_id: str, arm: str,
              k: int) -> Path:
    return Path(runs_root) / "judge" / tag / judge_id / arm / shard_name(k)


def index_dir(runs_root: str | Path, tag: str) -> Path:
    return Path(runs_root) / "judge" / tag / INDEX_DIRNAME


def already_scored(path: str | Path) -> set[str]:
    """Episode ids already present in a (possibly partial) scores file."""
    p = Path(path)
    if not p.is_file():
        return set()
    done: set[str] = set()
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["episode_id"])
            except (json.JSONDecodeError, KeyError):
                # a torn last line from a killed job: ignore it, the episode
                # will simply be scored again
                continue
    return done


def environment_record() -> dict[str, Any]:
    """What ran this, so two clusters' outputs can be told apart."""
    rec: dict[str, Any] = {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "condor_cluster_id": os.environ.get("_CONDOR_CLUSTER_ID"),
        "condor_proc_id": os.environ.get("_CONDOR_PROC_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "hf_home": os.environ.get("HF_HOME"),
        "rj_dump": os.environ.get("RJ_DUMP"),
    }
    try:
        import torch
        rec["torch"] = torch.__version__
        rec["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            rec["gpus"] = [torch.cuda.get_device_name(i)
                           for i in range(torch.cuda.device_count())]
            rec["gpu_total_memory_gb"] = [
                round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)
                for i in range(torch.cuda.device_count())]
    except Exception:
        rec["torch"] = None
    try:
        import transformers
        rec["transformers"] = transformers.__version__
    except Exception:
        rec["transformers"] = None
    return rec


@dataclass
class PreparedRequest:
    prompt: promptmod.BuiltPrompt
    media_record: dict[str, Any] | None


def prepare(spec: JudgeSpec, roster: Roster, episode: Episode, arm: str,
            dump_root: str | Path, *, decode: bool = True,
            configs: str | None = None) -> PreparedRequest:
    """Build one request, decoding pixels only when the arm needs them.

    The blind arm never touches a video file: that is enforced here, not by
    convention, so a blind run cannot accidentally see pixels.
    """
    if arm in promptmod.TEXT_ONLY_ARMS:
        prompt = promptmod.build(spec, episode, arm, configs=configs)
        return PreparedRequest(prompt, None)

    path = episode_video_path(dump_root, episode)
    if spec.video_input == "native":
        record: dict[str, Any] | None = None
        if decode:
            info = mediamod.probe(path)
            record = {
                "video": str(path),
                "clip_frames": info.n_frames,
                "clip_duration_s": round(info.duration_s, 4),
                "clip_fps": round(info.fps, 4),
                "clip_size": [info.width, info.height],
                "clip_codec": info.codec,
                "native_plan": mediamod.native_frame_plan(
                    info,
                    fps=float(spec.video_kwargs.get("fps", 1.0)),
                    min_frames=spec.video_kwargs.get("min_frames"),
                    max_frames=spec.video_kwargs.get("max_frames"),
                ),
            }
        prompt = promptmod.build(spec, episode, arm, video_path=str(path),
                                 configs=configs, media=record)
        return PreparedRequest(prompt, record)

    if spec.video_input == "frames":
        sampled = mediamod.sample_frames(path, int(spec.n_frames or 1))
        record = sampled.record()
        if arm == "first_frame":
            frames = sampled.frames[:1]
        elif arm == "shuffled":
            import numpy as np
            rng = np.random.default_rng(promptmod.SHUFFLE_SEED)
            order = rng.permutation(len(sampled.frames))
            frames = [sampled.frames[i] for i in order]
            record["shuffle_order"] = [int(i) for i in order]
        else:
            frames = sampled.frames
        prompt = promptmod.build(spec, episode, arm, frames=frames,
                                 configs=configs, media=record)
        return PreparedRequest(prompt, record)

    raise ValueError(f"judge {spec.id}: unsupported video_input "
                     f"{spec.video_input!r}")


def run_shard(*, roster: Roster, spec: JudgeSpec, arm: str,
              episodes: Sequence[Episode], k: int, runs_root: str | Path,
              tag: str, dump_root: str | Path, device_map: str = "auto",
              limit: int | None = None, configs: str | None = None,
              progress_every: int = 10, backend: Any = None) -> dict[str, Any]:
    """Score one shard.  Appends as it goes.

    ``backend`` lets a job that owns several shards load the model once and
    reuse it; when it is ``None`` this call loads and unloads its own.
    """
    from .backends import make_backend

    out = shard_dir(runs_root, tag, spec.id, arm, k)
    manifest_path = out / rjio.MANIFEST_NAME
    if manifest_path.is_file():
        print(f"[judge] {out} already complete (has a manifest); nothing to do")
        return {"status": "already_complete", "shard": str(out)}

    out.mkdir(parents=True, exist_ok=True)
    scores_path = out / SCORES_FILE
    done = already_scored(scores_path)
    todo = [e for e in episodes if e.episode_id not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"[judge] {spec.id}/{arm} {shard_name(k)}: {len(episodes)} episodes, "
          f"{len(done)} already scored, {len(todo)} to do")

    owns_backend = backend is None
    load_s = 0.0
    if owns_backend:
        backend = make_backend(spec, device_map=device_map)
        t_load0 = time.time()
        backend.load()
        load_s = time.time() - t_load0

    counts = {"scored": 0, "parse_ok": 0, "parse_failed": 0, "errors": 0}
    t0 = time.time()
    try:
        with open(scores_path, "a", encoding="utf-8") as fh:
            for i, episode in enumerate(todo, start=1):
                try:
                    req = prepare(spec, roster, episode, arm, dump_root,
                                  configs=configs)
                    result = backend.score(req.prompt)
                    row = result.to_dict()
                    row["policy"] = episode.policy
                    row["session_id"] = episode.session_id
                    row["slot"] = episode.slot
                    row["view"] = episode.view
                    if req.media_record:
                        row["media"] = req.media_record
                    counts["scored"] += 1
                    counts["parse_ok" if result.score is not None
                           else "parse_failed"] += 1
                except Exception as exc:  # one bad episode must not kill a shard
                    counts["errors"] += 1
                    row = {"episode_id": episode.episode_id, "judge_id": spec.id,
                           "arm": arm, "score": None,
                           "parse_status": "exception",
                           "raw_output": "", "error": f"{type(exc).__name__}: {exc}",
                           "policy": episode.policy,
                           "session_id": episode.session_id, "slot": episode.slot}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if progress_every and i % progress_every == 0:
                    rate = i / max(time.time() - t0, 1e-9)
                    print(f"[judge]   {i}/{len(todo)}  {rate * 3600:.0f} episodes/hour",
                          flush=True)
    finally:
        if owns_backend:
            backend.unload()

    elapsed = time.time() - t0
    n_final = len(already_scored(scores_path))
    throughput = (counts["scored"] / elapsed * 3600.0) if elapsed > 0 else 0.0

    rjio.write_manifest(
        out,
        inputs=[{"path": str(index_dir(runs_root, tag)),
                 "sha256": "see index/manifest.json"},
                {"path": str(dump_root), "sha256": "dump root (not rehashed here)"}],
        config={
            "command": "judge",
            "tag": tag,
            "shard": k,
            "arm": arm,
            "device_map": device_map,
            **roster_fingerprint(roster, spec, configs=configs),
        },
        row_counts={
            "episodes_in_shard": len(episodes),
            "episodes_scored_this_attempt": counts["scored"],
            "episodes_with_a_score": n_final,
            "parse_ok": counts["parse_ok"],
            "parse_failed": counts["parse_failed"],
            "exceptions": counts["errors"],
        },
        extra={
            "environment": environment_record(),
            "model_load": backend.load_info,
            "timing": {
                "model_load_seconds": round(load_s, 2),
                "scoring_seconds": round(elapsed, 2),
                "episodes_per_hour_excluding_load": round(throughput, 1),
            },
        },
    )
    print(f"[judge] {out}: {counts} in {elapsed:.1f}s "
          f"({throughput:.0f} episodes/hour, model load {load_s:.1f}s)")
    return {"status": "complete", "shard": str(out), "counts": counts,
            "episodes_per_hour": throughput, "load_seconds": load_s}


def collect_scores(runs_root: str | Path, tag: str, judge_id: str, arm: str
                   ) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Read every finished shard of one judge/arm into ``episode_id -> score``."""
    base = Path(runs_root) / "judge" / tag / judge_id / arm
    scores: dict[str, float | None] = {}
    stats = {"shards_found": 0, "shards_complete": 0, "rows": 0,
             "parse_failed": 0, "exceptions": 0,
             # The two parse routes are counted separately so BOTH rates can be
             # reported side by side: the locked regex alone, and the widened
             # rule that also accepts a bare number inside a judge's own
             # declared answer tag (deviation logged 2026-08-09; see
             # backends.parse_score).  "parse_failed" and the scores themselves
             # follow the widened rule, which is the headline.
             "parse_ok_locked_regex": 0, "parse_ok_tag_bare": 0}
    if not base.is_dir():
        return scores, stats
    for d in sorted(base.glob("shard-*")):
        stats["shards_found"] += 1
        if not (d / rjio.MANIFEST_NAME).is_file():
            continue
        stats["shards_complete"] += 1
        with open(d / SCORES_FILE, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                stats["rows"] += 1
                status = row.get("parse_status")
                if status == "exception":
                    stats["exceptions"] += 1
                elif status == backmod.PARSE_OK:
                    stats["parse_ok_locked_regex"] += 1
                elif status == backmod.PARSE_OK_TAG_BARE:
                    stats["parse_ok_tag_bare"] += 1
                if row.get("score") is None:
                    stats["parse_failed"] += 1
                scores[row["episode_id"]] = row.get("score")
    return scores, stats


def shard_status(runs_root: str | Path, tag: str, judge_id: str, arm: str,
                 n_shards: int) -> dict[str, Any]:
    """Which shards are done, which are partial, which never started."""
    complete, partial, missing = [], [], []
    for k in range(n_shards):
        d = shard_dir(runs_root, tag, judge_id, arm, k)
        if (d / rjio.MANIFEST_NAME).is_file():
            complete.append(k)
        elif (d / SCORES_FILE).is_file():
            partial.append(k)
        else:
            missing.append(k)
    return {"judge": judge_id, "arm": arm, "n_shards": n_shards,
            "complete": len(complete), "partial": len(partial),
            "missing": len(missing), "partial_shards": partial[:50],
            "missing_shards": missing[:50]}


def iter_shard_episodes(episodes: Sequence[Episode], shards: dict[str, Any],
                        k: int) -> list[Episode]:
    s = shards["shards"][k]
    return list(episodes[s["start"]:s["stop"]])


def all_shard_indices(shards: dict[str, Any]) -> Iterable[int]:
    return range(shards["n_shards"])
