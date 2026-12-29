"""Deterministic video probing and frame sampling.

Neither an HPC cluster nor the lab GPU pool has ``ffmpeg`` on ``PATH``, so we decode with
PyAV, whose wheels bundle their own ffmpeg libraries.  One decoder everywhere
means the frames a judge sees do not depend on which cluster the job ran on.

Two things happen here and nothing else:

* :func:`probe` reads a clip's frame count, duration, size and frame rate
  without keeping any pixels;
* :func:`sample_frames` picks ``n`` frames by one fixed rule -- indices spread
  evenly over the whole clip, first and last frame always included -- and
  returns them together with the indices, the timestamps, and a hash of the
  pixels, so a run record can prove which pixels were scored.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: PyAV is only imported when a clip is actually touched, so the prompt-only
#: dry run and the aggregation step never need a decoder.
_av = None


def _load_av():
    global _av
    if _av is None:
        import av  # noqa: PLC0415  (deliberate lazy import)
        _av = av
    return _av


@dataclass(frozen=True)
class ClipInfo:
    path: str
    n_frames: int
    duration_s: float
    fps: float
    width: int
    height: int
    codec: str
    #: True when the container's frame count had to be counted by decoding
    counted_by_decode: bool


def probe(path: str | Path) -> ClipInfo:
    """Frame count, duration and geometry of one clip."""
    av = _load_av()
    p = str(path)
    with av.open(p) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.base_rate
        fps = float(rate) if rate else 0.0
        n = int(stream.frames or 0)
        counted = False
        if n <= 0:  # some containers do not store the count
            n = sum(1 for _ in container.decode(video=0))
            counted = True
        duration = float(stream.duration * stream.time_base) if stream.duration else (
            n / fps if fps else 0.0)
        return ClipInfo(path=p, n_frames=n, duration_s=duration, fps=fps,
                        width=int(stream.codec_context.width),
                        height=int(stream.codec_context.height),
                        codec=str(stream.codec_context.name),
                        counted_by_decode=counted)


def frame_indices(n_frames: int, n_wanted: int) -> list[int]:
    """The pinned uniform rule.

    ``n_wanted == 1`` takes the middle frame.  Otherwise the indices are
    ``round(i * (n_frames - 1) / (n_wanted - 1))`` for ``i = 0..n_wanted-1``,
    which always includes the first and the last frame and spreads the rest
    evenly.  Short clips repeat frames rather than returning fewer, so every
    episode contributes the same number of images to every judge.
    """
    if n_frames <= 0:
        return []
    if n_wanted <= 1:
        return [(n_frames - 1) // 2]
    step = (n_frames - 1) / (n_wanted - 1)
    return [int(round(i * step)) for i in range(n_wanted)]


@dataclass
class SampledFrames:
    frames: list[Any]              # list[PIL.Image.Image]
    indices: list[int]
    timestamps_s: list[float]
    clip: ClipInfo
    pixels_sha256: str

    def record(self) -> dict[str, Any]:
        """The part that goes into a run record (no pixels)."""
        return {
            "video": self.clip.path,
            "clip_frames": self.clip.n_frames,
            "clip_duration_s": round(self.clip.duration_s, 4),
            "clip_fps": round(self.clip.fps, 4),
            "clip_size": [self.clip.width, self.clip.height],
            "clip_codec": self.clip.codec,
            "sampled_indices": list(self.indices),
            "sampled_timestamps_s": [round(t, 4) for t in self.timestamps_s],
            "pixels_sha256": self.pixels_sha256,
        }


def sample_frames(path: str | Path, n_wanted: int) -> SampledFrames:
    """Decode ``n_wanted`` frames by the pinned uniform rule."""
    from PIL import Image  # noqa: PLC0415

    av = _load_av()
    info = probe(path)
    wanted = frame_indices(info.n_frames, n_wanted)
    need = set(wanted)
    grabbed: dict[int, Any] = {}
    times: dict[int, float] = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else 0.0
        for i, frame in enumerate(container.decode(video=0)):
            if i in need:
                grabbed[i] = frame.to_image().convert("RGB")
                times[i] = float(frame.pts) * tb if frame.pts is not None else (
                    i / info.fps if info.fps else 0.0)
                if len(grabbed) == len(need):
                    break
    if not grabbed:
        raise RuntimeError(f"decoded no frames from {path}")
    # a truncated clip can be short of the last requested index; fall back to
    # the highest index we did get, so the frame count stays constant
    last = max(grabbed)
    frames = [grabbed.get(i, grabbed[last]) for i in wanted]
    stamps = [times.get(i, times[last]) for i in wanted]

    h = hashlib.sha256()
    for img in frames:
        h.update(np.asarray(img, dtype=np.uint8).tobytes())
    return SampledFrames(frames=frames, indices=wanted, timestamps_s=stamps,
                         clip=info, pixels_sha256=h.hexdigest())


def native_frame_plan(info: ClipInfo, fps: float,
                      min_frames: int | None = None,
                      max_frames: int | None = None) -> dict[str, Any]:
    """What a model's own fps-based video processor will sample.

    Reproduces the arithmetic that transformers' Qwen video processors use, so
    a dry run can state the frame count a judge will actually see WITHOUT
    loading the model.  It is a prediction, recorded next to the real number
    the processor reports once the model runs.
    """
    if info.fps <= 0 or info.n_frames <= 0:
        return {"predicted_frames": 0, "reason": "unreadable frame rate"}
    n = int(info.n_frames / info.fps * fps)
    n = max(n, 1)
    if min_frames:
        n = max(n, min_frames)
    if max_frames:
        n = min(n, max_frames)
    # video processors round the count down to a multiple of the temporal patch
    n = max(2, n - (n % 2))
    return {
        "requested_fps": fps,
        "min_frames": min_frames,
        "max_frames": max_frames,
        "predicted_frames": n,
        "note": "prediction from clip fps/length; the processor's own count is "
                "recorded alongside it at score time",
    }
