"""Clip duration of every indexed episode's scored view (CPU, PyAV headers).

    uv run python scripts/armnet/probe_durations.py --index <dir> --dump <dataset root> --out <dir>

Writes durations.json (episode_id -> seconds), clips.jsonl and a manifest.  Used
only for the duration-only control of the prereg.  Run after the lock.
"""
import argparse
import json
from pathlib import Path

from robojudge import io as rjio
from robojudge.judge import episodes as epmod
from robojudge.judge import media as mediamod

ap = argparse.ArgumentParser()
ap.add_argument("--index", required=True)
ap.add_argument("--dump", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
eps, shards = epmod.read_index(args.index)
with rjio.staged_out_dir(Path(args.out)) as out:
    dur = {}
    with open(out / "clips.jsonl", "w") as fh:
        for e in eps:
            info = mediamod.probe(epmod.episode_video_path(args.dump, e))
            dur[e.episode_id] = info.duration_s
            fh.write(json.dumps({"episode_id": e.episode_id, "video": e.video,
                                 "n_frames": info.n_frames, "duration_s": info.duration_s,
                                 "fps": info.fps, "size": [info.width, info.height],
                                 "codec": info.codec}) + "\n")
    (out / "durations.json").write_text(json.dumps(dur) + "\n")
    rjio.write_manifest(out, inputs=[{"path": args.index, "index_digest": shards["index_digest"]},
                                     {"path": args.dump}],
                        config={"command": "probe_durations.py"},
                        row_counts={"episodes": len(eps), "probed": len(dur)})
print(f"probed {len(dur)} clips -> {args.out}")
