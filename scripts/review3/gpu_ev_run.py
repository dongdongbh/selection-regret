"""Part 1 GPU job: EV readout arm for one judge over a shard range.

    source scripts/env.sh   # the judge environment (see the README)
    python scripts/review3/gpu_ev_run.py --judge roboreward_4b --shards 1:2 \
        [--limit 4] [--tag ev-2026-09-22]

Same roster, prompts (RJ_CONFIGS), index (RJ_INDEX), dump, env and shard runner
as the campaign; the prompt is built with arm "video" so prompt digests equal
the campaign's.  Only the output dir differs: <judge>/video_ev/shard-*.
"""

from __future__ import annotations

import argparse
import os
import time

from robojudge.judge import episodes as epmod
from robojudge.judge import ev_readout as evmod
from robojudge.judge import runner as runmod
from robojudge.judge import spec as specmod

_shard_dir = runmod.shard_dir


def _ev_shard_dir(runs_root, tag, judge_id, arm, k):
    return _shard_dir(runs_root, tag, judge_id,
                      evmod.EV_ARM if arm == "video" else arm, k)


runmod.shard_dir = _ev_shard_dir   # run_shard resolves it at call time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--shards", required=True, help="half-open A:B")
    ap.add_argument("--tag", default="ev-2026-09-22")
    ap.add_argument("--index", default=os.environ["RJ_INDEX"])
    ap.add_argument("--runs", default=os.environ["RJ_RUNS"])
    ap.add_argument("--dump", default=os.environ["RJ_DUMP"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    roster = specmod.load_roster()
    spec = roster.get(a.judge)
    eps, shards = epmod.read_index(a.index)
    lo, hi = (int(x) for x in a.shards.split(":"))
    todo = [k for k in range(lo, hi)
            if not (_ev_shard_dir(a.runs, a.tag, spec.id, "video", k)
                    / "manifest.json").is_file()]
    print(f"[ev] {spec.id} roster={roster.sha256[:12]} shards todo={todo}", flush=True)
    if not todo:
        return
    t0 = time.time()
    backend = evmod.make_ev_backend(spec)
    backend.load()
    print(f"[ev] loaded in {time.time() - t0:.1f}s", flush=True)
    try:
        for k in todo:
            runmod.run_shard(roster=roster, spec=spec, arm="video",
                             episodes=runmod.iter_shard_episodes(eps, shards, k),
                             k=k, runs_root=a.runs, tag=a.tag, dump_root=a.dump,
                             limit=a.limit, backend=backend)
    finally:
        backend.unload()
    print("[ev] DONE", flush=True)


if __name__ == "__main__":
    main()
