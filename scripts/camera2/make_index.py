"""camera2 episode indexes: the paper's 5,106 episodes under another camera view.

    uv run python scripts/camera2/make_index.py --out runs/camera2-2026-11/index

Writes two index directories, each readable by every `judge.cli` subcommand
(`judge`, `dryrun`, `status`) and by the LLM-as-a-Verifier shard script:

  <out>/v1-other-exterior   the swap: left where the paper used right.  Only the
                            1,826 episodes that HAVE both exterior videos; the
                            other 3,280 would get the paper's own view back, so
                            they are not re-scored under V1.
  <out>/v2-wrist            the wrist camera, all 5,106 episodes (the frozen
                            roster's own `wrist_only` view rule).

Both are built by the frozen `episodes.build_index` from the same session table,
then checked against the paper's index (runs/judge/2026-08-08/index): same
episode ids in the same order, only `view` and `video` differ.  The frozen
default view rule and configs/ are untouched.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from robojudge import io as rjio
from robojudge.judge import episodes as epmod
from robojudge.judge import spec as specmod

REPO = Path(__file__).resolve().parents[2]
SESSIONS = REPO / "runs/parse/dev/sessions.parquet"
PAPER_INDEX = REPO / "runs/judge/2026-08-08/index"
PAPER_DIGEST = "29a7d60600f09d8f0673bc95ab62a74f8a28107409936ef3109c08cb97488dd3"
SWAP = ["left", "right", "wrist"]       # the paper's rule with the exteriors swapped


def build(name: str, priority: list[str], paper: list[epmod.Episode],
          only_changed: bool) -> tuple[list[epmod.Episode], dict]:
    eps, stats = epmod.build_index(SESSIONS, view_priority=priority)
    assert [e.episode_id for e in eps] == [e.episode_id for e in paper], name
    for e, p in zip(eps, paper):    # nothing but the camera may differ
        assert dataclasses.replace(e, view=p.view, video=p.video) == p, e.episode_id
    if only_changed:
        eps = [e for e, p in zip(eps, paper) if e.video != p.video]
    return eps, stats


def write(out: Path, name: str, eps, stats, priority, paper, roster, force) -> None:
    by_id = {p.episode_id: p for p in paper}
    changed = sum(e.video != by_id[e.episode_id].video for e in eps)
    with rjio.staged_out_dir(out / name, force=force) as staged:
        shards = epmod.write_index(staged, eps, 64)     # the campaign's shard size
        rjio.write_manifest(
            staged,
            inputs=[rjio.file_input(SESSIONS),
                    rjio.file_input(PAPER_INDEX / epmod.EPISODES_FILE)],
            config={"command": "scripts/camera2/make_index.py", "variant": name,
                    "view_priority": priority, "paper_view_priority": ["right", "left", "wrist"],
                    "only_episodes_whose_view_changes": name.startswith("v1"),
                    "shard_size": 64, "roster_sha256": roster.sha256,
                    "paper_index_digest": PAPER_DIGEST},
            row_counts={"episodes": len(eps), "episodes_with_a_different_video": changed,
                        "n_shards": shards["n_shards"],
                        "index_digest": shards["index_digest"],
                        "views_in_index": {v: sum(e.view == v for e in eps)
                                           for v in sorted({e.view for e in eps})},
                        "build_index_stats": stats})
    print(f"[camera2] {name}: {len(eps)} episodes, {changed} with a different video, "
          f"{shards['n_shards']} shards, digest {shards['index_digest'][:12]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    roster = specmod.load_roster()
    paper, shards = epmod.read_index(PAPER_INDEX)
    assert shards["index_digest"] == PAPER_DIGEST
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wrist = list(roster.view_rules["wrist_only"])
    for name, prio, only in (("v1-other-exterior", SWAP, True),
                             ("v2-wrist", wrist, False)):
        eps, stats = build(name, prio, paper, only)
        write(out, name, eps, stats, prio, paper, roster, a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
