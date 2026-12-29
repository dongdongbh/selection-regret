"""Part 2 index: the 731 sessions the campaign never scored (both slots).

    uv run python scripts/review3/gpu_thresh_index.py

Same parser table, view rule and shard size as the campaign index
(`runs/judge/2026-08-08/index`, digest 29a7d606...).  An episode enters when its
session is NOT in the campaign index, i.e. at least one compared policy is
outside the 7 primary policies.  Output: runs/judge/thresh-2026-09-22/index.
"""

from __future__ import annotations

import collections
from pathlib import Path

from robojudge import io as rjio
from robojudge.judge import episodes as epmod
from robojudge.judge import spec as specmod

REPO = Path(__file__).resolve().parents[2]
SESSIONS = REPO / "runs/parse/dev/sessions.parquet"
CAMPAIGN_INDEX = REPO / "runs/judge/2026-08-08/index"
OUT = REPO / "runs/judge/thresh-2026-09-22/index"


def main() -> None:
    roster = specmod.load_roster()
    priority = roster.view_rules["exterior_then_wrist_fallback"]
    camp, camp_shards = epmod.read_index(CAMPAIGN_INDEX)
    assert camp_shards["index_digest"].startswith("29a7d606"), camp_shards["index_digest"]
    camp_sessions = {e.session_id for e in camp}
    allep, stats = epmod.build_index(SESSIONS, view_priority=priority, primary_only=False)
    # the campaign episodes must come out of the same builder byte-identical
    same = [e for e in allep if e.session_id in camp_sessions]
    assert epmod.index_digest(same) == camp_shards["index_digest"], "builder drift"
    new = [e for e in allep if e.session_id not in camp_sessions]
    n_sess = len({e.session_id for e in new})
    assert n_sess == 731 and len(new) == 1462, (n_sess, len(new))
    with rjio.staged_out_dir(OUT) as staged:
        shards = epmod.write_index(staged, new, 64)
        rjio.write_manifest(
            staged,
            inputs=[rjio.file_input(SESSIONS),
                    {"path": str(CAMPAIGN_INDEX / "shards.json"),
                     "sha256": rjio.sha256_file(CAMPAIGN_INDEX / "shards.json")}],
            config={"command": "scripts/review3/gpu_thresh_index.py",
                    "view_rule": "exterior_then_wrist_fallback",
                    "view_priority": list(priority),
                    "rule": "sessions of the full parse table not in the campaign "
                            "index (at least one policy outside the 7 primary)",
                    "shard_size": 64, "roster_sha256": roster.sha256},
            row_counts={"sessions": n_sess, "episodes": len(new),
                        "n_shards": shards["n_shards"],
                        "index_digest": shards["index_digest"],
                        "episodes_per_policy": dict(collections.Counter(
                            e.policy for e in new).most_common()),
                        "view_chosen": dict(collections.Counter(e.view for e in new)),
                        "full_table_stats": stats})
    print(f"{n_sess} sessions, {len(new)} episodes, {shards['n_shards']} shards -> {OUT}")


if __name__ == "__main__":
    main()
