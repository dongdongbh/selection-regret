"""Merge whatever per-judge aggregate parts exist into one agreement.json.

    python scripts/rj_merge_agg_parts.py [TAG]

Insurance for `rj_aggregate_parallel.py`. The workers write their parts
independently via `staged_out_dir`, so if the parent process is killed — by its
`timeout`, or anything else — the finished parts survive and only the merge is
lost. This redoes just the merge, with the same safety check.

Safe to run repeatedly, and safe to run while some workers are still going: it
merges what is present and tells you which judges are still missing, so nothing
silently reports a partial roster as if it were complete.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
JUDGES = ["roboreward_4b", "roboreward_8b", "cosmos_reason2_8b",
          "qwen25vl_7b", "internvl3_8b", "siglip2_b16"]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "full-2026-08"
    parts = REPO / "runs" / "judge" / tag / "_agg_parts"
    merged, human, present, missing = {}, None, [], []

    for judge in JUDGES:
        f = parts / judge / "agreement.json"
        if not f.is_file():
            missing.append(judge)
            continue
        d = json.load(open(f))
        h = d.pop("human")
        if human is None:
            human = h
        elif json.dumps(h, sort_keys=True) != json.dumps(human, sort_keys=True):
            raise SystemExit(
                f"{judge}: human block differs from the other workers — the "
                f"split is NOT safe and this must not be merged. Investigate "
                f"before reporting any number from it.")
        merged.update(d)
        present.append(judge)

    if not present:
        raise SystemExit("no finished parts yet, nothing to merge")

    dest = REPO / "runs" / "judge" / tag / "agreement"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "agreement.json").write_text(
        json.dumps({"human": human, **merged}, indent=2, default=float) + "\n")
    (dest / "MERGE_NOTE.txt").write_text(
        f"tag={tag}\n"
        f"merged judges ({len(present)}): {', '.join(present)}\n"
        f"MISSING judges ({len(missing)}): {', '.join(missing) or 'none'}\n"
        f"arms merged: {len(merged)}\n"
        f"Every merged worker produced a byte-identical human block; that\n"
        f"equality is asserted before merging and the merge aborts if it fails.\n"
        + ("\nWARNING: this merge is INCOMPLETE. Do not report it as the full\n"
           "roster.\n" if missing else ""))

    print(f"merged {len(merged)} arms from {len(present)} judges -> "
          f"{dest/'agreement.json'}")
    if missing:
        print(f"WARNING: still missing {missing} — this is a PARTIAL merge")


if __name__ == "__main__":
    main()
