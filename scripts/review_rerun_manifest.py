"""Run-level manifest for one configuration rerun, with the checks that make it
evidence rather than a pile of numbers.

    python scripts/review_rerun_manifest.py \
        --rerun-dir runs/review/20260901/rerun_internvl3_8b_attention \
        --campaign-runs runs --campaign-tag full-2026-08 \
        --campaign-judge internvl3_8b --axis attention \
        --varied attn_implementation --env-freeze runs/review/.../env_freeze_...txt

Three checks decide whether the rerun is comparable to the campaign at all.

1. **Same pixels.**  A judge that samples its own frames (``video_input:
   frames``) records ``media.pixels_sha256`` on every row, so the two runs are
   compared digest by digest.  A judge whose own video processor samples the
   frames (``video_input: native``) has no such digest, so the check falls back
   to the decoded frame count and the input-token count per episode, which
   together pin the visual input's shape.  Any mismatch is fatal and is
   reported as such.
2. **Same checkpoint.**  Every shard manifest carries the snapshot revision;
   all of them must equal the campaign's.
3. **Exactly one thing varied.**  The rerun's recipe fingerprint is diffed
   against the campaign's field by field, and the diff must be the named field
   (plus the judge id, when the second configuration needed its own roster
   entry).  Anything else means the rerun changed more than the axis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from robojudge import io as rjio  # noqa: E402


def load_shards(d: Path) -> tuple[dict, list[dict]]:
    rows, mans = {}, []
    for sd in sorted(d.glob("shard-*")):
        mp = sd / rjio.MANIFEST_NAME
        if not mp.is_file():
            continue
        mans.append(json.loads(mp.read_text()))
        with open(sd / "scores.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    rows[r["episode_id"]] = r
    return rows, mans


def media_check(camp: dict, rerun: dict) -> dict:
    ids = sorted(set(camp) & set(rerun))
    have_pix = sum(1 for i in ids
                   if (camp[i].get("media") or {}).get("pixels_sha256"))
    out = {"n_common_episodes": len(ids), "n_with_pixels_digest": have_pix}
    if have_pix == len(ids) and ids:
        bad = [i for i in ids
               if (camp[i].get("media") or {}).get("pixels_sha256")
               != (rerun[i].get("media") or {}).get("pixels_sha256")]
        out["method"] = "media.pixels_sha256, episode by episode"
        out["n_matching"] = len(ids) - len(bad)
        out["mismatched_episode_ids"] = bad[:20]
        out["ok"] = not bad
    else:
        bad_f = [i for i in ids
                 if camp[i].get("n_video_frames") != rerun[i].get("n_video_frames")]
        bad_t = [i for i in ids
                 if camp[i].get("n_input_tokens") != rerun[i].get("n_input_tokens")]
        out["method"] = ("no per-episode pixel digest is recorded for a judge "
                         "whose own video processor samples the frames; the "
                         "decoded frame count and the input-token count are "
                         "compared instead")
        out["n_matching_frame_count"] = len(ids) - len(bad_f)
        out["n_matching_input_tokens"] = len(ids) - len(bad_t)
        out["mismatched_frame_count_ids"] = bad_f[:20]
        out["mismatched_input_token_ids"] = bad_t[:20]
        out["ok"] = not bad_f and not bad_t
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--rerun-dir", required=True)
    p.add_argument("--campaign-runs", default="runs")
    p.add_argument("--campaign-tag", default="full-2026-08")
    p.add_argument("--campaign-judge", required=True)
    p.add_argument("--campaign-arm", default="video")
    p.add_argument("--axis", required=True)
    p.add_argument("--varied", required=True,
                   help="the one recipe field this rerun changes")
    p.add_argument("--env-freeze", required=True)
    p.add_argument("--note", default="")
    a = p.parse_args()

    rd = Path(a.rerun_dir)
    cd = (Path(a.campaign_runs) / "judge" / a.campaign_tag / a.campaign_judge
          / a.campaign_arm)
    rerun_rows, rerun_mans = load_shards(rd)
    camp_rows, camp_mans = load_shards(cd)

    # one thing varied
    cf, rf = camp_mans[0]["config"], rerun_mans[0]["config"]
    skip = {"tag", "shard", "roster_file", "roster_sha256"}
    diff = {k: {"campaign": cf.get(k), "rerun": rf.get(k)}
            for k in set(cf) | set(rf)
            if k not in skip and cf.get(k) != rf.get(k)}
    expected = {a.varied, "judge_id"}
    recipe_ok = set(diff) <= expected

    revs = sorted({m["config"]["revision"] for m in rerun_mans})
    camp_revs = sorted({m["config"]["revision"] for m in camp_mans})

    freeze = Path(a.env_freeze)
    man = {
        "task": "A2c rerun",
        "axis": a.axis,
        "field_varied": a.varied,
        "campaign_side": {
            "tag": a.campaign_tag, "judge": a.campaign_judge, "arm": a.campaign_arm,
            "dir": str(cd), "n_shards": len(camp_mans), "n_episodes": len(camp_rows),
            "checkpoint_revisions": camp_revs,
            "torch": sorted({m["environment"]["torch"] for m in camp_mans}),
            "transformers": sorted({m["environment"]["transformers"] for m in camp_mans}),
            "note": "the recorded run; it was NOT re-scored",
        },
        "rerun_side": {
            "dir": str(rd), "n_shards": len(rerun_mans), "n_episodes": len(rerun_rows),
            "checkpoint_revisions": revs,
            "checkpoint_matches_campaign": revs == camp_revs,
            "torch": sorted({m["environment"]["torch"] for m in rerun_mans}),
            "transformers": sorted({m["environment"]["transformers"] for m in rerun_mans}),
            "hostnames": sorted({m["environment"]["hostname"] for m in rerun_mans}),
            "gpus": sorted({g for m in rerun_mans
                            for g in (m["environment"].get("gpus") or [])}),
            "cuda_visible_devices": sorted({str(m["environment"].get("cuda_visible_devices"))
                                            for m in rerun_mans}),
            "video_decoder": rerun_mans[0]["model_load"]["video_decoder"],
            "attn_implementation": rf.get("attn_implementation"),
            "dtype": rf.get("dtype"),
            "first_created_at": min(m["created_at"] for m in rerun_mans),
            "last_created_at": max(m["created_at"] for m in rerun_mans),
            "episodes_per_hour": sorted(round(m["timing"]["episodes_per_hour_excluding_load"])
                                        for m in rerun_mans),
            "environment_freeze": {"path": str(freeze),
                                   "sha256": rjio.sha256_file(freeze)},
        },
        "recipe_diff_vs_campaign": diff,
        "recipe_diff_is_only_the_axis": recipe_ok,
        "media_identity_check": media_check(camp_rows, rerun_rows),
        "note": a.note,
    }
    out = rd / "RERUN_MANIFEST.json"
    out.write_text(json.dumps(man, indent=2, default=str) + "\n")
    m = man["media_identity_check"]
    print(f"axis                : {a.axis}")
    print(f"shards / episodes   : {len(rerun_mans)} / {len(rerun_rows)}")
    print(f"checkpoint matches  : {man['rerun_side']['checkpoint_matches_campaign']}")
    print(f"only the axis varied: {recipe_ok}  diff={sorted(diff)}")
    print(f"media identity      : ok={m['ok']}  ({m['method'][:60]})")
    print(f"wrote {out}")
    return 0 if (recipe_ok and m["ok"]
                 and man["rerun_side"]["checkpoint_matches_campaign"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
