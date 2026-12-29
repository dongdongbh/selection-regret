"""camera2 rule 3a: V0 shard 1 re-scored on the new hardware against the campaign (pipeline stop).

    uv run python scripts/camera2/control_check.py [--judges ...]

For each judge with a finished `c2-v0` shard 1, compares its 64 episode scores
with the campaign's shard 1 and applies the prereg rule:
  pipeline stop  parse rate < 95%, or a greedy judge changes > 50% of the 64 scores
The comparator is always the full V0r re-score (prereg 3a); the identical-score count
is reported as the 64-episode hardware noise floor.
Writes runs/camera2-2026-11/control_check.json and prints the stopped judges.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
C2 = REPO / "runs/camera2-2026-11"
CAMPAIGN = {"qwen25vl_72b": "appendix72b-2026-08-15"}
JUDGES = ["roboreward_4b", "roboreward_8b", "cosmos_reason2_8b", "qwen25vl_7b",
          "internvl3_8b", "siglip2_b16", "qwen25vl_72b"]
FLOAT_TOL = {"siglip2_b16": 1e-6}


def rows(shard: Path) -> dict[str, dict]:
    out = {}
    for line in (shard / "scores.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["episode_id"]] = r
    return out


def verdicts(sc: dict[str, float | None]) -> dict[str, str]:
    out = {}
    for e in sc:
        s = e.split(":")[0]
        a, b = sc.get(f"{s}:A"), sc.get(f"{s}:B")
        if a is not None and b is not None:
            out[s] = "A" if a > b else "B" if b > a else "TIE"
    return out


def check(j: str) -> dict | None:
    new = C2 / "judge/c2-v0" / j / "video/shard-00001"
    if not (new / "manifest.json").is_file():
        return None
    old = REPO / "runs/judge" / CAMPAIGN.get(j, "full-2026-08") / j / "video/shard-00001"
    a, b = rows(old), rows(new)
    assert set(a) == set(b) and len(a) == 64, j
    sa = {e: a[e].get("score") for e in a}
    sb = {e: b[e].get("score") for e in b}
    tol = FLOAT_TOL.get(j, 0.0)
    same = sum((sa[e] is None and sb[e] is None) or
               (sa[e] is not None and sb[e] is not None and abs(sa[e] - sb[e]) <= tol)
               for e in sa)
    va, vb = verdicts(sa), verdicts(sb)
    v_changed = sum(va[s] != vb.get(s) for s in va)
    parse = sum(v is not None for v in sb.values()) / 64
    text_same = sum(a[e].get("raw_output") == b[e].get("raw_output") for e in a
                    if "raw_output" in a[e])
    stop = parse < 0.95 or (j != "siglip2_b16" and (64 - same) > 32)
    m = json.loads((new / "manifest.json").read_text())
    return {"n": 64, "scores_identical": same, "session_verdicts_changed": v_changed,
            "n_sessions": len(va), "raw_output_identical": text_same,
            "parse_rate_new": parse, "pipeline_stop": stop,
            "all_64_identical": same == 64 and v_changed == 0,
            "new_host": m["environment"]["hostname"], "new_gpus": m["environment"]["gpus"],
            "new_torch": m["environment"]["torch"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="*", default=JUDGES)
    a = ap.parse_args()
    out_path = C2 / "control_check.json"
    res = json.loads(out_path.read_text()) if out_path.is_file() else {}
    for j in a.judges:
        r = check(j)
        if r is not None:
            res[j] = r
            print(j, json.dumps(r))
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print("pipeline stop:", [j for j, r in res.items() if r["pipeline_stop"]])
    print("ok to ship views:", " ".join(j for j, r in res.items() if not r["pipeline_stop"]))


if __name__ == "__main__":
    main()
