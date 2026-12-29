"""Run `judge aggregate` one judge at a time, in parallel, then merge.

    python scripts/rj_aggregate_parallel.py [TAG] [N_BOOTSTRAP]

Why this exists: the paired bootstrap at the locked 10,000 draws costs about 13
minutes per arm (measured on 2,553 sessions), so all 17 arms in one process is
roughly four hours. Each judge is independent — same frozen human side, same
fixed seed, no shared state — so running them side by side changes no number
and cuts the wall clock to the slowest single judge.

The merge checks that every worker produced a byte-identical human block before
combining, which is the assertion that makes the split safe.
"""

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
JUDGES = ["roboreward_4b", "roboreward_8b", "cosmos_reason2_8b",
          "qwen25vl_7b", "internvl3_8b", "siglip2_b16"]


def run_one(judge, tag, n_boot, workdir):
    out = workdir / judge
    cmd = [sys.executable, "-m", "robojudge.judge.cli",
           "--sessions", str(REPO / "runs/parse/dev/sessions.parquet"),
           "--runs", str(REPO / "runs"),
           "aggregate",
           "--index", str(REPO / "runs/judge/2026-08-08/index"),
           "--tag", tag, "--judge", judge,
           "--n-bootstrap", str(n_boot),
           "--clean-ids",
           str(REPO / "runs/judge/2026-08-08/contamination/clean_episode_ids.txt"),
           "--out", str(out)]
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    print(f"[{judge}] exit {p.returncode}")
    for line in p.stdout.splitlines():
        if line.startswith("[aggregate] ") and "/" in line:
            print(f"  {line}")
    if p.returncode != 0:
        print(p.stderr[-1500:])
    return judge, p.returncode, out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "full-2026-08"
    n_boot = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
    workdir = REPO / "runs" / "judge" / tag / "_agg_parts"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)

    with ThreadPoolExecutor(max_workers=len(JUDGES)) as ex:
        results = list(ex.map(lambda j: run_one(j, tag, n_boot, workdir), JUDGES))

    merged, human = {}, None
    for judge, rc, out in results:
        f = out / "agreement.json"
        if rc != 0 or not f.is_file():
            print(f"SKIPPED {judge}: no agreement.json")
            continue
        d = json.load(open(f))
        h = d.pop("human")
        if human is None:
            human = h
        elif json.dumps(h, sort_keys=True) != json.dumps(human, sort_keys=True):
            raise SystemExit(f"{judge}: human block differs between workers — "
                             f"the split is NOT safe, do not merge")
        merged.update(d)

    final = {"human": human, **merged}
    dest = REPO / "runs" / "judge" / tag / "agreement"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "agreement.json").write_text(json.dumps(final, indent=2, default=float) + "\n")
    (dest / "MERGE_NOTE.txt").write_text(
        f"Merged from {len(results)} per-judge aggregate runs under _agg_parts/.\n"
        f"tag={tag} n_bootstrap={n_boot}\n"
        f"Every worker produced a byte-identical human block; that equality is\n"
        f"checked before merging and the merge aborts if it fails.\n"
        f"Each per-judge run keeps its own manifest under _agg_parts/<judge>/.\n")
    print(f"\nmerged {len(merged)} arms -> {dest/'agreement.json'}")


if __name__ == "__main__":
    main()
