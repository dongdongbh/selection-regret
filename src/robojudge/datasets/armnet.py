"""ArmnetBench v0.1 -> the judge harness's episode index.

ArmnetBench v0.1 (arXiv 2607.24481, HF ``armnet/armnetbench_v01_robometer``,
revision ``087b1d4f42a4e2df4ca79a191a943a4f756865e7``, Apache-2.0) stores one
row per episode per camera.  This module turns those rows into the same
``episodes.jsonl`` + ``shards.json`` the RoboArena campaign used, so the frozen
judge CLI (``robojudge.judge.cli judge --index ... --dump <dataset root>``)
scores them with no code change.

Nothing here reads a video.  It reads the two parquet files only.

Which rollouts are the benchmark
--------------------------------
The release holds 3,718 episodes: 600 teleoperated demonstrations, the 2,518
policy rollouts of the benchmark, and 600 rollouts from extra runs that the
paper excludes (Sec. 4.3).  No field marks the extra runs, so they are
identified from the ids (``armnetbench/<task>/<policy>/<source>/ep<idx>/<cam>``)
by matching the paper's Table 6 cell by cell.  Every task-policy pair has
exactly 30 rollouts in the benchmark (29 for one pi0 and one pi0.5 pair).  The
pairs with more than 30 in the release are resolved by :data:`EXTRA_RUNS`:

* MolmoAct 2, all 12 tasks: the benchmark runs are the ``eval_<task>_*``
  sessions of 08-Jul-2026 (the ``quantile_norm_fix_25k`` checkpoints the card
  lists).  The ``eval_debug_task_cell_*`` sessions are extra runs.  11 of the
  12 Table 6 cells match only this choice; cable_clip is 0 of 30 either way.
* ACT, 4 tasks and SmolVLA, 3 tasks with 60 rollouts: the earlier-dated session
  is the extra run.  The cells that differ (ACT fold_tea_towel, tool_insert,
  SmolVLA eye_drops_to_shelf, fold_tea_towel, tool_insert) match only this
  choice.  ACT cable_clip and eye_drops_to_shelf are all failures in both
  sessions, so the same rule is applied.
* SmolVLA ring_insert (45): Table 6 needs 10 of 30.  The later session has 5 of
  15, so 5 of the first session's 30.  Episodes 0-14 of that session have 5,
  episodes 15-29 have 7.  Episodes 15-29 are the extra run.
* SmolVLA block_stack (45): three 15-rollout sessions with 1 success each, all
  failures otherwise.  The earliest session is dropped.  The labels are the
  same under every choice.

In four cells the alternatives have identical labels (ACT cable_clip and
eye_drops_to_shelf, MolmoAct 2 cable_clip, SmolVLA block_stack: 105 rollouts),
so the choice there moves which videos are scored but never the reference.

The result reproduces Table 5 (strict and success-plus-suboptimal rates for all
7 policies) and every Table 6 cell, and the paper's label totals (690
successful, 1,739 failure, 89 suboptimal).  :func:`check_published` asserts all
of it.

Camera: one view per episode, ``top`` for all 12 tasks.  Every episode has a
top camera.  The paper (Sec. 6) reports that the cell-3 front camera was
misaligned for every policy except MolmoAct 2 (tasks cable_clip, cable_unclip,
eye_drops_to_basket, eye_drops_to_shelf) while "the full scene remained visible
from top", so the front view would give the judges a camera difference that
tracks the policy.  Fixed in the prereg before any video was read.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .. import io as rjio
from ..judge import episodes as epmod

DATASET_REPO = "armnet/armnetbench_v01_robometer"
DATASET_REVISION = "087b1d4f42a4e2df4ca79a191a943a4f756865e7"
PARQUETS = ("so101/train-00000-of-00001.parquet",
            "bimanual_so101/train-00000-of-00001.parquet")

#: camera scored for every episode (prereg, fixed before any read)
VIEW = "top"
BIMANUAL_CAMERAS = frozenset({"left_wrist", "right_wrist"})

TELEOP = "teleoperated"

#: the 7 policies, in the paper's Table 5 order
POLICIES = ("pi0.5", "pi0", "grootn1.7", "diffusion", "act", "molmoact2", "smolvla")

#: (task, policy) -> rule naming the extra-run rollouts.  Each rule is a list of
#: (source, first_ep, last_ep) blocks; ``None`` bounds mean the whole session.
EXTRA_RUNS: dict[tuple[str, str], list[tuple[str, int | None, int | None]]] = {
    ("cable_clip", "act"): [("eval_debug_task_cell_3_14h57m_18-jun-2026", None, None),
                            ("eval_debug_task_cell_3_15h30m_18-jun-2026", None, None)],
    ("eye_drops_to_shelf", "act"): [("eval_debug_task_cell_3_09h39m_25-jun-2026", None, None)],
    ("fold_tea_towel", "act"): [("eval_debug_task_cell_8_09h39m_25-jun-2026", None, None)],
    ("tool_insert", "act"): [("eval_debug_task_cell_1_09h40m_25-jun-2026", None, None)],
    ("eye_drops_to_shelf", "smolvla"): [("eval_debug_task_cell_3_14h07m_24-jun-2026", None, None)],
    ("fold_tea_towel", "smolvla"): [("eval_debug_task_cell_8_14h38m_24-jun-2026", None, None)],
    ("tool_insert", "smolvla"): [("eval_debug_task_cell_1_14h07m_24-jun-2026", None, None)],
    ("ring_insert", "smolvla"): [("eval_debug_task_cell_1_10h35m_24-jun-2026", 15, 29)],
    ("block_stack", "smolvla"): [("eval_debug_task_cell_1_10h00m_26-jun-2026", None, None)],
}
#: MolmoAct 2's extra runs are every ``eval_debug_task_cell_*`` session
MOLMO_EXTRA_PREFIX = "eval_debug_task_cell_"

#: paper Table 5: policy -> (n, strict %, success-plus-suboptimal %)
TABLE5 = {
    "pi0.5": (359, 47.6, 51.5), "pi0": (359, 35.1, 40.4),
    "grootn1.7": (360, 29.4, 33.1), "diffusion": (360, 26.7, 29.7),
    "act": (360, 19.2, 21.1), "molmoact2": (360, 18.9, 21.7),
    "smolvla": (360, 15.0, 19.2),
}
#: paper Table 6, strict success % (rounded), columns in TABLE6_POLICIES order
TABLE6_POLICIES = ("act", "diffusion", "smolvla", "pi0", "pi0.5", "grootn1.7", "molmoact2")
TABLE6 = {
    "block_stack": (0, 0, 7, 33, 43, 27, 7),
    "ring_insert": (50, 23, 33, 17, 47, 60, 13),
    "tool_insert": (20, 23, 7, 40, 53, 17, 3),
    "tool_removal": (27, 63, 3, 10, 13, 30, 0),
    "cable_clip": (0, 0, 0, 0, 0, 0, 0),
    "cable_unclip": (60, 7, 37, 47, 70, 33, 23),
    "eye_drops_to_basket": (63, 43, 23, 70, 67, 67, 63),
    "eye_drops_to_shelf": (0, 17, 10, 76, 70, 43, 47),
    "fold_tea_towel": (10, 50, 17, 50, 70, 13, 20),
    "insert_candle": (0, 7, 7, 27, 30, 3, 3),
    "open_lamp_door": (0, 73, 30, 7, 23, 13, 33),
    "transfer_cube": (0, 13, 7, 47, 86, 47, 13),
}
#: paper Sec. 4.3 label totals over the 2,518 policy rollouts
LABEL_TOTALS = {"successful": 690, "failure": 1739, "suboptimal": 89}

_ID_RE = re.compile(r"^armnetbench/([^/]+)/([^/]+)/([^/]+)/ep(\d+)/([^/]+)$")


def parse_id(row_id: str) -> tuple[str, str, str, int, str]:
    """``armnetbench/<task>/<policy>/<source>/ep<idx>/<camera>`` -> parts."""
    m = _ID_RE.match(row_id)
    if not m:
        raise ValueError(f"unexpected ArmnetBench id {row_id!r}")
    return m[1], m[2], m[3], int(m[4]), m[5]


def is_extra_run(task: str, policy: str, source: str, ep: int) -> bool:
    if policy == "molmoact2":
        return source.startswith(MOLMO_EXTRA_PREFIX)
    for src, lo, hi in EXTRA_RUNS.get((task, policy), ()):
        if source == src and (lo is None or lo <= ep <= hi):
            return True
    return False


def load_rows(root: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rel in PARQUETS:
        cols = ("id", "task", "frames", "quality_label")
        rows.extend(pq.read_table(Path(root) / rel, columns=list(cols)).to_pylist())
    return rows


def build(root: str | Path) -> tuple[list[epmod.Episode], list[dict[str, Any]], dict[str, Any]]:
    """Return (episodes, labels, stats) for the 2,518 benchmark rollouts."""
    by_ep: dict[str, dict[str, Any]] = {}
    for r in load_rows(root):
        task, policy, source, ep, cam = parse_id(r["id"])
        eid = f"armnetbench/{task}/{policy}/{source}/ep{ep:06d}"
        e = by_ep.setdefault(eid, {"task": task, "policy": policy, "source": source,
                                   "ep": ep, "instruction": r["task"],
                                   "label": r["quality_label"], "videos": {}})
        # the label and instruction are per episode; every camera row must agree
        if e["label"] != r["quality_label"] or e["instruction"] != r["task"]:
            raise ValueError(f"{eid}: camera rows disagree on label or task")
        e["videos"][cam] = r["frames"]

    stats: dict[str, Any] = {"rows": sum(len(e["videos"]) for e in by_ep.values()),
                             "episodes_in_release": len(by_ep),
                             "teleoperated": 0, "extra_runs": 0, "benchmark": 0}
    episodes: list[epmod.Episode] = []
    labels: list[dict[str, Any]] = []
    for eid in sorted(by_ep):
        e = by_ep[eid]
        if e["policy"] == TELEOP:
            stats["teleoperated"] += 1
            continue
        if is_extra_run(e["task"], e["policy"], e["source"], e["ep"]):
            stats["extra_runs"] += 1
            continue
        stats["benchmark"] += 1
        bimanual = bool(BIMANUAL_CAMERAS & set(e["videos"]))
        view = VIEW
        strict = e["label"] == "successful"
        episodes.append(epmod.Episode(
            episode_id=eid,
            session_id=f"{e['task']}/{e['policy']}/{e['source']}",
            slot=f"ep{e['ep']:06d}",
            policy=e["policy"],
            instruction=e["instruction"],
            view=view,
            video=e["videos"][view],
            videos_by_view=dict(sorted(e["videos"].items())),
            duration=None,
            # carried for diagnostics only; never shown to a judge
            binary_success=1.0 if strict else 0.0,
            partial_success=None,
            session_preference="NA",
            opponent_policy="",
            both_in_primary_set=False,
        ))
        labels.append({"episode_id": eid, "task": e["task"], "policy": e["policy"],
                       "embodiment": "bimanual" if bimanual else "single_arm",
                       "quality_label": e["label"], "strict": int(strict),
                       "lenient": int(e["label"] in ("successful", "suboptimal"))})
    stats["view_chosen"] = dict(sorted(Counter(ep.view for ep in episodes).items()))
    stats["episodes_per_policy"] = dict(sorted(Counter(ep.policy for ep in episodes).items()))
    stats["tasks"] = len({lab["task"] for lab in labels})
    return episodes, labels, stats


def check_published(labels: list[dict[str, Any]]) -> dict[str, Any]:
    """Assert the benchmark set reproduces the paper's Tables 5 and 6 and totals."""
    out: dict[str, Any] = {"table5": {}, "table6_mismatches": [], "label_totals": {}}
    pol = defaultdict(list)
    cell = defaultdict(list)
    for lab in labels:
        pol[lab["policy"]].append(lab)
        cell[(lab["task"], lab["policy"])].append(lab["strict"])
    for p, (n, s, sl) in TABLE5.items():
        rows = pol[p]
        strict = 100.0 * sum(r["strict"] for r in rows) / len(rows)
        lenient = 100.0 * sum(r["lenient"] for r in rows) / len(rows)
        out["table5"][p] = {"n": len(rows), "strict_pct": round(strict, 3),
                            "lenient_pct": round(lenient, 3),
                            "paper": [n, s, sl]}
        assert len(rows) == n, (p, len(rows), n)
        assert abs(strict - s) < 0.05 and abs(lenient - sl) < 0.05, (p, strict, lenient)
    for task, pcts in TABLE6.items():
        for p, want in zip(TABLE6_POLICIES, pcts):
            v = cell[(task, p)]
            got = 100.0 * sum(v) / len(v)
            # round-half-up as the paper prints (e.g. 2/30 = 6.67 -> 7)
            if int(got + 0.5) != want:
                out["table6_mismatches"].append([task, p, round(got, 2), want])
    assert not out["table6_mismatches"], out["table6_mismatches"]
    totals = Counter(lab["quality_label"] for lab in labels)
    out["label_totals"] = dict(totals)
    assert dict(totals) == LABEL_TOTALS, (dict(totals), LABEL_TOTALS)
    return out


def cmd_index(args: argparse.Namespace) -> int:
    root = Path(args.root)
    episodes, labels, stats = build(root)
    published = check_published(labels)
    assert stats["benchmark"] == 2518 and stats["tasks"] == 12 \
        and len(stats["episodes_per_policy"]) == 7, stats
    out = Path(args.out)
    with rjio.staged_out_dir(out, force=args.force) as staged:
        shards = epmod.write_index(staged, episodes, args.shard_size)
        with open(staged / "labels.jsonl", "w", encoding="utf-8") as fh:
            for lab in labels:
                fh.write(json.dumps(lab, sort_keys=True) + "\n")
        (staged / "published_check.json").write_text(json.dumps(published, indent=2) + "\n")
        rjio.write_manifest(
            staged,
            inputs=[rjio.file_input(root / rel, root=root) for rel in PARQUETS],
            config={
                "command": "robojudge.datasets.armnet index",
                "dataset_repo": DATASET_REPO,
                "dataset_revision": DATASET_REVISION,
                "dataset_root": str(root),
                "view": VIEW,
                "shard_size": args.shard_size,
                "episode_definition": "one policy rollout of the ArmnetBench v0.1 "
                                      "benchmark (teleoperated demos and extra runs excluded)",
                "extra_runs_rule": {f"{t}/{p}": blocks for (t, p), blocks in EXTRA_RUNS.items()}
                                   | {"*/molmoact2": f"source startswith {MOLMO_EXTRA_PREFIX}"},
            },
            row_counts=stats | {"n_shards": shards["n_shards"],
                                "index_digest": shards["index_digest"]},
        )
    print(f"[armnet] {stats['benchmark']} episodes, {stats['tasks']} tasks, "
          f"{len(stats['episodes_per_policy'])} policies -> {shards['n_shards']} shards; "
          f"views {stats['view_chosen']}; Tables 5 and 6 reproduce")
    print(f"[armnet] wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robojudge.datasets.armnet")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index", help="build the episode index of the 2,518 rollouts")
    i.add_argument("--root", required=True, help="local copy of the HF dataset repo")
    i.add_argument("--out", required=True)
    i.add_argument("--shard-size", type=int, default=64)
    i.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    return cmd_index(args)


if __name__ == "__main__":
    raise SystemExit(main())
