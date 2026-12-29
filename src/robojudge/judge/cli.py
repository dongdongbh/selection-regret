"""Judge-arm command line.

    python -m robojudge.judge.cli doctor
    python -m robojudge.judge.cli index    --out runs/judge/<tag>/index
    python -m robojudge.judge.cli dryrun   --index ... --episodes 3 --out ...
    python -m robojudge.judge.cli judge    --index ... --judge roboreward_8b \
                                           --arm video --shard 0
    python -m robojudge.judge.cli status   --index ... --tag <tag>
    python -m robojudge.judge.cli submit   --index ... --out condor/
    python -m robojudge.judge.cli contamination --index ... --out ...
    python -m robojudge.judge.cli aggregate --index ... --tag <tag> --out ...

Every path is a flag with an environment-variable default (``RJ_DUMP``,
``RJ_SESSIONS``, ``RJ_RUNS``, ``RJ_HF_HOME``, ``RJ_CONFIGS``), so the same
commands run unchanged on an HPC cluster and on the lab GPU pool.  The flag always wins.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from .. import io as rjio
from . import aggregate as aggmod
from . import contamination as contamod
from . import episodes as epmod
from . import prompts as promptmod
from . import runner as runmod
from . import spec as specmod

DEFAULT_SHARD_SIZE = 64

#: judges whose own training data overlaps the audit set, so prereg lock item
#: (6) requires reporting them twice, on all episodes and on the clean subset.
#: Measured 2026-08-08: RoboReward was trained on 1,322 of our 5,106 episodes
#: (25.9%), per-policy 20.4-30.9%.  No other judge on the roster has a known
#: overlap with RoboArena.
CONTAMINATED_JUDGES = ("roboreward_4b", "roboreward_8b")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _env(name: str, fallback: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v else fallback


def _repo_default(*parts: str) -> str:
    return str(Path(rjio.REPO_ROOT).joinpath(*parts))


def _load_roster(args: argparse.Namespace) -> specmod.Roster:
    return specmod.load_roster(args.roster) if args.roster else specmod.load_roster()


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------


def cmd_doctor(args: argparse.Namespace) -> int:
    ok = True
    print("=== paths ===")
    for label, path in (("dump", args.dump), ("sessions", args.sessions),
                        ("runs", args.runs), ("HF_HOME", os.environ.get("HF_HOME"))):
        exists = path and Path(path).exists()
        ok &= bool(exists)
        print(f"  {label:<10} {path}  {'OK' if exists else 'MISSING'}")

    print("\n=== python packages ===")
    for mod in ("torch", "transformers", "av", "open_clip_torch", "timm",
                "qwen_vl_utils", "pyarrow", "scipy"):
        try:
            import importlib.metadata as md
            name = {"open_clip_torch": "open_clip_torch"}.get(mod, mod)
            print(f"  {mod:<16} {md.version(name)}")
        except Exception as exc:
            print(f"  {mod:<16} MISSING ({type(exc).__name__})")
            ok = False

    print("\n=== gpu ===")
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                print(f"  cuda:{i}  {p.name}  {p.total_memory / 2**30:.1f} GB")
        else:
            print("  no CUDA device visible (fine for index/dryrun/aggregate)")
    except Exception as exc:
        print(f"  torch unavailable: {exc}")

    print("\n=== roster ===")
    roster = _load_roster(args)
    print(f"  {roster.path}  sha256={roster.sha256[:16]}...  "
          f"protocol={roster.protocol_version}")
    hf = os.environ.get("HF_HOME", "")
    for j in roster.judges:
        cached = Path(hf, "hub", "models--" + j.repo.replace("/", "--"),
                      "snapshots", j.revision) if hf else None
        state = "cached" if cached and cached.is_dir() else "NOT IN CACHE"
        if state != "cached":
            ok = False
        prompt = specmod.prompt_path(j.prompt)
        pstate = "ok" if prompt.is_file() else "MISSING PROMPT"
        if pstate != "ok":
            ok = False
        print(f"  {j.id:<20} {j.repo:<36} rev {j.revision[:10]}  "
              f"{state:<12} prompt:{pstate}  ~{j.approx_weights_gb:.0f} GB bf16")

    print("\n=== memory fit (bf16 weights only, no activations/KV) ===")
    for j in roster.judges:
        for card, cap in (("L40S 48GB", 48.0), ("H100 80GB", 80.0)):
            fits = j.approx_weights_gb < cap * 0.80
            if not fits and card == "L40S 48GB":
                print(f"  {j.id:<20} does NOT fit one {card} "
                      f"(~{j.approx_weights_gb:.0f} GB); placement: {j.placement}")
    print(f"\nDOCTOR: {'PASS' if ok else 'PROBLEMS FOUND'}")
    return 0 if ok else 1


# --------------------------------------------------------------------------
# index
# --------------------------------------------------------------------------


def cmd_index(args: argparse.Namespace) -> int:
    roster = _load_roster(args)
    priority = roster.view_rules[args.view_rule]
    out = Path(args.out)
    with rjio.staged_out_dir(out, force=args.force) as staged:
        eps, stats = epmod.build_index(args.sessions, view_priority=priority,
                                       primary_only=not args.all_policies)
        shards = epmod.write_index(staged, eps, args.shard_size)
        rjio.write_manifest(
            staged,
            inputs=[rjio.file_input(args.sessions)],
            config={
                "command": "judge index",
                "sessions": str(args.sessions),
                "dump": str(args.dump),
                "view_rule": args.view_rule,
                "view_priority": list(priority),
                "primary_only": not args.all_policies,
                "primary_policies": list(epmod.PRIMARY_POLICIES),
                "shard_size": args.shard_size,
                "roster_sha256": roster.sha256,
                "protocol_version": roster.protocol_version,
                "episode_definition": "one policy slot (A or B) of one session; "
                                      "the two rollouts a human compared",
            },
            row_counts=stats | {"n_shards": shards["n_shards"],
                                "index_digest": shards["index_digest"]},
        )
    print(f"[index] {stats['episodes']} episodes from {stats['sessions_kept']} "
          f"sessions -> {shards['n_shards']} shards of {args.shard_size}")
    print(f"[index] view chosen: {stats['view_chosen']}")
    print(f"[index] wrote {out}")
    return 0


# --------------------------------------------------------------------------
# dryrun
# --------------------------------------------------------------------------


def cmd_dryrun(args: argparse.Namespace) -> int:
    roster = _load_roster(args)
    eps, shards = epmod.read_index(args.index)
    judges = ([roster.get(j) for j in args.judge] if args.judge
              else list(roster.judges))
    picked = eps[:args.episodes] if not args.stride else eps[::args.stride][:args.episodes]

    out = Path(args.out)
    records: list[dict[str, Any]] = []
    with rjio.staged_out_dir(out, force=args.force) as staged:
        for spec in judges:
            for arm in spec.arm_ids():
                for episode in picked:
                    t0 = time.time()
                    req = runmod.prepare(spec, roster, episode, arm, args.dump,
                                         decode=not args.no_decode)
                    rec = {
                        "judge_id": spec.id,
                        "arm": arm,
                        "episode_id": episode.episode_id,
                        "policy": episode.policy,
                        "view": episode.view,
                        "instruction": episode.instruction,
                        "n_visual_blocks": req.prompt.n_visual_blocks,
                        "prompt_sha256": req.prompt.prompt_sha256,
                        "request_digest": req.prompt.digest(),
                        "user_text": req.prompt.user_text,
                        "system_text": req.prompt.system_text,
                        "messages": promptmod.redact(req.prompt.messages),
                        "media": req.media_record,
                        "render_seconds": round(time.time() - t0, 3),
                    }
                    records.append(rec)
        (staged / "dryrun.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records))

        # the blind-arm proof: same text, zero pixels
        blind_check = []
        for spec in judges:
            if "blind" not in spec.arm_ids():
                continue
            for episode in picked:
                v = next(r for r in records if r["judge_id"] == spec.id
                         and r["arm"] == "video" and r["episode_id"] == episode.episode_id)
                b = next(r for r in records if r["judge_id"] == spec.id
                         and r["arm"] == "blind" and r["episode_id"] == episode.episode_id)
                blind_check.append({
                    "judge_id": spec.id,
                    "episode_id": episode.episode_id,
                    "user_text_identical": v["user_text"] == b["user_text"],
                    "system_text_identical": v["system_text"] == b["system_text"],
                    "video_visual_blocks": v["n_visual_blocks"],
                    "blind_visual_blocks": b["n_visual_blocks"],
                })
        (staged / "blind_check.json").write_text(
            json.dumps(blind_check, indent=2) + "\n")

        n_bad = sum(1 for c in blind_check
                    if not c["user_text_identical"] or c["blind_visual_blocks"] != 0)
        rjio.write_manifest(
            staged,
            inputs=[rjio.file_input(Path(args.index) / epmod.EPISODES_FILE)],
            config={
                "command": "judge dryrun",
                "index": str(args.index),
                "dump": str(args.dump),
                "judges": [s.id for s in judges],
                "episodes_per_judge": len(picked),
                "decoded_media": not args.no_decode,
                "roster_sha256": roster.sha256,
                "protocol_version": roster.protocol_version,
                "note": "prompt construction only; NO model was loaded and NO "
                        "score was produced",
            },
            row_counts={
                "records": len(records),
                "judges": len(judges),
                "blind_checks": len(blind_check),
                "blind_check_failures": n_bad,
            },
            extra={"hypothesis_relevant": False,
                   "judge_fingerprints": {
                       s.id: specmod.roster_fingerprint(roster, s) for s in judges}},
        )
        (staged / "DRYRUN_ONLY.txt").write_text(
            "Prompt rendering only. No model was loaded, no score exists here.\n")

    print(f"[dryrun] {len(records)} rendered requests "
          f"({len(judges)} judges x arms x {len(picked)} episodes)")
    print(f"[dryrun] blind-arm checks: {len(blind_check)}, failures: {n_bad}")
    print(f"[dryrun] wrote {out}")
    return 0 if n_bad == 0 else 1


# --------------------------------------------------------------------------
# judge (score a shard)
# --------------------------------------------------------------------------


def _shard_selection(args: argparse.Namespace, n_shards: int) -> list[int]:
    """Which shards this invocation owns.

    ``--shard K`` (repeatable) and ``--shard-range A:B`` (half open) combine.
    With neither, the invocation owns every shard.  A job that owns several
    shards loads the model once for all of them, which matters for the cheap
    judges where model load costs more than the scoring.
    """
    ks: list[int] = list(args.shard or [])
    if args.shard_range:
        a, _, b = args.shard_range.partition(":")
        ks.extend(range(int(a), int(b)))
    if not ks:
        ks = list(range(n_shards))
    return sorted(dict.fromkeys(ks))


def cmd_judge(args: argparse.Namespace) -> int:
    roster = _load_roster(args)
    spec = roster.get(args.judge)
    eps, shards = epmod.read_index(args.index)
    if args.arm not in spec.arm_ids():
        print(f"[judge] judge {spec.id} does not declare arm {args.arm!r} "
              f"(declared: {spec.arm_ids()})", file=sys.stderr)
        return 2
    ks = _shard_selection(args, shards["n_shards"])
    for k in ks:
        if k >= shards["n_shards"]:
            print(f"[judge] shard {k} out of range (n_shards="
                  f"{shards['n_shards']})", file=sys.stderr)
            return 2

    # Skip shards that are already finished BEFORE loading any weights, so a
    # re-submitted job over finished work costs seconds, not a model load.
    todo = [k for k in ks
            if not (runmod.shard_dir(args.runs, args.tag, spec.id, args.arm, k)
                    / rjio.MANIFEST_NAME).is_file()]
    if not todo:
        print(f"[judge] all {len(ks)} requested shards already have manifests")
        return 0

    backend = None
    rc = 0
    try:
        if len(todo) > 1:
            from .backends import make_backend
            t0 = time.time()
            backend = make_backend(spec, device_map=args.device_map)
            backend.load()
            print(f"[judge] loaded {spec.id} once for {len(todo)} shards "
                  f"in {time.time() - t0:.1f}s")
        for k in todo:
            block = runmod.iter_shard_episodes(eps, shards, k)
            res = runmod.run_shard(roster=roster, spec=spec, arm=args.arm,
                                   episodes=block, k=k, runs_root=args.runs,
                                   tag=args.tag, dump_root=args.dump,
                                   device_map=args.device_map, limit=args.limit,
                                   backend=backend)
            if res.get("status") not in ("complete", "already_complete"):
                rc = 1
    finally:
        if backend is not None:
            backend.unload()
    return rc


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------


def cmd_status(args: argparse.Namespace) -> int:
    roster = _load_roster(args)
    _, shards = epmod.read_index(args.index)
    rows = []
    for spec in roster.judges:
        if args.judge and spec.id not in args.judge:
            continue
        for arm in spec.arm_ids():
            rows.append(runmod.shard_status(args.runs, args.tag, spec.id, arm,
                                            shards["n_shards"]))
    print(f"{'judge':<20} {'arm':<8} {'done':>6} {'partial':>8} {'missing':>8}")
    for r in rows:
        print(f"{r['judge']:<20} {r['arm']:<8} {r['complete']:>6} "
              f"{r['partial']:>8} {r['missing']:>8}")
    if args.json:
        _print_json(rows)
    return 0


# --------------------------------------------------------------------------
# submit (HTCondor submit files, one job per shard)
# --------------------------------------------------------------------------


CONDOR_TEMPLATE = """\
# RoboJudge judge arm -- one HTCondor job per shard group, generated by
#   python -m robojudge.judge.cli submit
# Regenerating and re-submitting is safe: a shard that already carries a
# manifest is skipped before any weights are loaded.
#
# CLUSTER-SPECIFIC LINES ARE MARKED "CONFIRM".  Check them against your
# pool's advertised attributes before the first real submission: attribute
# names for GPU memory and GPU access differ between HTCondor pools.  The
# memory requirement below uses CUDAGlobalMemoryMb; a node that leaves it
# undefined fails the comparison, so no job lands there by accident.  Add
# --gpu-name to also pin a card model.
universe                = vanilla
executable              = {wrapper}
arguments               = "{judge} {arm} $(start) $(stop)"
request_gpus            = 1
# CONFIRMED on the lab GPU pool, 2026-08-09.  Its GPU nodes advertise
#   Start = (request_gpus >= 1)
# and that is satisfied only by a LITERAL job attribute of that name.  With the
# request_gpus submit command alone, 11 slots matched our requirements and
# every one of them rejected the job ("reject your job because of their own
# requirements"), so nothing ever ran.  Harmless on pools that do not read it.
+request_gpus           = 1
request_cpus            = {cpus}
request_memory          = {memory_mb}
request_disk            = {disk_mb}
requirements            = (TARGET.CUDAGlobalMemoryMb >= {gpu_mb}){gpu_name_clause}
should_transfer_files   = NO
getenv                  = False
# HOME must be set explicitly: getenv=False means the job inherits nothing, and
# an HTCondor job on the lab GPU pool starts with HOME UNSET, which breaks any library
# that resolves "~" (measured 2026-08-08).
# PATH must be set for the same reason, and it is NOT cosmetic: qwen_vl_utils
# probes for its video readers through a PATH lookup, raises KeyError: 'PATH'
# when the variable is absent, silently falls back to a torchvision decoder
# that torchvision 0.26 no longer ships, and then every episode fails
# (measured 2026-08-08; it cost one job to find).
environment             = "HOME={home} PATH={path} RJ_REPO={repo} RJ_ENV={env} RJ_DUMP={dump} RJ_RUNS={runs} \
RJ_HF_HOME={hf_home} RJ_CONFIGS={configs} RJ_TAG={tag} RJ_INDEX={index} \
RJ_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0"
output                  = {logdir}/{judge}.{arm}.$(start).out
error                   = {logdir}/{judge}.{arm}.$(start).err
log                     = {logdir}/{judge}.{arm}.log
on_exit_hold            = (ExitCode != 0)
max_retries             = 3
# {n_jobs} jobs x {group} shards x {shard_size} episodes = {n_episodes} episodes
{queue_block}
"""

WRAPPER = """\
#!/usr/bin/env bash
# One shard group of one judge arm.  Every path arrives through the
# environment, so this file is cluster-independent.
set -euo pipefail
JUDGE="$1"; ARM="$2"; START="$3"; STOP="$4"
source "${RJ_REPO}/scripts/env.sh"
exec python -m robojudge.judge.cli judge \\
     --index "$RJ_INDEX" --tag "$RJ_TAG" \\
     --judge "$JUDGE" --arm "$ARM" --shard-range "${START}:${STOP}"
"""


def cmd_submit(args: argparse.Namespace) -> int:
    roster = _load_roster(args)
    _, shards = epmod.read_index(args.index)
    n = shards["n_shards"]
    # HTCondor resolves nothing relative to the submit directory reliably, and
    # these files get copied around, so every path written into them is absolute.
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    logdir = out / "logs"
    logdir.mkdir(exist_ok=True)
    wrapper = out / "run_shard.sh"
    wrapper.write_text(WRAPPER)
    wrapper.chmod(0o755)

    written = []
    for spec in roster.judges:
        if args.judge and spec.id not in args.judge:
            continue
        # headroom for activations and the KV cache on top of the weights
        gpu_mb = int(max(24.0, spec.approx_weights_gb * 1.6) * 1024)
        gpu_name_clause = (f' && (CUDADeviceName == "{args.gpu_name}")'
                           if args.gpu_name else "   # CONFIRM")
        group = args.group
        groups = [(s, min(s + group, n)) for s in range(0, n, group)]
        queue_block = "queue start,stop from (\n" + "".join(
            f"  {a}, {b}\n" for a, b in groups) + ")"
        for arm in spec.arm_ids():
            body = CONDOR_TEMPLATE.format(
                wrapper=wrapper, judge=spec.id, arm=arm,
                cpus=args.cpus, memory_mb=args.memory_gb * 1024,
                disk_mb=args.disk_gb * 1024, gpu_mb=gpu_mb,
                gpu_name_clause=gpu_name_clause,
                home=os.path.expanduser("~"),
                path=os.environ.get("RJ_JOB_PATH", "/usr/local/bin:/usr/bin:/bin"),
                repo=str(rjio.REPO_ROOT),
                env=os.environ.get("RJ_ENV", ""),
                dump=str(Path(args.dump).resolve()),
                runs=str(Path(args.runs).resolve()),
                hf_home=os.environ.get("HF_HOME", ""),
                configs=str(specmod.configs_dir()), tag=args.tag,
                index=str(Path(args.index).resolve()), logdir=logdir,
                n_jobs=len(groups), group=group,
                shard_size=shards["shard_size"],
                n_episodes=n * shards["shard_size"],
                queue_block=queue_block)
            p = out / f"{spec.id}.{arm}.sub"
            p.write_text(body)
            written.append((str(p), len(groups)))
    (out / "README.txt").write_text(
        f"{len(written)} submit files over {n} shards of "
        f"{shards['shard_size']} episodes, grouped {args.group} shards per job.\n"
        f"Submit one with:  condor_submit <file>.sub\n"
        f"Re-submitting is safe: finished shards are skipped before the model "
        f"is loaded.\n"
        f"Lines marked CONFIRM are pool-specific and must be checked against "
        f"the lab GPU pool's advertised machine attributes first.\n")
    print(f"[submit] wrote {len(written)} submit files under {out}: "
          f"{written[0][1] if written else 0} jobs each "
          f"({args.group} shards x {shards['shard_size']} episodes per job)")
    return 0


# --------------------------------------------------------------------------
# contamination
# --------------------------------------------------------------------------


def cmd_contamination(args: argparse.Namespace) -> int:
    eps, _ = epmod.read_index(args.index)
    paths = contamod.fetch_metadata()
    result = contamod.overlap(((e.session_id, e.slot, e.policy) for e in eps), paths)
    clean = contamod.clean_episode_ids(
        ((e.session_id, e.slot, e.policy) for e in eps), paths)
    out = Path(args.out)
    with rjio.staged_out_dir(out, force=args.force) as staged:
        (staged / "overlap.json").write_text(json.dumps(result, indent=2) + "\n")
        (staged / "clean_episode_ids.txt").write_text("\n".join(sorted(clean)) + "\n")
        rjio.write_manifest(
            staged,
            inputs=[{"path": f"{contamod.DATASET_REPO}:{f}",
                     "sha256": rjio.sha256_file(paths[s])}
                    for s, f in zip(contamod.SPLITS, contamod.METADATA_FILES)],
            config={"command": "judge contamination",
                    "index": str(args.index),
                    "dataset": contamod.DATASET_REPO,
                    "matched_on": result["source"]["matched_on"]},
            row_counts={"audit_episodes": result["audit_episodes"],
                        "overlapping_episodes":
                            result["union_of_splits"]["overlapping_episodes"],
                        "clean_episodes": len(clean)},
        )
    u = result["union_of_splits"]
    print(f"[contamination] {u['overlapping_episodes']}/{result['audit_episodes']} "
          f"audit episodes ({100 * u['fraction_of_audit_set']:.1f}%) are in "
          f"RoboReward's own train+val+test data")
    for s in contamod.SPLITS:
        d = result["per_split"][s]
        print(f"[contamination]   {s:<6} {d['overlapping_episodes']:>5} episodes "
              f"({100 * d['fraction_of_audit_set']:.1f}%)")
    print(f"[contamination] wrote {out}")
    return 0


# --------------------------------------------------------------------------
# tokens (cost model input, CPU only)
# --------------------------------------------------------------------------


def cmd_tokens(args: argparse.Namespace) -> int:
    """Measure the real input-token count per judge and arm, on the CPU.

    Only the processors are loaded, never the weights, so this runs on a login
    node in a couple of minutes and turns the GPU-hour estimate from a guess
    into arithmetic over measured numbers.
    """
    import warnings
    warnings.filterwarnings("ignore")
    from transformers import AutoProcessor

    roster = _load_roster(args)
    eps, _ = epmod.read_index(args.index)
    step = max(1, len(eps) // args.episodes)
    picked = eps[::step][:args.episodes]
    rows: list[dict[str, Any]] = []

    print(f"{'judge':<18}{'arm':<7}{'in_tok med':>11}{'frames':>8}{'prep_s':>8}")
    for spec_ in roster.judges:
        if spec_.readout != "text":
            rows.append({"judge": spec_.id, "arm": "video", "readout": spec_.readout,
                         "input_tokens_median": None,
                         "frames": spec_.n_frames, "note": "no language model"})
            print(f"{spec_.id:<18}{'video':<7}{'n/a':>11}{spec_.n_frames or 0:>8}{'-':>8}")
            continue
        try:
            proc = AutoProcessor.from_pretrained(spec_.repo, revision=spec_.revision)
        except Exception as exc:
            print(f"{spec_.id:<18} PROCESSOR LOAD FAILED: {type(exc).__name__}")
            continue
        from .backends import apply_video_kwargs
        applied = apply_video_kwargs(proc, spec_)
        for arm in spec_.arm_ids():
            toks, secs, frames = [], [], None
            for ep in picked:
                try:
                    t0 = time.time()
                    req = runmod.prepare(spec_, roster, ep, arm, args.dump)
                    if spec_.family == "qwen2_5_vl":
                        from qwen_vl_utils import process_vision_info
                        text = proc.apply_chat_template(
                            req.prompt.messages, tokenize=False,
                            add_generation_prompt=True)
                        im, vi, vk = process_vision_info(req.prompt.messages,
                                                         return_video_kwargs=True)
                        inp = proc(text=[text], images=im, videos=vi, padding=True,
                                   return_tensors="pt", **vk)
                    else:
                        inp = proc.apply_chat_template(
                            req.prompt.messages, tokenize=True,
                            add_generation_prompt=True, return_dict=True,
                            return_tensors="pt", **dict(spec_.processor_kwargs))
                    toks.append(int(inp["input_ids"].shape[-1]))
                    secs.append(time.time() - t0)
                    g = inp.get("video_grid_thw")
                    if g is not None and hasattr(g, "tolist"):
                        frames = int(g.tolist()[0][0]) * 2
                    elif spec_.video_input == "frames":
                        frames = req.prompt.n_visual_blocks
                    else:
                        frames = 0
                except Exception as exc:
                    print(f"{spec_.id:<18}{arm:<7} FAILED {type(exc).__name__}: "
                          f"{str(exc)[:80]}")
                    break
            if not toks:
                continue
            toks.sort()
            med = toks[len(toks) // 2]
            rows.append({"judge": spec_.id, "arm": arm,
                         "input_tokens_min": toks[0],
                         "input_tokens_median": med,
                         "input_tokens_max": toks[-1],
                         "frames": frames,
                         "max_new_tokens": spec_.max_new_tokens,
                         "prep_seconds_cpu": round(sum(secs) / len(secs), 2),
                         "video_processor_attrs_applied": applied})
            print(f"{spec_.id:<18}{arm:<7}{med:>11}{frames:>8}"
                  f"{sum(secs) / len(secs):>8.1f}")
        del proc

    out = Path(args.out)
    with rjio.staged_out_dir(out, force=args.force) as staged:
        (staged / "token_counts.json").write_text(json.dumps(rows, indent=2) + "\n")
        rjio.write_manifest(
            staged,
            inputs=[rjio.file_input(Path(args.index) / epmod.EPISODES_FILE)],
            config={"command": "judge tokens", "index": str(args.index),
                    "episodes_sampled": len(picked),
                    "roster_sha256": roster.sha256,
                    "note": "processors only; no model weights were loaded"},
            row_counts={"rows": len(rows)},
            extra={"hypothesis_relevant": False},
        )
    print(f"[tokens] wrote {out}")
    return 0


# --------------------------------------------------------------------------
# aggregate
# --------------------------------------------------------------------------


def cmd_aggregate(args: argparse.Namespace) -> int:
    import numpy as np
    import pyarrow.parquet as pq

    roster = _load_roster(args)
    eps, _ = epmod.read_index(args.index)
    policies = list(epmod.PRIMARY_POLICIES)

    t = pq.read_table(args.sessions)
    cols = {n: t.column(n).to_pylist()
            for n in ("session_id", "policy_a", "policy_b", "preference")}
    audit_sessions = sorted({e.session_id for e in eps})
    keep = set(audit_sessions)
    rows = [(s, a, b, p) for s, a, b, p in zip(
        cols["session_id"], cols["policy_a"], cols["policy_b"], cols["preference"])
        if s in keep]
    human = aggmod.human_preferences_from_sessions(rows)
    human_fit = aggmod.fit_ranking(human, policies, n_draws=args.n_bootstrap)

    results: dict[str, Any] = {"human": {
        "ranking": human_fit["ranking"], "top1": human_fit["top1"],
        "theta": human_fit["theta"].tolist(),
        "n_sessions": human_fit["n_sessions"]}}

    # prereg lock item (6): every RoboReward number twice, full and
    # contamination-clean.  The clean id list is an artefact of
    # `judge contamination`; without it the clean view is simply not produced,
    # and the manifest says so rather than quietly reporting one number.
    clean_ids: set[str] | None = None
    if args.clean_ids:
        clean_ids = {ln.strip() for ln in
                     Path(args.clean_ids).read_text().splitlines() if ln.strip()}
        print(f"[aggregate] contamination-clean list: {len(clean_ids)} episodes "
              f"from {args.clean_ids}")

    session_triples = [(s, a, b) for s, a, b, _ in rows]

    def _one(spec, arm, scores, stats, label):
        induced = aggmod.induce_preferences(scores, session_triples)
        if not induced.session_ids:
            return None
        fit = aggmod.fit_ranking(induced, policies, n_draws=args.n_bootstrap)
        paired = aggmod.paired_bootstrap_agreement(
            human, induced, policies, n_draws=args.n_bootstrap)
        results[label] = {
            "judge_id": spec.id,
            "arm": arm,
            "episode_set": "contamination-clean" if label.endswith("#clean")
                           else "all audit episodes",
            "collect_stats": stats,
            "compliance": aggmod.compliance(stats),
            "induced_counts": induced.counts(),
            "ranking": fit["ranking"],
            "top1": fit["top1"],
            "theta": fit["theta"].tolist(),
            "ci_estimand": fit["ci_estimand"],
            "agreement": paired,
            "uncertainty_where_humans_are":
                aggmod.uncertainty_where_humans_are(paired),
            "top1_flip_vs_human": fit["top1"] != human_fit["top1"],
        }
        return results[label]

    for spec in roster.judges:
        if args.judge and spec.id not in args.judge:
            continue
        for arm in spec.arm_ids():
            scores, stats = runmod.collect_scores(args.runs, args.tag, spec.id, arm)
            if not scores:
                continue
            _one(spec, arm, scores, stats, f"{spec.id}/{arm}")
            if clean_ids is not None and spec.id in CONTAMINATED_JUDGES:
                sub = aggmod.restrict_scores(scores, clean_ids)
                cstats = dict(stats)
                cstats["rows"] = len(sub)
                cstats["parse_failed"] = sum(1 for v in sub.values() if v is None)
                _one(spec, arm, sub, cstats, f"{spec.id}/{arm}#clean")

    for spec in roster.judges:
        for suffix in ("", "#clean"):
            v = results.get(f"{spec.id}/video{suffix}")
            b = results.get(f"{spec.id}/blind{suffix}")
            if v and b:
                v["blind_floor_tau"] = aggmod.blind_floor(
                    b["agreement"]["point"]["kendall_tau"],
                    v["agreement"]["point"]["kendall_tau"])

    out = Path(args.out)
    with rjio.staged_out_dir(out, force=args.force) as staged:
        (staged / "agreement.json").write_text(
            json.dumps(results, indent=2, default=float) + "\n")
        rjio.write_manifest(
            staged,
            inputs=[rjio.file_input(args.sessions)],
            config={"command": "judge aggregate", "tag": args.tag,
                    "index": str(args.index),
                    "aggregation_rule":
                        "per session, the judge's two episode scores induce a "
                        "preference (higher score wins, equal scores are a TIE); "
                        "those preferences go into the SAME Bradley-Terry "
                        "estimator, tie rule, ridge, bootstrap unit and seed as "
                        "the frozen human ranking",
                    "n_bootstrap": args.n_bootstrap,
                    "seed": aggmod.SEED, "ridge": aggmod.RIDGE,
                    "policies": policies,
                    "roster_sha256": roster.sha256},
            row_counts={"arms_aggregated": len(results) - 1,
                        "audit_sessions": len(rows)},
        )
    print(f"[aggregate] human top-1: {human_fit['top1']}")
    for k, v in results.items():
        if k == "human":
            continue
        a = v["agreement"]["point"]
        ci = v["agreement"]["ci"]["kendall_tau"]
        c = v["compliance"]
        u = v["uncertainty_where_humans_are"]
        flag = "" if c["compliant"] else "  NON-COMPLIANT (excluded from headline)"
        bf = v.get("blind_floor_tau")
        print(f"[aggregate] {k:<34} top1={v['top1']:<32} "
              f"tau={a['kendall_tau']:+.3f} [{ci['lo']:+.3f},{ci['hi']:+.3f}]  "
              f"parse_fail={c['parse_failure_rate']:.3f}  "
              + (f"blind_floor={bf:+.3f}  " if bf is not None else "")
              + (f"false_conf={u['n_judge_over_confident']}/"
                 f"{u['n_human_uncertain_pairs']}" if u.get("available") else "")
              + flag)
    print(f"[aggregate] wrote {out}")
    return 0


# --------------------------------------------------------------------------
# argument plumbing
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="robojudge.judge.cli",
                                description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roster", default=_env("RJ_ROSTER"),
                   help="path to judges.yaml (default: <configs>/judges.yaml)")
    p.add_argument("--dump", default=_env("RJ_DUMP", _repo_default("data", "dump")),
                   help="RoboArena dump root [$RJ_DUMP]")
    p.add_argument("--sessions",
                   default=_env("RJ_SESSIONS",
                                _repo_default("runs", "parse", "dev", "sessions.parquet")),
                   help="parsed session table [$RJ_SESSIONS]")
    p.add_argument("--runs", default=_env("RJ_RUNS", _repo_default("runs")),
                   help="run directory root [$RJ_RUNS]")
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing output directory (logged)")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="check paths, packages, weights, memory fit")
    d.set_defaults(func=cmd_doctor)

    i = sub.add_parser("index", help="build the episode index and its shards")
    i.add_argument("--out", required=True)
    i.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    i.add_argument("--view-rule", default="exterior_then_wrist_fallback")
    i.add_argument("--all-policies", action="store_true",
                   help="keep sessions outside the frozen 7-policy primary set")
    i.set_defaults(func=cmd_index)

    r = sub.add_parser("dryrun", help="render prompts only; no model, no GPU")
    r.add_argument("--index", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--episodes", type=int, default=3)
    r.add_argument("--stride", type=int, default=0,
                   help="take every Nth episode instead of the first N")
    r.add_argument("--judge", action="append")
    r.add_argument("--no-decode", action="store_true",
                   help="skip video probing (text only, fastest)")
    r.set_defaults(func=cmd_dryrun)

    j = sub.add_parser("judge", help="score one shard (or all) with one judge")
    j.add_argument("--index", required=True)
    j.add_argument("--tag", default=_env("RJ_TAG", "dev"))
    j.add_argument("--judge", required=True)
    j.add_argument("--arm", default="video")
    j.add_argument("--shard", type=int, action="append",
                   help="shard index; repeatable")
    j.add_argument("--shard-range", default=None, metavar="A:B",
                   help="half-open shard range, e.g. 0:4 for shards 0,1,2,3")
    j.add_argument("--limit", type=int, default=None,
                   help="score at most N episodes of the shard (smoke runs)")
    j.add_argument("--device-map", default="auto")
    j.set_defaults(func=cmd_judge)

    s = sub.add_parser("status", help="how many shards are done per judge/arm")
    s.add_argument("--index", required=True)
    s.add_argument("--tag", default=_env("RJ_TAG", "dev"))
    s.add_argument("--judge", action="append")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_status)

    b = sub.add_parser("submit", help="write one HTCondor submit file per judge/arm")
    b.add_argument("--index", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--tag", default=_env("RJ_TAG", "dev"))
    b.add_argument("--judge", action="append")
    # 8, not 4: the video arms are CPU-heavy on the decode/processor side, and
    # the lab GPU pool schedules two jobs onto the two cards of one node, so 4 cores
    # per job starves them (measured 2026-08-08).
    b.add_argument("--cpus", type=int, default=8)
    b.add_argument("--memory-gb", type=int, default=32)
    b.add_argument("--disk-gb", type=int, default=20)
    b.add_argument("--gpu-name", default=_env("RJ_GPU_NAME"),
                   help='pin the card model, e.g. "NVIDIA L40S"; adds '
                        "(CUDADeviceName == ...) to requirements [$RJ_GPU_NAME]")
    b.add_argument("--group", type=int, default=1,
                   help="shards per HTCondor job; >1 amortises the model load "
                        "over several shards (use for the cheap judges)")
    b.set_defaults(func=cmd_submit)

    c = sub.add_parser("contamination",
                       help="how much of the audit set is in RoboReward's own data")
    c.add_argument("--index", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_contamination)

    tk = sub.add_parser("tokens",
                        help="measure input tokens per judge/arm on the CPU")
    tk.add_argument("--index", required=True)
    tk.add_argument("--out", required=True)
    tk.add_argument("--episodes", type=int, default=5)
    tk.set_defaults(func=cmd_tokens)

    a = sub.add_parser("aggregate", help="scores -> policy ranking -> agreement")
    a.add_argument("--index", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--tag", default=_env("RJ_TAG", "dev"))
    a.add_argument("--judge", action="append")
    a.add_argument("--n-bootstrap", type=int, default=aggmod.N_BOOTSTRAP)
    a.add_argument("--clean-ids", default=_env("RJ_CLEAN_IDS"),
                   help="clean_episode_ids.txt from `judge contamination`; "
                        "with it, every RoboReward arm is ALSO reported on the "
                        "episodes its training set never saw, which prereg "
                        "lock item (6) requires [$RJ_CLEAN_IDS]")
    a.set_defaults(func=cmd_aggregate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
