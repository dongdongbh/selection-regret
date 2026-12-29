"""Score one shard of the RoboArena audit with LLM-as-a-Verifier.

Seventh, UNREGISTERED appendix judge.  It writes
rows in the campaign's own shape into
``runs/judge/<tag>/<judge>/<arm>/shard-%05d/`` so the campaign's aggregation,
Bradley-Terry fit and paired bootstrap consume it with no change.

Two design facts decide how the released library is used here; both were
verified against its source before a GPU was touched.

1. **The pairwise path cannot see which video is which.**
   ``fine_grained_reward.build_prompt`` attaches images with the words "they
   are part of the task context" and there is no per-trajectory binding.  So
   ``compare(problem, A, B, images=[...])`` would hand the verifier one flat
   pile of frames from two different rollouts with no way to tell them apart.
   That is a broken judge, not a cheap one, so the pairwise path is not used.

2. **The progress path is the released robot path, and `track` is its cheap
   half.**  The README's robot example is ``ProgressTracker``, which costs one
   verifier call PER STEP per repeat.  ``track(..., checkpoint_steps=[T])``
   builds a BYTE-IDENTICAL prompt to ``ProgressTracker``'s final ``update()``
   -- same template, same numbered steps, same ``[Image i attached]`` markers,
   same image list -- for one call per repeat instead of T.  Identity is
   re-asserted at runtime by ``--assert-prompt-identity``.  So this is the
   released prompt reached by the cheaper of two released entry points, not a
   modified recipe.

Score of record = the final progress score in [0, 1]: the expectation over the
verifier's letter logprobs at the last checkpoint.  It is continuous, so exact
equality is the WRONG comparison statistic for it (the SigLIP2 trap); compare
differences and induced preferences instead.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The campaign's own frame sampler and frozen index, imported from the repo
# checkout so the pixels are provably the campaign's pixels.
sys.path.insert(0, os.environ["RJ_SRC"])

from robojudge.judge import episodes as epmod  # noqa: E402
from robojudge.judge import media as mediamod  # noqa: E402

import llm_verifier  # noqa: E402
from llm_verifier import progress as P  # noqa: E402

from llmv_backend import LocalVLMClient  # noqa: E402

JUDGE_ID = "llmv_qwen35_9b"

# One "step" of the rollout: a camera frame at a known time.  ProgressTracker
# appends the image marker to the step text exactly like this.
STEP_TEMPLATE = ("Robot camera frame at t = {t:.1f} s of a {d:.1f} s rollout "
                 "(frame {i} of {n}).")


# ---------------------------------------------------------------------------
# Per-episode token accounting.
#
# llm_verifier.USAGE is process-wide, so with episodes scored concurrently it
# cannot attribute tokens to an episode.  This proxy can, because every episode
# gets its own.  It intercepts at the HTTP boundary and touches no library code.
# ---------------------------------------------------------------------------

class _Completions:
    def __init__(self, owner):
        self._owner = owner

    def create(self, **kw):
        r = self._owner._inner.chat.completions.create(**kw)
        u = getattr(r, "usage", None)
        if u is not None:
            self._owner.n_input += int(getattr(u, "prompt_tokens", 0) or 0)
            self._owner.n_output += int(getattr(u, "completion_tokens", 0) or 0)
        self._owner.n_calls += 1
        return r


class _Chat:
    def __init__(self, owner):
        self.completions = _Completions(owner)


class CountingClient:
    """Thin per-episode proxy around one shared OpenAI client."""

    def __init__(self, inner):
        self._inner = inner
        self.chat = _Chat(self)
        self.n_input = 0
        self.n_output = 0
        self.n_calls = 0
        self._store = []

    def __getattr__(self, name):
        return getattr(self._inner, name)


# ---------------------------------------------------------------------------
# Capture the raw generation.
#
# `track` returns only numbers, but the campaign keeps `raw_output` for every
# episode so any parse rule can be re-derived with no GPU.  Wrapping
# call_verifier records the text without changing what is sent or how it is
# scored: the real function still does the call and the logprob readout.
# ---------------------------------------------------------------------------

_REAL_CALL = P.call_verifier


def _capturing_call(client, prompt, model=llm_verifier.DEFAULT_MODEL,
                    top_logprobs=20, images=None):
    """Patched in ONCE, globally, at startup.

    The store is looked up on the client, which is per-episode, so concurrent
    episodes never write into each other's record.  Patching per episode would
    be a race: the monkeypatch is process-wide but the store would not be.
    """
    text, tokens, lps = _REAL_CALL(client, prompt, model, top_logprobs,
                                   images=images)
    store = getattr(client, "_store", None)
    if store is not None:
        store.append({"text": text or "",
                      "n_generated_tokens": len(tokens) if tokens else None,
                      "had_logprobs": bool(lps)})
    return text, tokens, lps


def build_steps(sampled, n_frames):
    """Step texts carrying the released `[Image i attached]` marker."""
    dur = sampled.clip.duration_s
    steps = []
    for i, t in enumerate(sampled.timestamps_s):
        body = STEP_TEMPLATE.format(t=t, d=dur, i=i + 1, n=n_frames)
        steps.append(f"{body}\n[Image {i + 1} attached]")
    return steps


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def assert_prompt_identity(problem, steps, n_images):
    """`track`'s final-checkpoint prompt == ProgressTracker's final update."""
    t = len(steps)
    a = P.build_progress_prompt(problem, P.format_steps(steps), t, [t],
                                n_images=n_images)
    tr = P.ProgressTracker.__new__(P.ProgressTracker)
    tr.problem, tr._step_texts, tr._images = problem, [], []
    tr.steps, tr.scores, tr._per_step_reps = [], [], []
    tr.n_evaluations, tr.max_workers, tr.model = 1, 1, "x"
    tr.client = object()
    seen = {}
    real = P.call_verifier

    def fake(client, prompt, model, top_logprobs=20, images=None):
        seen["p"] = prompt
        return "<c1>T</c1>", None, None

    P.call_verifier = fake
    try:
        for i, s in enumerate(steps):
            # strip the marker the tracker will re-add, then feed one image
            tr.update(s.split("\n[Image ")[0], images=[b"x"])
    finally:
        P.call_verifier = real
    if hashlib.sha256(a.encode()).hexdigest() != \
            hashlib.sha256(seen["p"].encode()).hexdigest():
        raise SystemExit("PROMPT IDENTITY FAILED — the cheap path is not the "
                         "released ProgressTracker path; stop and re-read the "
                         "library before spending any GPU time")
    return hashlib.sha256(a.encode()).hexdigest()


def score_episode(ep, args, inner_client, dump_root):
    t0 = time.time()
    path = epmod.episode_video_path(dump_root, ep)
    sampled = mediamod.sample_frames(path, args.n_frames)
    steps = build_steps(sampled, args.n_frames)
    images = [png_bytes(f) for f in sampled.frames]

    client = CountingClient(inner_client)
    res = llm_verifier.track(
        problem=ep.instruction,
        steps=steps,
        images=images,
        checkpoint_steps=[len(steps)],
        n_evaluations=args.n_evaluations,
        model=args.model,
        client=client,
    )
    store = client._store
    per_rep = [r[0] for r in res.per_rep_scores]
    readable = [v for v in per_rep if v is not None]
    prompt = P.build_progress_prompt(ep.instruction, P.format_steps(steps),
                                     len(steps), [len(steps)],
                                     n_images=len(images))
    row = {
        "episode_id": ep.episode_id,
        "judge_id": JUDGE_ID,
        "arm": args.arm,
        "score": (sum(readable) / len(readable)) if readable else None,
        "parse_status": "ok" if readable else "no_match",
        "raw_output": "\n<<<REP>>>\n".join(s["text"] for s in store),
        "n_input_tokens": client.n_input or None,
        "n_generated_tokens": client.n_output or None,
        "n_video_frames": len(images),
        "latency_s": round(time.time() - t0, 3),
        "extra": {
            "prompt_digest": hashlib.sha256(prompt.encode()).hexdigest(),
            "per_rep_scores": per_rep,
            "n_readable_reps": len(readable),
            "n_evaluations": args.n_evaluations,
            "n_verifier_calls": client.n_calls,
            "entry_point": "llm_verifier.track(checkpoint_steps=[T])",
            "score_scale": "progress in [0,1], expectation over A..T logprobs",
        },
        "policy": ep.policy,
        "session_id": ep.session_id,
        "slot": ep.slot,
        "view": ep.view,
        "media": sampled.record(),
    }
    return row


def run_shard(args, eps, shards, inner, k):
    """Score one shard.  Returns True when the shard now has a manifest."""
    out = (Path(args.runs) / "judge" / args.tag / JUDGE_ID / args.arm
           / f"shard-{k:05d}")
    if (out / "manifest.json").exists():
        return True
    out.mkdir(parents=True, exist_ok=True)

    sh = [s for s in shards["shards"] if s["k"] == k][0]
    chunk = eps[sh["start"]:sh["stop"]]
    if args.limit:
        chunk = chunk[:args.limit]

    # Prove the cheap entry point is the released one before scoring anything.
    probe = mediamod.sample_frames(
        epmod.episode_video_path(args.dump, chunk[0]), args.n_frames)
    identity_sha = assert_prompt_identity(chunk[0].instruction,
                                          build_steps(probe, args.n_frames),
                                          args.n_frames)

    # Per-episode resume.  These condor sessions are torn down every 30-60 s
    # under load, which is far shorter than a shard, so shard-level resume alone
    # would never finish one: each attempt would redo the whole shard and be
    # killed again.  Finished episodes are appended to a partial file as they
    # land, and an attempt starts from whatever is already there.
    partial = out / "scores.partial.jsonl"
    rows = []
    if partial.exists():
        with open(partial, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    done = {r["episode_id"] for r in rows}
    todo = [e for e in chunk if e.episode_id not in done]
    print(f"shard {k}: {len(done)} already done, {len(todo)} to go",
          flush=True)

    llm_verifier.USAGE.reset()
    t0 = time.time()
    lock = __import__("threading").Lock()
    fh_partial = open(partial, "a", encoding="utf-8")

    def work(ep):
        try:
            return score_episode(ep, args, inner, args.dump)
        except Exception as exc:  # one bad clip must not lose the shard
            return {"episode_id": ep.episode_id, "judge_id": JUDGE_ID,
                    "arm": args.arm, "score": None,
                    "parse_status": "exception", "raw_output": "",
                    "n_input_tokens": None, "n_generated_tokens": None,
                    "n_video_frames": None, "latency_s": None, "extra": {},
                    "policy": ep.policy, "session_id": ep.session_id,
                    "slot": ep.slot, "view": ep.view, "media": None,
                    "error": f"{type(exc).__name__}: {exc}"}

    n_new = 0
    with ThreadPoolExecutor(max_workers=args.episode_workers) as ex:
        for i, row in enumerate(ex.map(work, todo), start=1):
            with lock:
                fh_partial.write(json.dumps(row, sort_keys=True) + "\n")
                fh_partial.flush()
                os.fsync(fh_partial.fileno())
            rows.append(row)
            n_new = i
            if i % 8 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {i / el * 3600:.0f} ep/h",
                      flush=True)
    fh_partial.close()

    if len(rows) < len(chunk):
        print(f"shard {k}: incomplete ({len(rows)}/{len(chunk)}), "
              f"no manifest written", flush=True)
        return False

    rows.sort(key=lambda r: r["episode_id"])
    with open(out / "scores.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    elapsed = time.time() - t0
    errors = sum(1 for r in rows if r["parse_status"] == "exception")
    scored = sum(1 for r in rows if r["score"] is not None)
    manifest = {
        "inputs": {"index": str(args.index), "dump": str(args.dump),
                   "index_digest": shards["index_digest"],
                   "shard_bounds": [sh["start"], sh["stop"]],
                   "first_episode_id": sh["first_episode_id"],
                   "last_episode_id": sh["last_episode_id"]},
        "config": {
            "command": "llmv_shard.py", "tag": args.tag, "shard": k,
            "arm": args.arm, "judge_id": JUDGE_ID,
            "framework": "llm-as-a-verifier",
            "framework_version": llm_verifier.__version__,
            "framework_commit": os.environ.get("LLMV_SHA"),
            "framework_paper": "arXiv:2607.05391",
            "entry_point": "llm_verifier.track(checkpoint_steps=[T])",
            "prompt_identity_sha256_vs_progresstracker": identity_sha,
            "verifier_model": args.model,
            "verifier_revision": args.revision,
            "verifier_served_by": "transformers, in-process (llmv_backend.py)",
            "verifier_served_by_note":
                ("vLLM is unusable on this pool: releases 0.20.0-0.28.0 all "
                 "link libcudart.so.13 and the driver is CUDA 12.8.  Transport "
                 "only is replaced; prompt, sampling request and logprob "
                 "readout are the library's."),
            "attn_implementation": args.attn_implementation,
            "dtype": "bfloat16",
            "n_frames": args.n_frames,
            "n_evaluations": args.n_evaluations,
            "granularity": llm_verifier.GRANULARITY,
            "n_criteria": 1,
            "criteria_note": ("the released progress path takes no criteria "
                              "argument; criteria decomposition exists only on "
                              "the pairwise path, which cannot bind images to "
                              "a trajectory"),
            "temperature": 1.0,
            "max_tokens": 4096,
            "view_rule": "exterior_then_wrist_fallback (frozen at index time)",
            "score_range": [0.0, 1.0],
            "readout": "expectation over A..T letter logprobs (top-20)",
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "row_counts": {
            "episodes_in_shard": len(chunk),
            "episodes_scored_this_attempt": len(rows),
            "episodes_with_a_score": scored,
            "parse_ok": scored,
            "parse_failed": sum(1 for r in rows
                                if r["parse_status"] == "no_match"),
            "exceptions": errors,
        },
        "environment": {
            "hostname": socket.gethostname(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "HF_HOME": os.environ.get("HF_HOME"),
            "torch": __import__("torch").__version__,
            "transformers": __import__("transformers").__version__,
        },
        "timing": {
            # A shard can span several attempts, because the condor session is
            # torn down long before a shard finishes.  So wall-clock throughput
            # is reported for the episodes THIS attempt scored, and the
            # attempt-independent figure beside it is the per-episode latency
            # sum divided by the worker count, which is what a single
            # uninterrupted attempt would have taken.
            "scoring_seconds_this_attempt": round(elapsed, 2),
            "episodes_scored_this_attempt": n_new,
            "episodes_per_hour_this_attempt":
                round(n_new / elapsed * 3600, 1) if n_new and elapsed else None,
            "episodes_per_hour_from_latencies": round(
                len(rows) / (sum(r["latency_s"] or 0.0 for r in rows)
                             / max(args.episode_workers, 1)) * 3600, 1)
            if any(r["latency_s"] for r in rows) else None,
            "episode_workers": args.episode_workers,
        },
        "token_usage": llm_verifier.token_usage(),
    }
    with open(out / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    partial.unlink(missing_ok=True)
    t = manifest["timing"]
    print(f"shard {k}: {scored}/{len(chunk)} scored, "
          f"{t['episodes_per_hour_this_attempt']} ep/h this attempt, "
          f"{t['episodes_per_hour_from_latencies']} ep/h from latencies",
          flush=True)
    return True


def parse_shards(spec, n_shards):
    if not spec:
        return list(range(n_shards))
    out = []
    for part in spec.replace(",", " ").split():
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=None,
                    help="e.g. '0', '0-79', '0 3 7'; default every shard")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arm", default="video")
    ap.add_argument("--index", default=os.environ.get("RJ_INDEX"))
    ap.add_argument("--dump", default=os.environ.get("RJ_DUMP"))
    ap.add_argument("--runs", default=os.environ.get("RJ_RUNS"))
    ap.add_argument("--n-frames", type=int, default=8)
    ap.add_argument("--n-evaluations", type=int, default=4)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--attn-implementation", default="sdpa")
    ap.add_argument("--episode-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # read_index returns (episodes, shards.json), and raises if episodes.jsonl
    # no longer matches the recorded digest.  Shard bounds come from the frozen
    # shards.json, so this arm's shards are the campaign's shards.
    eps, shards = epmod.read_index(args.index)
    todo = parse_shards(args.shards, shards["n_shards"])

    P.call_verifier = _capturing_call

    # ONE model load for every shard in this process.  Loading 19 GB from NFS
    # takes minutes, so a process per shard would spend more time loading than
    # scoring.
    #
    # In-process rather than over HTTP: vLLM cannot run on these nodes (every
    # release 0.20-0.28 links libcudart.so.13; the driver is CUDA 12.8).  The
    # library's prompt, sampling request and logprob readout are unchanged --
    # only the transport is.  See llmv_backend.py.
    t_load = time.time()
    inner = LocalVLMClient(args.model, revision=args.revision,
                           attn_implementation=args.attn_implementation)
    print(f"model loaded in {time.time() - t_load:.1f}s", flush=True)

    n_done = 0
    for k in todo:
        if run_shard(args, eps, shards, inner, k):
            n_done += 1
    print(f"shards with a manifest: {n_done}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
