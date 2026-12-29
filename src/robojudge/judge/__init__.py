"""Judge-arm harness: arms A1 (reward models) and A2 (VLM judges).

The one sentence that explains the whole package: *every judge is shown the
same episodes and the same task text, its output is turned into a policy
ranking by one rule fixed before any model ran, and every judge also runs a
blind arm that gets the identical text with no pixels.*

Layout
    spec.py       the frozen roster (configs/judges.yaml) as typed objects
    episodes.py   the episode index and its deterministic shards
    prompts.py    prompt construction from the frozen templates
    media.py      deterministic frame sampling (PyAV), no system ffmpeg needed
    backends.py   one model backend per family; loads nothing until asked
    runner.py     the resumable, shard-at-a-time scorer
    aggregate.py  episode scores -> policy ranking, by THE pre-stated rule
    cli.py        `python -m robojudge.judge.cli <subcommand>`

Invariants carried over from the repo README:
1. the human ranking was frozen before any of this ran;
2. prompts and model pins are frozen in ``configs/`` before scoring;
3. every output directory carries a manifest;
4. run directories are append-only and freeze-protected.
"""

__all__ = ["spec", "episodes", "prompts", "media", "backends", "runner", "aggregate"]
