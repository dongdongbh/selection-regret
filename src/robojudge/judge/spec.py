"""The frozen judge roster, loaded from ``configs/judges.yaml``.

Nothing here decides anything.  Every value comes from the YAML file, and the
YAML file records where each value came from (a model card, a shipped
preprocessor config, or the pre-registration).  The point of this module is to
turn that file into typed objects and to hash it, so a run manifest can say
exactly which roster produced it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .. import io as rjio

#: filename of the roster inside the configs directory
JUDGES_FILE = "judges.yaml"
PROMPTS_DIRNAME = "prompts"

#: the arms every judge runs unless its entry overrides ``arms``
DEFAULT_ARMS = ("video", "blind")

#: arms that must NOT receive any pixels
BLIND_ARMS = frozenset({"blind"})


def configs_dir(repo_root: str | Path | None = None) -> Path:
    """Where the frozen configs live.  ``RJ_CONFIGS`` overrides everything."""
    env = os.environ.get("RJ_CONFIGS")
    if env:
        return Path(env)
    root = Path(repo_root) if repo_root is not None else rjio.REPO_ROOT
    return Path(root) / "configs"


@dataclass(frozen=True)
class JudgeSpec:
    """One row of the roster."""

    id: str
    family: str
    repo: str
    revision: str
    arm: str
    prompt: str
    readout: str
    #: "native" (the model's own video processor samples the mp4) or "frames"
    #: (our deterministic uniform sampler hands over N images)
    video_input: str = "native"
    n_frames: int | None = None
    video_kwargs: Mapping[str, Any] = field(default_factory=dict)
    #: extra keyword arguments handed to the model's processor, e.g. InternVL's
    #: ``crop_to_patches`` (its published video recipe uses max_num=1, i.e. no
    #: tiling, while the processor's own default tiles up to 12 patches)
    processor_kwargs: Mapping[str, Any] = field(default_factory=dict)
    system_prompt: str | None = None
    answer_regex: str | None = None
    answer_tag: str | None = None
    score_range: tuple[float, float] = (1.0, 5.0)
    max_new_tokens: int = 64
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    do_sample: bool = False
    seed: int = 20260802
    view_rule: str = "exterior_then_wrist_fallback"
    arms: tuple[str, ...] = DEFAULT_ARMS
    frame_prefix_template: str | None = None
    open_clip_model: str | None = None
    open_clip_pretrained: str | None = None
    base_model: str | None = None
    paper: str | None = None
    placement: str | None = None
    approx_weights_gb: float = 0.0

    @property
    def wants_pixels(self) -> bool:
        return self.readout != "text_only"

    def arm_ids(self) -> tuple[str, ...]:
        return tuple(self.arms)


@dataclass(frozen=True)
class Roster:
    protocol_version: str
    judges: tuple[JudgeSpec, ...]
    view_rules: Mapping[str, Sequence[str]]
    defaults: Mapping[str, Any]
    path: Path
    sha256: str

    def get(self, judge_id: str) -> JudgeSpec:
        for j in self.judges:
            if j.id == judge_id:
                return j
        raise KeyError(
            f"unknown judge {judge_id!r}; roster has "
            f"{', '.join(j.id for j in self.judges)}"
        )

    def ids(self) -> list[str]:
        return [j.id for j in self.judges]

    def views_for(self, spec: JudgeSpec) -> list[str]:
        try:
            return list(self.view_rules[spec.view_rule])
        except KeyError as exc:  # pragma: no cover - guarded by load()
            raise KeyError(f"judge {spec.id}: unknown view_rule "
                           f"{spec.view_rule!r}") from exc


_ALLOWED_VIDEO_INPUT = {"native", "frames", "none"}
_ALLOWED_READOUT = {"text", "cosine"}


def load_roster(path: str | Path | None = None) -> Roster:
    """Read and validate ``configs/judges.yaml``."""
    p = Path(path) if path is not None else configs_dir() / JUDGES_FILE
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: top level must be a mapping")
    defaults = dict(raw.get("defaults") or {})
    view_rules = dict(raw.get("view_rules") or {})
    entries = raw.get("judges")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{p}: 'judges' must be a non-empty list")

    specs: list[JudgeSpec] = []
    seen: set[str] = set()
    fields = set(JudgeSpec.__dataclass_fields__)
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"{p}: every judge entry must be a mapping")
        merged: dict[str, Any] = {k: v for k, v in defaults.items() if k in fields}
        unknown = sorted(set(entry) - fields)
        if unknown:
            raise ValueError(f"{p}: judge {entry.get('id')!r} has unknown keys "
                             f"{unknown}")
        merged.update(entry)
        for key in ("id", "family", "repo", "revision", "arm", "prompt", "readout"):
            if not merged.get(key):
                raise ValueError(f"{p}: judge entry missing required key {key!r}")
        if merged["id"] in seen:
            raise ValueError(f"{p}: duplicate judge id {merged['id']!r}")
        seen.add(merged["id"])
        if merged.get("video_input", "native") not in _ALLOWED_VIDEO_INPUT:
            raise ValueError(f"{p}: judge {merged['id']}: video_input must be one "
                             f"of {sorted(_ALLOWED_VIDEO_INPUT)}")
        if merged["readout"] not in _ALLOWED_READOUT:
            raise ValueError(f"{p}: judge {merged['id']}: readout must be one of "
                             f"{sorted(_ALLOWED_READOUT)}")
        if merged.get("video_input") == "frames" and not merged.get("n_frames"):
            raise ValueError(f"{p}: judge {merged['id']}: video_input=frames needs "
                             f"n_frames")
        if merged["readout"] == "text" and not merged.get("answer_regex"):
            raise ValueError(f"{p}: judge {merged['id']}: readout=text needs "
                             f"answer_regex")
        rule = merged.get("view_rule", "exterior_then_wrist_fallback")
        if rule not in view_rules:
            raise ValueError(f"{p}: judge {merged['id']}: view_rule {rule!r} is not "
                             f"defined in view_rules")
        merged["arms"] = tuple(merged.get("arms") or DEFAULT_ARMS)
        merged["score_range"] = tuple(merged.get("score_range") or (1.0, 5.0))
        merged["video_kwargs"] = dict(merged.get("video_kwargs") or {})
        merged["processor_kwargs"] = dict(merged.get("processor_kwargs") or {})
        specs.append(JudgeSpec(**merged))

    return Roster(
        protocol_version=str(raw.get("protocol_version") or "unversioned"),
        judges=tuple(specs),
        view_rules={k: list(v) for k, v in view_rules.items()},
        defaults=defaults,
        path=p,
        sha256=rjio.sha256_file(p),
    )


def prompt_path(name: str, *, configs: str | Path | None = None) -> Path:
    base = Path(configs) if configs is not None else configs_dir()
    return base / PROMPTS_DIRNAME / f"{name}.txt"


def load_prompt(name: str, *, configs: str | Path | None = None) -> tuple[str, str]:
    """Return ``(template_text, sha256)`` for a frozen prompt template."""
    p = prompt_path(name, configs=configs)
    text = p.read_text(encoding="utf-8")
    return text, rjio.sha256_bytes(text.encode("utf-8"))


def roster_fingerprint(roster: Roster, spec: JudgeSpec,
                       *, configs: str | Path | None = None) -> dict[str, Any]:
    """Everything a manifest needs to pin one judge's recipe."""
    prompt_text, prompt_sha = load_prompt(spec.prompt, configs=configs)
    out: dict[str, Any] = {
        "protocol_version": roster.protocol_version,
        "roster_file": str(roster.path),
        "roster_sha256": roster.sha256,
        "judge_id": spec.id,
        "family": spec.family,
        "repo": spec.repo,
        "revision": spec.revision,
        "base_model": spec.base_model,
        "arm_group": spec.arm,
        "prompt_name": spec.prompt,
        "prompt_sha256": prompt_sha,
        "prompt_chars": len(prompt_text),
        "video_input": spec.video_input,
        "video_kwargs": dict(spec.video_kwargs),
        "processor_kwargs": dict(spec.processor_kwargs),
        "n_frames": spec.n_frames,
        "view_rule": spec.view_rule,
        "views_in_priority_order": roster.views_for(spec),
        "readout": spec.readout,
        "answer_regex": spec.answer_regex,
        "score_range": list(spec.score_range),
        "max_new_tokens": spec.max_new_tokens,
        "dtype": spec.dtype,
        "attn_implementation": spec.attn_implementation,
        "do_sample": spec.do_sample,
        "seed": spec.seed,
    }
    if spec.system_prompt:
        sys_text, sys_sha = load_prompt(spec.system_prompt, configs=configs)
        out["system_prompt_name"] = spec.system_prompt
        out["system_prompt_sha256"] = sys_sha
        out["system_prompt_chars"] = len(sys_text)
    return out
