"""Turning one episode into one judge's chat messages.

The rule the whole audit rests on: **the blind arm gets the identical text.**
Not a reworded prompt, not a prompt that admits there is no video -- the same
characters, with the video block removed.  That is what makes the blind floor
of prereg §4/H2 a floor and not a different experiment.

Arms
    video    the judge's published input: either the .mp4 itself (the model's
             own video processor samples it) or N frames we sampled.
    blind    the same text, zero images.

The A3 confound arms of prereg §4 slot in here later and reuse the same text:
``first_frame`` (one frame instead of the clip), ``shuffled`` (the same frames
in a fixed permutation), ``swapped_instruction`` (another session's
instruction).  They are declared here so the arm vocabulary is fixed now.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .. import io as rjio
from .episodes import Episode
from .spec import JudgeSpec, load_prompt

#: every arm this harness knows how to build.  A run may use a subset.
ARMS = ("video", "blind", "first_frame", "shuffled", "swapped_instruction")

#: arms that receive no pixels at all
TEXT_ONLY_ARMS = frozenset({"blind"})

#: fixed permutation used by the ``shuffled`` arm, applied to the sampled frame
#: list; seeded once so the same episode is always shuffled the same way
SHUFFLE_SEED = 20260802


@dataclass(frozen=True)
class BuiltPrompt:
    """A judge-ready request for one episode, plus everything to audit it."""

    episode_id: str
    judge_id: str
    arm: str
    #: chat messages in the transformers ``apply_chat_template`` shape
    messages: list[dict[str, Any]]
    #: the user text with the instruction already substituted
    user_text: str
    system_text: str | None
    #: how many images/videos are attached (0 for the blind arm)
    n_visual_blocks: int
    #: the instruction actually used (differs from the episode's own only in
    #: the ``swapped_instruction`` arm)
    instruction_used: str
    prompt_sha256: str
    #: media bookkeeping filled in by the caller when pixels were decoded
    media: dict[str, Any] | None = None

    def digest(self) -> str:
        """Hash of the rendered text + arm + judge; identifies the request."""
        payload = f"{self.judge_id}\t{self.arm}\t{self.system_text or ''}\t{self.user_text}"
        return rjio.sha256_bytes(payload.encode("utf-8"))


def render_user_text(template: str, instruction: str) -> str:
    """Substitute the instruction into a frozen template.

    ``str.format`` is deliberately not used: the RoboReward rubric contains
    literal ``<score>`` and other brace-free text today, but a future template
    with a brace would silently break.  One explicit replacement, no surprises.
    """
    if "{instruction}" not in template:
        raise ValueError("prompt template has no {instruction} placeholder")
    return template.replace("{instruction}", instruction)


def build(spec: JudgeSpec, episode: Episode, arm: str, *,
          video_path: str | None = None,
          frames: Sequence[Any] | None = None,
          instruction_override: str | None = None,
          configs: str | None = None,
          media: dict[str, Any] | None = None) -> BuiltPrompt:
    """Build one request.

    ``video_path`` is used when the judge's ``video_input`` is ``native``;
    ``frames`` when it is ``frames``.  The blind arm ignores both.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; known arms: {list(ARMS)}")

    template, prompt_sha = load_prompt(spec.prompt, configs=configs)
    instruction = instruction_override if instruction_override is not None \
        else episode.instruction
    user_text = render_user_text(template, instruction)

    system_text = None
    if spec.system_prompt:
        system_text, _ = load_prompt(spec.system_prompt, configs=configs)
        system_text = system_text.rstrip("\n")

    content: list[dict[str, Any]] = []
    n_visual = 0
    if arm not in TEXT_ONLY_ARMS:
        if spec.video_input == "native":
            if video_path is None:
                raise ValueError(f"judge {spec.id} needs a video path for arm {arm}")
            # A plain absolute path, NOT a file:// URL.  The Cosmos-Reason2
            # model card shows "file:///path/to/video.mp4", but transformers
            # 4.57.1's video loader rejects that form with "Should be an url
            # linking to an video or a local path" (found in the dry run,
            # 2026-08-08, before any GPU time was spent).
            block: dict[str, Any] = {"type": "video", "video": str(video_path)}
            block.update(dict(spec.video_kwargs))
            content.append(block)
            n_visual = 1
        elif spec.video_input == "frames":
            if frames is None:
                raise ValueError(f"judge {spec.id} needs frames for arm {arm}")
            for i, img in enumerate(frames, start=1):
                if spec.frame_prefix_template:
                    content.append({"type": "text",
                                    "text": spec.frame_prefix_template.format(i=i)})
                content.append({"type": "image", "image": img})
            n_visual = len(frames)

    content.append({"type": "text", "text": user_text})

    messages: list[dict[str, Any]] = []
    if system_text:
        messages.append({"role": "system",
                         "content": [{"type": "text", "text": system_text}]})
    messages.append({"role": "user", "content": content})

    return BuiltPrompt(
        episode_id=episode.episode_id,
        judge_id=spec.id,
        arm=arm,
        messages=messages,
        user_text=user_text,
        system_text=system_text,
        n_visual_blocks=n_visual,
        instruction_used=instruction,
        prompt_sha256=prompt_sha,
        media=media,
    )


def redact(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """A JSON-safe copy of the messages: PIL images become a placeholder."""
    out = []
    for m in messages:
        content = []
        for c in m["content"]:
            if c.get("type") == "image" and not isinstance(c.get("image"), str):
                img = c["image"]
                size = getattr(img, "size", None)
                content.append({"type": "image",
                                "image": f"<PIL RGB {size[0]}x{size[1]}>"
                                if size else "<PIL image>"})
            else:
                content.append(dict(c))
        out.append({"role": m["role"], "content": content})
    return out
