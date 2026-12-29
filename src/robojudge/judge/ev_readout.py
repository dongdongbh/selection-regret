"""Expected-value (EV) readout: a separate path, no existing arm changes.

Review 3 asked whether the discrete 1-5 readout, not the backbone, causes the
winner instability.  This path reads a continuous score from the SAME model,
prompt, frames and greedy decoder:

1. build the inputs exactly as the campaign backend does (``_prepare_inputs``);
2. run the same greedy ``generate``, keeping the per-step logits, so the model's
   own answer prefix is teacher-forced by construction (greedy = its own text);
3. find the generated token that carries the parsed score digit (same parse
   rule as ``backends.parse_score``, last match wins);
4. at that step, restrict the next-token distribution to the tokens for 1..5
   (same surface form as the emitted token, e.g. with or without a leading
   space marker), renormalise, and record p1..p5, ev = sum k*p_k, the argmax
   and the restricted mass before renormalisation.

Primary distribution = raw logits (``output_logits``), i.e. the model's own
next-token distribution at temperature 1.  The processed scores the greedy
decoder actually ranked (after any shipped logits processor such as a
repetition penalty) are recorded alongside as ``p_processed``.

Only the ``make_ev_backend`` factory touches the campaign classes, and it
subclasses them; nothing in ``backends.py`` is modified.
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

from . import backends as backmod
from .spec import JudgeSpec

EV_ARM = "video_ev"
DIGITS = ("1", "2", "3", "4", "5")


def score_char_pos(text: str, spec: JudgeSpec) -> int | None:
    """Character offset of the digit ``parse_score`` reads, or None.

    Mirrors ``backends.parse_score`` route for route: answer tag first, the
    roster regex (last match), then a bare in-range number inside the tag.
    """
    if not text or not text.strip():
        return None
    haystack, offset, inside = text, 0, False
    if spec.answer_tag:
        m = re.search(rf"<{spec.answer_tag}>(.*?)</{spec.answer_tag}>", text,
                      re.DOTALL | re.IGNORECASE)
        if m:
            haystack, offset, inside = m.group(1), m.start(1), True
    hits = list(re.finditer(spec.answer_regex, haystack))
    if hits:
        return offset + hits[-1].start(1)
    if inside:
        lo, hi = spec.score_range
        bare = list(re.finditer(r"-?\d+(?:\.\d+)?", haystack))
        if bare and lo <= float(bare[-1].group(0)) <= hi:
            return offset + bare[-1].start(0)
    return None


def locate_step(decode, gen_ids: Sequence[int], pos: int) -> int:
    """Smallest step i whose decoded prefix gen[:i+1] reaches past ``pos``."""
    lo, hi = 0, len(gen_ids) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if len(decode(gen_ids[:mid + 1])) > pos:
            hi = mid
        else:
            lo = mid + 1
    return lo


def candidate_ids(tokenizer, emitted_id: int) -> tuple[list[int], str]:
    """Token ids for 1..5 in the same surface form as the emitted digit token."""
    raw = tokenizer.convert_ids_to_tokens(int(emitted_id))
    digs = [d for d in DIGITS if d in raw]
    if (len(digs) != 1 or raw.count(digs[0]) != 1
            or raw.replace(digs[0], "").strip("Ġ▁ ")):
        raise ValueError(f"emitted token {raw!r} is not a single score digit")
    ids = [tokenizer.convert_tokens_to_ids(raw.replace(digs[0], d)) for d in DIGITS]
    unk = getattr(tokenizer, "unk_token_id", None)
    if any(i is None or (unk is not None and i == unk) for i in ids):
        raise ValueError(f"no single token for every digit in form {raw!r}")
    if int(emitted_id) not in ids:
        raise ValueError("emitted id not among its own digit candidates")
    return [int(i) for i in ids], raw


def restricted(logits_row, ids: Sequence[int]) -> dict[str, Any]:
    """p1..p5 renormalised over ``ids``, their EV, argmax and raw mass."""
    import torch
    lp = torch.log_softmax(logits_row.float(), dim=-1)
    sel = lp[list(ids)]
    mass = float(torch.exp(sel).sum())
    p = torch.softmax(sel, dim=-1).tolist()
    return {"p": [round(x, 8) for x in p],
            "ev": sum((k + 1) * x for k, x in enumerate(p)),
            "argmax": int(max(range(5), key=lambda k: p[k])) + 1,
            "mass": mass}


def readout(tokenizer, decode, gen_ids: Sequence[int], text: str,
            spec: JudgeSpec, logits: Sequence, scores: Sequence) -> dict[str, Any]:
    pos = score_char_pos(text, spec)
    if pos is None:
        return {"ev_status": "no_digit"}
    i = locate_step(decode, gen_ids, pos)
    ids, raw = candidate_ids(tokenizer, gen_ids[i])
    main = restricted(logits[i][0], ids)
    proc = restricted(scores[i][0], ids)
    if not math.isfinite(main["mass"]):
        return {"ev_status": "nonfinite"}
    return {"ev_status": "ok", "ev": main["ev"], "p": main["p"],
            "ev_argmax": main["argmax"], "restricted_mass": main["mass"],
            "p_processed": proc["p"], "ev_processed": proc["ev"],
            "argmax_processed": proc["argmax"],
            "digit_step": int(i), "digit_token": raw, "digit_ids": ids}


def score_ev(self, prompt) -> backmod.ScoreResult:  # pragma: no cover - GPU
    import time
    import torch

    t0 = time.time()
    inputs, meta = self._prepare_inputs(prompt)
    inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v)
              for k, v in inputs.items()}
    n_in = int(inputs["input_ids"].shape[-1])
    with torch.inference_mode():
        out = self.model.generate(
            **inputs,
            do_sample=self.spec.do_sample,
            max_new_tokens=self.spec.max_new_tokens,
            temperature=None, top_p=None, top_k=None,
            return_dict_in_generate=True, output_logits=True, output_scores=True,
        )
    gen = out.sequences[0][n_in:]
    gen_ids = [int(x) for x in gen]

    def decode(ids):
        return self.processor.batch_decode(
            [ids], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    text = decode(gen_ids)
    discrete, status = backmod.parse_score(text, self.spec)
    ev = readout(self.processor.tokenizer, decode, gen_ids, text, self.spec,
                 out.logits, out.scores)
    return backmod.ScoreResult(
        episode_id=prompt.episode_id, judge_id=self.spec.id, arm=EV_ARM,
        score=ev.get("ev"), parse_status=status, raw_output=text,
        n_input_tokens=n_in, n_generated_tokens=len(gen_ids),
        n_video_frames=meta.get("n_video_frames"),
        latency_s=round(time.time() - t0, 3),
        extra={"prompt_digest": prompt.digest(), **meta,
               "discrete_score_rerun": discrete, **ev},
    )


def make_ev_backend(spec: JudgeSpec, *, device_map: str = "auto"):
    """The campaign backend for ``spec`` with ``score`` swapped for ``score_ev``."""
    base = backmod.BACKENDS[spec.family]
    if not issubclass(base, backmod.HFGenerativeBackend):
        raise ValueError(f"{spec.id}: EV readout needs a generative judge")

    class EVBackend(base):
        score = score_ev

        def load(self):
            super().load()
            self.load_info["readout"] = ("ev: raw-logit next-token distribution "
                                         "restricted to digits 1..5 at the "
                                         "parsed score step")

    EVBackend.__name__ = f"EV{base.__name__}"
    return EVBackend(spec, device_map=device_map)
