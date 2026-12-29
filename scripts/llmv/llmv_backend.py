"""An in-process stand-in for the OpenAI-compatible server llm_verifier wants.

WHY THIS EXISTS. The released library reaches a self-hosted model exactly one
way: an OpenAI-compatible endpoint that returns token-level logprobs, which its
README serves with `vllm serve`. vLLM cannot run on these nodes. Every vLLM
release from 0.20.0 to 0.28.0 ships a wheel linked against `libcudart.so.13`
(checked by reading DT_NEEDED out of all fourteen wheels), CUDA 13 needs driver
>= 580, and every L40S, A100 and A40 in this pool runs driver 570.133.07, which
is CUDA 12.8. Only the eight restricted H100 slots advertise 13.2.

WHAT THIS CHANGES, AND WHAT IT DOES NOT. It replaces the transport only. The
prompt llm_verifier builds, the sampling parameters it asks for, the top-20
logprobs it reads, and its expectation-over-score-tokens formula are all
untouched: `progress.extract_progress_scores` runs on the values this returns
exactly as it would on a vLLM response. What is different from a served model is
the machinery underneath -- HuggingFace `generate` rather than vLLM's engine --
so the arm must be reported as a pipeline-modified judge, in its own row, never
merged with published-recipe rows. That is the campaign's own rule for this
situation (manifest section 6, D2).

Response shape mirrored, and nothing more, because nothing more is read:
    r.choices[0].message.content
    r.choices[0].logprobs.content[i].token / .logprob / .top_logprobs[j].token/.logprob
    r.usage.prompt_tokens / .completion_tokens
`_score_tags_by_prefill` is deliberately NOT supported: it fires only when the
prompt contains `<score_A>`, which is the pairwise path, and the pairwise path
cannot bind images to a trajectory so this arm never uses it.
"""

from __future__ import annotations

import base64
import io
import re
import threading
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image

_DATA_URL = re.compile(r"^data:(image/[a-z]+);base64,(.*)$", re.S)


@dataclass
class _Alt:
    token: str
    logprob: float


@dataclass
class _Pos:
    token: str
    logprob: float
    top_logprobs: list


@dataclass
class _Logprobs:
    content: list


@dataclass
class _Msg:
    content: str


@dataclass
class _Choice:
    message: _Msg
    logprobs: _Logprobs


@dataclass
class _Usage:
    prompt_tokens: int
    completion_tokens: int
    prompt_tokens_details: Any = None
    completion_tokens_details: Any = None


@dataclass
class _Response:
    choices: list
    usage: _Usage
    model: str = ""


def _decode_content(content):
    """OpenAI message content -> (prompt text, [PIL images]) in wire order."""
    if isinstance(content, str):
        return content, []
    text_parts, images = [], []
    for part in content:
        if part.get("type") == "text":
            text_parts.append(part["text"])
        elif part.get("type") == "image_url":
            url = part["image_url"]["url"]
            m = _DATA_URL.match(url)
            if not m:
                raise ValueError("only data: image URLs are supported here")
            raw = base64.b64decode(m.group(2))
            images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
    return "\n".join(text_parts), images


class _Completions:
    def __init__(self, owner):
        self._o = owner

    def create(self, *, model=None, messages=None, max_tokens=4096,
               temperature=1.0, logprobs=True, top_logprobs=20,
               extra_body=None, **_ignored):
        # extra_body carries vLLM's chat_template_kwargs, and llm_verifier always
        # sends {"enable_thinking": False}.  HONOURING IT IS NOT OPTIONAL on a
        # thinking model: left on, Qwen3.5 writes a chain of thought before the
        # `<cN>LETTER</cN>` line, so every call runs toward the 4096-token cap
        # instead of emitting ~10 tokens.  Measured: with thinking on, four
        # episodes did not finish in 100 s.  vLLM would apply this kwarg, so
        # applying it here is what keeps the transport faithful.
        o = self._o
        tpl_kwargs = {}
        if isinstance(extra_body, dict):
            tpl_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
        prompt, images = _decode_content(messages[-1]["content"])
        msg_content = [{"type": "text", "text": prompt}]
        msg_content += [{"type": "image", "image": im} for im in images]
        convo = [{"role": "user", "content": msg_content}]

        with o._lock:
            try:
                inputs = o.processor.apply_chat_template(
                    convo, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt",
                    **tpl_kwargs).to(o.model.device)
            except TypeError:
                # A template that does not take the kwarg; llm_verifier's own
                # vLLM path falls back the same way.
                inputs = o.processor.apply_chat_template(
                    convo, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt").to(o.model.device)
            n_prompt = int(inputs["input_ids"].shape[1])
            with torch.inference_mode():
                out = o.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    # An OpenAI-compatible server applies no other truncation
                    # unless asked; the checkpoint's own generation_config would
                    # otherwise impose top_p/top_k and change the distribution
                    # the library takes its expectation over.
                    top_p=1.0,
                    top_k=0,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            seq = out.sequences[0][n_prompt:]
            scores = out.scores

        tok = o.processor.tokenizer
        positions, pieces = [], []
        for i, tid in enumerate(seq.tolist()):
            # Decoded text, not the raw BPE symbol: a server returns " T", and
            # the library's readout takes the FIRST character after stripping,
            # so a raw "ĠT" would never match a scale letter.
            piece = tok.decode([tid])
            pieces.append(piece)
            if i >= len(scores):
                break
            lp = torch.log_softmax(scores[i][0].float(), dim=-1)
            k = min(top_logprobs, lp.shape[-1])
            vals, idxs = torch.topk(lp, k)
            alts = [_Alt(tok.decode([int(j)]), float(v))
                    for v, j in zip(vals.tolist(), idxs.tolist())]
            positions.append(_Pos(piece, float(lp[tid]), alts))

        text = tok.decode(seq, skip_special_tokens=True)
        return _Response(
            choices=[_Choice(_Msg(text), _Logprobs(positions))],
            usage=_Usage(prompt_tokens=n_prompt,
                         completion_tokens=len(seq)),
            model=model or o.model_id)


class _Chat:
    def __init__(self, owner):
        self.completions = _Completions(owner)


class LocalVLMClient:
    """Quacks like an `openai` client for the one call llm_verifier makes.

    One model, one lock. HuggingFace `generate` is not safe to call
    concurrently on one model instance, so calls serialize. That is not the
    throughput disaster it looks like: each call is a single short generation
    (the progress prompt asks for one `<cN>LETTER</cN>` line) on top of one
    prefill, and the campaign's own 8-frame judge measured 0.85 s per episode on
    this hardware.
    """

    def __init__(self, model_id, revision=None, dtype=torch.bfloat16,
                 attn_implementation="sdpa", device="cuda"):
        from transformers import AutoProcessor
        self.model_id = model_id
        self.revision = revision
        self._lock = threading.Lock()
        self.processor = AutoProcessor.from_pretrained(model_id,
                                                       revision=revision)
        self.model = _load_model(model_id, revision, dtype,
                                 attn_implementation, device)
        self.model.eval()
        self.chat = _Chat(self)

    # llm_verifier probes for these; both must resolve the plain-OpenAI path.
    _llm_verifier_deepseek = False


def _load_model(model_id, revision, dtype, attn_implementation, device):
    """Whichever auto-class this transformers version exposes for a VLM."""
    import transformers
    last = None
    for name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM",
                 "AutoModelForVision2Seq", "AutoModelForCausalLM"):
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            return cls.from_pretrained(
                model_id, revision=revision, dtype=dtype,
                attn_implementation=attn_implementation,
                device_map=device)
        except Exception as exc:  # try the next auto-class
            last = f"{name}: {type(exc).__name__}: {exc}"
    raise RuntimeError(f"no auto-class could load {model_id}; last error {last}")


def demo():
    """Smallest check that fails if the response shape drifts: the library's
    own decoder must read a score out of what this returns."""
    from llm_verifier import progress as P

    pos = [_Pos("<c1>", -0.1, [_Alt("<c1>", -0.1)]),
           _Pos(" T", -0.2, [_Alt(" T", -0.2), _Alt(" A", -2.0)]),
           _Pos("</c1>", -0.1, [_Alt("</c1>", -0.1)])]
    text = "<c1> T</c1>"
    tokens = [p.token for p in pos]
    lps = [[(a.token, a.logprob) for a in p.top_logprobs] for p in pos]
    got = P.extract_progress_scores(text, tokens, lps, 1)
    assert got and got[0] is not None, f"decoder read nothing: {got}"
    assert 0.8 < got[0] <= 1.0, f"expected a near-1.0 progress score, got {got}"
    print("ok: extract_progress_scores reads this response shape ->", got[0])


if __name__ == "__main__":
    demo()
