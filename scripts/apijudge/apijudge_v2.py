"""Proprietary API judges (v2: Claude Opus 5.5 and Gemini 4 Argon) on the audit episodes, with the frame-fed judges' inputs.

    export ANTHROPIC_API_KEY=...                 # your own key; it is never written
    PYTHONPATH=src python scripts/apijudge/apijudge_v2.py --judge claude_opus55 \\
        --index runs/judge/2026-08-08/index --dump data/dump --tag full \\
        --cap-usd 60 [--shard 1] [--workers 6] [--finalize]

Inputs are those of InternVL3-8B, the paper's frame-fed VLM judge: the same
roster spec (``configs/judges.yaml``, read only), so the same
``generic_progress_v1`` prompt, the same 8 frames from ``media.sample_frames``
(pixel hash identical to the campaign's), the same ``Frame{i}: `` prefixes and
the same locked parse rule (``backends.parse_score``).  Frames go over the wire
as lossless PNG at the clip's own 512x288 size.

Layout matches the campaign, so ``scripts/report_card.py --scores`` reads it::

    runs/apijudge-2026-11/<tag>/<judge>/video/shard-00007/scores.jsonl
    runs/apijudge-2026-11/<tag>/<judge>/video/shard-00007/manifest.json

An episode whose request fails after all retries is NOT written, so the next
invocation retries it.  A shard gets its manifest when every episode has a
row.  ``--finalize`` writes ``api_error`` rows (score None) for what is left
and closes the shard, except when episodes were skipped at the spend cap.  The
cap counts every billed row of this judge in every tag.  Each request in flight
holds a reserve equal to one reply's worst-case cost, and no request starts
unless spend plus all reserves stays under the cap, so the cap is hard.

Keys are read from the environment and never written: error text is redacted
before it is stored or printed.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from robojudge import io as rjio                       # noqa: E402
from robojudge.judge import backends as backmod        # noqa: E402
from robojudge.judge import media as mediamod          # noqa: E402
from robojudge.judge import prompts as promptmod       # noqa: E402
from robojudge.judge.episodes import episode_video_path, read_index, shard_name  # noqa: E402
from robojudge.judge.spec import load_roster, roster_fingerprint  # noqa: E402

RUNS = REPO / "runs" / "apijudge-2026-11"
#: the roster judge whose inputs and parse rule the API judges copy
SOURCE_JUDGE = "internvl3_8b"

#: USD per 1M tokens, standard tier.  Read 2026-11-07 from the Claude API model table
#: and aistudio.google.com/docs/pricing (Gemini 4 Argon rises to 4/20 on 2026-12-01;
#: the run ends before that).  v1 also had gpt6_astra; we dropped it as too
#: expensive, and its 20 smoke rows stay a logged smoke made with apijudge.py.
JUDGES = {
    "claude_opus55": {
        "provider": "anthropic", "model": "claude-opus-5-5",
        "effort": "low",                    # lowest; thinking cannot be disabled (400)
        "max_output_tokens": 8192,          # thinking included
        "price": {"input": 4.0, "cached_input": 0.20, "cache_write": 5.0, "output": 20.0},
        "reserve_usd": 0.18,                # 8,192 x 20/1M + input: one reply's worst case
    },
    "gemini4_argon": {
        "provider": "gemini", "model": "gemini-4-argon",
        "thinking_level": "LOW",            # lowest the model accepts
        "media_resolution": None,           # provider default
        "max_output_tokens": 8192,
        "price": {"input": 2.0, "cached_input": 2.0, "output": 10.0},
        "reserve_usd": 0.11,                # 8,192 x 10/1M + input: one reply's worst case
    },
}
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}
RETRY_HTTP = {408, 409, 429, 500, 502, 503, 504, 529}
MAX_TRIES = 8
TIMEOUT_S = 1200   # Gemini 4 guide: allow at least 20 minutes per call

#: the key prefixes (OpenAI and Anthropic share the first), split so a grep for them
#: over our files finds real keys only
OA_PREFIX, GM_PREFIX = "s" + "k-", "AI" + "za"
_KEY_PATTERNS = re.compile(OA_PREFIX + r"[A-Za-z0-9_\-]{6,}|" + GM_PREFIX + r"[0-9A-Za-z_\-]{6,}")


def redact(text: str) -> str:
    for env in KEY_ENV.values():
        v = os.environ.get(env)
        if v:
            text = text.replace(v, "<redacted>")
    return _KEY_PATTERNS.sub("<redacted>", text)


#: opaque base64 blobs (Claude thinking signatures, Gemini thought signatures, OpenAI
#: encrypted reasoning) that carry nothing we read and can match a key pattern by chance
OPAQUE_KEYS = {"signature", "encrypted_content", "thoughtSignature", "thought_signature"}


def strip_opaque(o):
    """Drop the opaque blobs from a stored reply."""
    if isinstance(o, dict):
        drop = OPAQUE_KEYS | ({"data"} if o.get("type") == "redacted_thinking" else set())
        return {k: strip_opaque(v) for k, v in o.items() if k not in drop}
    if isinstance(o, list):
        return [strip_opaque(v) for v in o]
    return o


def png_b64(img) -> tuple[str, str]:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    b = buf.getvalue()
    return base64.b64encode(b).decode("ascii"), hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------
# request bodies: the BuiltPrompt's content list, block for block
# ---------------------------------------------------------------------------

def anthropic_body(cfg: dict, content: list, temperature: float | None) -> dict:
    parts = []
    for c in content:
        if c["type"] == "text":
            parts.append({"type": "text", "text": c["text"]})
        else:
            parts.append({"type": "image", "source": {"type": "base64",
                                                      "media_type": "image/png",
                                                      "data": c["b64"]}})
    # no "thinking" field: Opus 5.5 runs adaptive thinking and 400s on "disabled";
    # no sampling fields: they 400 on this model; no server-side fallbacks, so a
    # refusal stays a refusal of this judge and never becomes another model's score
    assert temperature is None, "claude-opus-5-5 rejects temperature"
    return {"model": cfg["model"], "max_tokens": cfg["max_output_tokens"],
            "output_config": {"effort": cfg["effort"]},
            "messages": [{"role": "user", "content": parts}]}


def gemini_body(cfg: dict, content: list, temperature: float | None) -> dict:
    parts = []
    for c in content:
        if c["type"] == "text":
            parts.append({"text": c["text"]})
        else:
            p = {"inline_data": {"mime_type": "image/png", "data": c["b64"]}}
            if cfg["media_resolution"]:
                p["media_resolution"] = {"level": cfg["media_resolution"]}
            parts.append(p)
    gen = {"maxOutputTokens": cfg["max_output_tokens"],
           "thinkingConfig": {"thinkingLevel": cfg["thinking_level"]}}
    if temperature is not None:
        gen["temperature"] = temperature
    return {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen}


def post(cfg: dict, body: dict) -> dict:
    key = os.environ.get(KEY_ENV[cfg["provider"]])
    if not key:
        raise RuntimeError(f"{KEY_ENV[cfg['provider']]} is not set")
    if cfg["provider"] == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    else:
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{cfg['model']}:generateContent")
        headers = {"x-goog-api-key": key}
    headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.load(r)


class ApiError(Exception):
    def __init__(self, msg: str, http: int | None, retryable: bool):
        super().__init__(msg)
        self.http, self.retryable = http, retryable


def call(cfg: dict, body: dict) -> tuple[dict, int]:
    """POST with exponential backoff.  Returns (response, tries)."""
    for tries in range(1, MAX_TRIES + 1):
        try:
            return post(cfg, body), tries
        except urllib.error.HTTPError as e:
            detail = redact(e.read().decode("utf-8", "replace")[:600])
            err = ApiError(f"HTTP {e.code}: {detail}", e.code, e.code in RETRY_HTTP)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            err = ApiError(redact(f"{type(e).__name__}: {e}"), None, True)
        if not err.retryable or tries == MAX_TRIES:
            raise err
        time.sleep(min(300, 4 * 2 ** (tries - 1)) * (0.5 + random.random()))
    raise AssertionError("unreachable")


def read_reply(cfg: dict, resp: dict) -> dict:
    """Answer text, token usage and the provider's resolved model version."""
    if cfg["provider"] == "anthropic":
        # text blocks only; thinking blocks (empty under the default display) are not read
        text = "".join(b.get("text", "") for b in resp.get("content") or []
                       if b.get("type") == "text")
        u = resp.get("usage") or {}
        cached = u.get("cache_read_input_tokens", 0) or 0
        written = u.get("cache_creation_input_tokens", 0) or 0   # 0 here: no cache_control
        return {"text": text, "model_version": resp.get("model"),
                "response_id": resp.get("id"), "status": resp.get("stop_reason"),
                "finish": resp.get("stop_reason"),
                "block": (resp.get("stop_details") or {}).get("category"),
                # input_tokens excludes cache reads and writes on this API; add them
                # back so cost_usd prices each at its own rate
                "input_tokens": (u.get("input_tokens", 0) or 0) + cached + written,
                "cached_tokens": cached, "cache_write_tokens": written,
                "output_tokens": u.get("output_tokens", 0) or 0,   # thinking included
                "reasoning_tokens": (u.get("output_tokens_details") or {}).get(
                    "thinking_tokens")}
    cand = (resp.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts") or []
                   if not p.get("thought"))
    u = resp.get("usageMetadata") or {}
    thoughts = u.get("thoughtsTokenCount", 0) or 0
    return {"text": text, "model_version": resp.get("modelVersion"),
            "response_id": resp.get("responseId"), "status": None,
            "finish": cand.get("finishReason"),
            "block": (resp.get("promptFeedback") or {}).get("blockReason"),
            "input_tokens": u.get("promptTokenCount", 0),
            "cached_tokens": u.get("cachedContentTokenCount", 0) or 0,
            # thinking is billed as output
            "output_tokens": (u.get("candidatesTokenCount", 0) or 0) + thoughts,
            "reasoning_tokens": thoughts}


def cost_usd(cfg: dict, r: dict) -> float:
    p = cfg["price"]
    written = r.get("cache_write_tokens", 0)
    fresh = r["input_tokens"] - r["cached_tokens"] - written
    return (fresh * p["input"] + r["cached_tokens"] * p["cached_input"]
            + written * p.get("cache_write", p["input"])
            + r["output_tokens"] * p["output"]) / 1e6


# ---------------------------------------------------------------------------
# one episode
# ---------------------------------------------------------------------------

def score_episode(judge_id: str, cfg: dict, spec, episode, dump: Path,
                  temperature: float | None) -> dict:
    path = episode_video_path(dump, episode)
    sampled = mediamod.sample_frames(path, int(spec.n_frames))
    built = promptmod.build(dataclasses.replace(spec, id=judge_id), episode, "video",
                            frames=sampled.frames, media=sampled.record())
    content, png_shas = [], []
    for c in built.messages[-1]["content"]:
        if c["type"] == "image":
            b64, sha = png_b64(c["image"])
            content.append({"type": "image", "b64": b64})
            png_shas.append(sha)
        else:
            content.append({"type": "text", "text": c["text"]})
    body = (anthropic_body if cfg["provider"] == "anthropic" else gemini_body)(
        cfg, content, temperature)
    t0 = time.time()
    resp, tries = call(cfg, body)
    latency = time.time() - t0
    rep = read_reply(cfg, resp)
    score, status = backmod.parse_score(rep["text"], spec)
    if rep["finish"] == "refusal":
        # a refusal's partial text is to be discarded, even if it holds an answer
        score, status = None, "refusal"
    media = sampled.record()
    media["png_sha256"] = png_shas
    return {
        "episode_id": episode.episode_id, "judge_id": judge_id, "arm": "video",
        "score": score, "parse_status": status, "raw_output": rep["text"],
        "n_input_tokens": rep["input_tokens"], "n_generated_tokens": rep["output_tokens"],
        "n_video_frames": len(png_shas), "latency_s": round(latency, 3),
        "extra": {"prompt_digest": built.digest(), "prompt_sha256": built.prompt_sha256,
                  "user_text_sha256": rjio.sha256_bytes(built.user_text.encode()),
                  "model_version": rep["model_version"], "response_id": rep["response_id"],
                  "finish": rep["finish"], "block": rep.get("block"),
                  "response_status": rep["status"], "cached_tokens": rep["cached_tokens"],
                  "reasoning_tokens": rep["reasoning_tokens"], "tries": tries,
                  "cost_usd": round(cost_usd(cfg, rep), 6), "raw_response": strip_opaque(resp)},
        "policy": episode.policy, "session_id": episode.session_id,
        "slot": episode.slot, "view": episode.view, "media": media,
    }


# ---------------------------------------------------------------------------
# shards and spend
# ---------------------------------------------------------------------------

def rows_of(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue   # torn last line from a killed job
    return out


def repair_torn(p: Path) -> None:
    """A killed job can leave a torn last line; the next append would glue a row to it.
    Keep the file as found (``.torn-<utc>``) and rewrite it with the valid lines only."""
    if not p.is_file():
        return
    raw = p.read_text(encoding="utf-8")
    lines = raw.splitlines()
    good = [l for l in lines if _parses(l)]
    if len(good) == len(lines) and (not raw or raw.endswith("\n")):
        return
    p.rename(p.with_name(f"{p.name}.torn-{rjio.utc_now_iso().replace(':', '')}"))
    p.write_text("".join(l + "\n" for l in good), encoding="utf-8")


def _parses(line: str) -> bool:
    try:
        json.loads(line)
        return True
    except json.JSONDecodeError:
        return False


def spent_so_far(judge_id: str) -> float:
    return sum((r.get("extra") or {}).get("cost_usd", 0.0)
               for p in RUNS.glob(f"*/{judge_id}/video/shard-*/scores.jsonl")
               for r in rows_of(p))


def run_shard(args, judge_id, cfg, roster, spec, episodes, k, budget) -> str:
    out = RUNS / args.tag / judge_id / "video" / shard_name(k)
    if (out / rjio.MANIFEST_NAME).is_file():
        return "complete"
    out.mkdir(parents=True, exist_ok=True)
    scores_path = out / "scores.jsonl"
    repair_torn(scores_path)
    done = {r["episode_id"] for r in rows_of(scores_path)}
    todo = [e for e in episodes if e.episode_id not in done]
    lock = threading.Lock()
    errors: dict[str, str] = {}

    def one(e):
        with lock:
            if budget["spent"] + budget["reserve"] + budget["per_episode"] > budget["cap"]:
                raise ApiError("spend cap reached", None, False)
            budget["reserve"] += budget["per_episode"]
        row = None
        try:
            row = score_episode(judge_id, cfg, spec, e, Path(args.dump), args.temperature)
            return row
        finally:
            with lock:
                budget["reserve"] -= budget["per_episode"]
                if row is not None:
                    budget["spent"] += row["extra"]["cost_usd"]

    with open(scores_path, "a", encoding="utf-8") as fh, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(one, e): e for e in todo}
        for f in as_completed(futs):
            e = futs[f]
            try:
                row = f.result()
            except Exception as exc:   # noqa: BLE001  one episode never kills a shard
                errors[e.episode_id] = redact(f"{type(exc).__name__}: {exc}")[:800]
                continue
            fh.write(json.dumps(row) + "\n")
            fh.flush()

    if errors:
        with open(out / "errors.jsonl", "a", encoding="utf-8") as fh:
            for eid, msg in errors.items():
                fh.write(json.dumps({"episode_id": eid, "at": rjio.utc_now_iso(),
                                     "error": msg}) + "\n")
    capped = {k2 for k2, v in errors.items() if "spend cap reached" in v}
    if errors and args.finalize and not capped:
        with open(scores_path, "a", encoding="utf-8") as fh:
            for e in episodes:
                if e.episode_id in errors:
                    fh.write(json.dumps({
                        "episode_id": e.episode_id, "judge_id": judge_id, "arm": "video",
                        "score": None, "parse_status": "api_error", "raw_output": "",
                        "error": errors[e.episode_id], "policy": e.policy,
                        "session_id": e.session_id, "slot": e.slot}) + "\n")
        errors = {}
    if errors:
        return (f"partial ({len(errors)} failed, {len(capped)} of them skipped at the "
                f"spend cap; rerun to retry)")

    rows = {r["episode_id"]: r for r in rows_of(scores_path)}   # last row wins
    final = [rows[e.episode_id] for e in episodes]
    versions = sorted({str((r.get("extra") or {}).get("model_version")) for r in final})
    rjio.write_manifest(
        out,
        inputs=[{"path": str(Path(args.index) / "episodes.jsonl"),
                 "sha256": rjio.sha256_file(Path(args.index) / "episodes.jsonl")},
                {"path": str(args.dump), "sha256": "dump root (not rehashed here)"}],
        config={"command": "apijudge", "tag": args.tag, "shard": k, "arm": "video",
                "judge_id": judge_id, "api": {k2: v for k2, v in cfg.items()},
                "temperature": args.temperature,
                "inputs_copied_from": roster_fingerprint(roster, spec)},
        row_counts={"episodes_in_shard": len(episodes),
                    "parse_ok": sum(r["parse_status"] == backmod.PARSE_OK for r in final),
                    "parse_failed": sum(r.get("score") is None for r in final),
                    "api_error": sum(r["parse_status"] == "api_error" for r in final)},
        extra={"model_versions_returned": versions,
               "spend_usd_shard": round(sum((r.get("extra") or {}).get("cost_usd", 0.0)
                                            for r in rows_of(scores_path)), 4)})
    return "complete"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--judge", required=True, choices=sorted(JUDGES))
    ap.add_argument("--index", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cap-usd", type=float, required=True,
                    help="hard cap for this judge, summed over every tag")
    ap.add_argument("--shard", type=int, action="append")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args()

    cfg = JUDGES[args.judge]
    roster = load_roster()
    spec = roster.get(SOURCE_JUDGE)
    episodes, shards = read_index(args.index)
    budget = {"cap": args.cap_usd, "spent": spent_so_far(args.judge), "reserve": 0.0,
              "per_episode": cfg["reserve_usd"]}
    print(f"[apijudge] {args.judge} tag={args.tag} spent so far "
          f"{budget['spent']:.2f} of cap {args.cap_usd:.2f} USD", flush=True)
    ks = args.shard if args.shard else range(shards["n_shards"])
    for k in ks:
        s = shards["shards"][k]
        status = run_shard(args, args.judge, cfg, roster, spec,
                           episodes[s["start"]:s["stop"]], k, budget)
        print(f"[apijudge] {args.judge} {shard_name(k)} {status}; "
              f"spent {budget['spent']:.2f} USD", flush=True)
        if budget["spent"] + budget["per_episode"] > budget["cap"]:
            print("[apijudge] spend cap reached, stopping", flush=True)
            break


if __name__ == "__main__":
    main()
