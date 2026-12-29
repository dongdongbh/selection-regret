"""Streaming parser for the RoboArena evaluation dump.

Layout (see ``data/dump/README.md``)::

    <dump>/global_metadata.yaml
    <dump>/evaluation_sessions/<session_id>/metadata.yaml
    <dump>/evaluation_sessions/<session_id>/A_<policy>/{*.mp4,*.npz}
    <dump>/evaluation_sessions/<session_id>/B_<policy>/...
    <dump>/evaluation_sessions/<session_id>/C_<policy>/...   # up to G

The human preference is a single double-blind A-vs-B judgement per session;
slots C..G are extra rollouts of the same instruction that carry episodes but
no pairwise comparison.  One output row per session.  Malformed sessions are
skipped, counted and listed in ``failures.jsonl`` — the run never crashes.

Validation contract (applied to every session and every slot A..G):

* ``metadata.yaml`` parses to a mapping, and every text field is a string or
  absent — nothing is ``str()``-coerced, a non-string is a failure, not a cast;
* ``preference`` is a string in :data:`VALID_PREFERENCES`.  Any other value is
  a per-session failure *and* makes the ``parse`` command exit non-zero (2):
  an unknown preference value is an unencodable protocol change, not a bad row;
* every ``policies`` key is a known slot letter, and every slot value is a
  mapping whose ``policy_name`` is a non-empty **string** — policy names decide
  the >=600-episode primary set, so a list/dict/bool must never become a name;
* the numeric slot fields are real finite numbers when present (booleans and
  numeric-looking strings are rejected, never coerced); an absent key gives a
  null cell and is counted in the manifest;
* at most one episode directory per slot letter — a duplicate ``A_*`` would
  otherwise silently replace the other one's file list;
* the metadata slot count and the episode-directory count are reconciled per
  row: ``n_policy_slots``, ``n_episode_dirs``, ``slot_dir_mismatch``.

Anything unexpected that is *not* covered above still cannot crash the run: the
per-session call is wrapped in a broad ``except Exception`` that routes the
exception class and its traceback into ``failures.jsonl``.

Video/npz payloads are never opened here: paths only.
"""

from __future__ import annotations

import json
import math
import os
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from . import io as rjio

SESSIONS_DIRNAME = "evaluation_sessions"
GLOBAL_METADATA = "global_metadata.yaml"
SESSIONS_FILE = "sessions.parquet"
FAILURES_FILE = "failures.jsonl"
INPUT_DIGESTS_FILE = "input_digests.txt"

#: the only preference values the protocol knows how to encode
VALID_PREFERENCES = ("A", "B", "TIE")

#: slot letters that can appear in a session's ``policies`` mapping
SLOT_LETTERS = tuple("ABCDEFG")

#: per-slot fields that must be real finite numbers when present
NUMERIC_SLOT_FIELDS = ("binary_success", "partial_success", "duration")

#: top-level fields that must be strings when present
TEXT_FIELDS = (
    "session_creation_timestamp",
    "session_completion_timestamp",
    "evaluation_location",
    "evaluator_name",
    "language_instruction",
    "longform_feedback",
)

VIDEO_SUFFIXES = (".mp4",)

#: failures.jsonl is truncated at this many characters of traceback
MAX_TRACEBACK_CHARS = 4000

SESSION_SCHEMA = pa.schema(
    [
        ("session_id", pa.string()),
        ("session_creation_timestamp", pa.string()),
        ("session_completion_timestamp", pa.string()),
        ("evaluation_location", pa.string()),
        ("evaluator_name", pa.string()),
        ("language_instruction", pa.string()),
        ("longform_feedback", pa.string()),
        ("preference", pa.string()),
        ("n_policy_slots", pa.int32()),
        ("n_episode_dirs", pa.int32()),
        ("slot_dir_mismatch", pa.bool_()),
        ("policy_a", pa.string()),
        ("policy_b", pa.string()),
        ("a_binary_success", pa.float64()),
        ("a_partial_success", pa.float64()),
        ("a_duration", pa.float64()),
        ("b_binary_success", pa.float64()),
        ("b_partial_success", pa.float64()),
        ("b_duration", pa.float64()),
        ("a_dir", pa.string()),
        ("b_dir", pa.string()),
        ("a_videos", pa.list_(pa.string())),
        ("b_videos", pa.list_(pa.string())),
        ("episode_slots", pa.list_(pa.string())),
        ("episode_policies", pa.list_(pa.string())),
    ]
)


class MalformedSession(Exception):
    """Raised per-session; caught by :func:`parse_dump` and logged."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass
class ParseStats:
    parsed: int = 0
    skipped: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    preference_counts: dict[str, int] = field(default_factory=dict)
    unexpected_preferences: dict[str, int] = field(default_factory=dict)
    episode_counts: dict[str, int] = field(default_factory=dict)
    total_episodes: int = 0
    #: exception classes seen by the broad per-session handler
    exception_classes: dict[str, int] = field(default_factory=dict)
    #: slot fields that were absent (never coerced, stored as null)
    missing_numeric_fields: dict[str, int] = field(default_factory=dict)
    #: reconciliation histogram, keyed "slots=<n>,dirs=<m>"
    slot_dir_pairs: dict[str, int] = field(default_factory=dict)
    #: rows whose metadata slot count != episode-directory count
    slot_dir_mismatches: int = 0


@dataclass
class SlotRecord:
    """One validated ``policies`` entry."""

    name: str
    values: dict[str, float | None]
    missing: list[str]


def iter_session_dirs(dump_dir: str | Path) -> Iterator[os.DirEntry]:
    """Yield session directories in sorted order, one ``scandir`` pass.

    Streaming: never materialises the ~90k-file tree.
    """
    sessions_root = Path(dump_dir) / SESSIONS_DIRNAME
    if not sessions_root.is_dir():
        raise FileNotFoundError(f"no {SESSIONS_DIRNAME}/ under {dump_dir}")
    with os.scandir(sessions_root) as it:
        entries = [e for e in it if e.is_dir()]
    entries.sort(key=lambda e: e.name)
    yield from entries


# --------------------------------------------------------------------------
# structural validation
# --------------------------------------------------------------------------


def _text_field(meta: dict[str, Any], key: str) -> str:
    """Return a string field, or "" if absent.  Never coerces a non-string."""
    if key not in meta:
        return ""
    value = meta[key]
    if value is None:
        return ""
    if not isinstance(value, str):
        raise MalformedSession("non_string_field", f"{key}:{type(value).__name__}")
    return value


def validate_slot(slot: str, entry: Any) -> SlotRecord:
    """Validate one ``policies[slot]`` entry (any slot A..G).

    Raises :class:`MalformedSession` on any structural violation; never
    coerces.
    """
    if not isinstance(entry, dict):
        raise MalformedSession("slot_not_mapping", f"{slot}:{type(entry).__name__}")
    if "policy_name" not in entry:
        raise MalformedSession("missing_policy_name", slot)
    name = entry["policy_name"]
    if not isinstance(name, str):
        raise MalformedSession("policy_name_not_string",
                               f"{slot}:{type(name).__name__}")
    if not name.strip():
        raise MalformedSession("policy_name_empty", slot)

    values: dict[str, float | None] = {}
    missing: list[str] = []
    for key in NUMERIC_SLOT_FIELDS:
        if key not in entry or entry[key] is None:
            values[key] = None
            missing.append(f"{slot}.{key}")
            continue
        value = entry[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise MalformedSession("non_numeric_field",
                                   f"{slot}.{key}:{type(value).__name__}")
        if not math.isfinite(float(value)):
            raise MalformedSession("non_finite_field", f"{slot}.{key}:{value!r}")
        values[key] = float(value)
    return SlotRecord(name=name, values=values, missing=missing)


def _validate_policies(policies: Any) -> dict[str, SlotRecord]:
    if not isinstance(policies, dict) or not policies:
        raise MalformedSession("missing_policies",
                               type(policies).__name__ if policies is not None else "")
    unknown = sorted(
        repr(k) for k in policies
        if not (isinstance(k, str) and k in SLOT_LETTERS)
    )
    if unknown:
        raise MalformedSession("unknown_policy_slot", ",".join(unknown))
    for slot in ("A", "B"):
        if slot not in policies:
            raise MalformedSession("missing_side", slot)
    # validate EVERY slot, not just the compared pair
    return {slot: validate_slot(slot, policies[slot])
            for slot in SLOT_LETTERS if slot in policies}


def _scan_session_dir(session_path: Path) -> dict[str, list[str]]:
    """Map slot letter -> sorted relative file paths of that episode dir.

    Two directories claiming the same slot letter (``A_x`` and ``A_y``) are a
    structural failure: silently keeping one of them would misreport the
    episode paths for that side.
    """
    out: dict[str, list[str]] = {}
    seen: dict[str, str] = {}
    with os.scandir(session_path) as it:
        entries = sorted((e for e in it if e.is_dir()), key=lambda e: e.name)
    for entry in entries:
        name = entry.name
        if len(name) < 2 or name[0] not in SLOT_LETTERS or name[1] != "_":
            continue
        letter = name[0]
        if letter in seen:
            raise MalformedSession("duplicate_slot_dir",
                                   f"{letter}:{seen[letter]},{name}")
        seen[letter] = name
        with os.scandir(entry.path) as inner:
            files = sorted(f.name for f in inner if f.is_file())
        out[letter] = [f"{name}/{f}" for f in files]
    return out


def parse_session(session_path: str | Path, dump_dir: str | Path) -> dict[str, Any]:
    """Parse one session directory into a tidy row.

    Raises :class:`MalformedSession` for anything the protocol cannot encode.
    """
    session_path = Path(session_path)
    dump_dir = Path(dump_dir)
    session_id = session_path.name
    meta_path = session_path / "metadata.yaml"
    if not meta_path.is_file():
        raise MalformedSession("missing_metadata", str(meta_path))
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise MalformedSession("yaml_error", str(exc)) from exc
    if not isinstance(meta, dict):
        raise MalformedSession("metadata_not_mapping", type(meta).__name__)

    if "preference" not in meta or meta["preference"] is None:
        raise MalformedSession("missing_preference", "")
    preference = meta["preference"]
    if not isinstance(preference, str):
        raise MalformedSession("unexpected_preference",
                               f"<{type(preference).__name__}>{preference!r}")
    if preference not in VALID_PREFERENCES:
        raise MalformedSession("unexpected_preference", preference)

    slot_records = _validate_policies(meta.get("policies"))
    slots = [s for s in SLOT_LETTERS if s in slot_records]
    episode_policies = [slot_records[s].name for s in slots]

    slot_files = _scan_session_dir(session_path)
    rel_prefix = f"{SESSIONS_DIRNAME}/{session_id}"

    def _videos(slot: str) -> list[str]:
        return [
            f"{rel_prefix}/{f}"
            for f in slot_files.get(slot, [])
            if f.lower().endswith(VIDEO_SUFFIXES)
        ]

    def _dir(slot: str) -> str:
        files = slot_files.get(slot, [])
        return f"{rel_prefix}/{files[0].split('/')[0]}" if files else ""

    a, b = slot_records["A"], slot_records["B"]
    row = {
        "session_id": session_id,
        "session_creation_timestamp": _text_field(meta, "session_creation_timestamp"),
        "session_completion_timestamp": _text_field(meta, "session_completion_timestamp"),
        "evaluation_location": _text_field(meta, "evaluation_location"),
        "evaluator_name": _text_field(meta, "evaluator_name"),
        "language_instruction": _text_field(meta, "language_instruction"),
        "longform_feedback": _text_field(meta, "longform_feedback"),
        "preference": preference,
        "n_policy_slots": len(slots),
        "n_episode_dirs": len(slot_files),
        "slot_dir_mismatch": len(slots) != len(slot_files),
        "policy_a": a.name,
        "policy_b": b.name,
        "a_binary_success": a.values["binary_success"],
        "a_partial_success": a.values["partial_success"],
        "a_duration": a.values["duration"],
        "b_binary_success": b.values["binary_success"],
        "b_partial_success": b.values["partial_success"],
        "b_duration": b.values["duration"],
        "a_dir": _dir("A"),
        "b_dir": _dir("B"),
        "a_videos": _videos("A"),
        "b_videos": _videos("B"),
        "episode_slots": slots,
        "episode_policies": episode_policies,
    }
    row["_missing_numeric_fields"] = [m for s in slots for m in slot_records[s].missing]
    return row


def parse_dump(dump_dir: str | Path, out_dir: str | Path, *,
               force: bool = False, progress: bool = True) -> tuple[Path, ParseStats]:
    """Stream the dump into ``sessions.parquet`` + ``failures.jsonl`` + manifest.

    The run directory is built in ``<out>.tmp`` and published with a single
    rename, and it refuses to write over existing freeze artifacts without
    ``force`` (see :func:`robojudge.io.staged_out_dir`).
    """
    dump_dir = Path(dump_dir)
    stats = ParseStats()
    final_out = Path(out_dir)

    with rjio.staged_out_dir(final_out, force=force) as out:
        rows: list[dict[str, Any]] = []
        digests: list[tuple[str, str]] = []
        failures_path = out / FAILURES_FILE

        with open(failures_path, "w", encoding="utf-8") as fail_fh:
            for entry in iter_session_dirs(dump_dir):
                session_path = Path(entry.path)
                meta_path = session_path / "metadata.yaml"
                if meta_path.is_file():
                    digests.append(
                        (f"{SESSIONS_DIRNAME}/{entry.name}/metadata.yaml",
                         rjio.sha256_file(meta_path))
                    )
                try:
                    row = parse_session(session_path, dump_dir)
                except MalformedSession as exc:
                    _record_failure(stats, fail_fh, entry.name, exc.reason, exc.detail)
                    continue
                except Exception as exc:  # never crash the run
                    cls = type(exc).__name__
                    stats.exception_classes[cls] = stats.exception_classes.get(cls, 0) + 1
                    _record_failure(
                        stats, fail_fh, entry.name, "unhandled_exception",
                        f"{cls}: {exc}",
                        exception_class=cls,
                        traceback_text=traceback.format_exc()[-MAX_TRACEBACK_CHARS:],
                    )
                    continue
                stats.parsed += 1
                stats.preference_counts[row["preference"]] = (
                    stats.preference_counts.get(row["preference"], 0) + 1
                )
                for name in row["episode_policies"]:
                    stats.episode_counts[name] = stats.episode_counts.get(name, 0) + 1
                    stats.total_episodes += 1
                key = f"slots={row['n_policy_slots']},dirs={row['n_episode_dirs']}"
                stats.slot_dir_pairs[key] = stats.slot_dir_pairs.get(key, 0) + 1
                if row["slot_dir_mismatch"]:
                    stats.slot_dir_mismatches += 1
                for missing in row.pop("_missing_numeric_fields"):
                    stats.missing_numeric_fields[missing] = (
                        stats.missing_numeric_fields.get(missing, 0) + 1
                    )
                rows.append(row)
                if progress and stats.parsed % 500 == 0:
                    print(f"  ... {stats.parsed} sessions parsed", flush=True)

        table = pa.Table.from_pylist(rows, schema=SESSION_SCHEMA)
        pq.write_table(table, out / SESSIONS_FILE)

        (out / INPUT_DIGESTS_FILE).write_text(
            "".join(sorted(f"{sha}  {rel}\n" for rel, sha in digests))
        )

        inputs: list[dict[str, Any]] = []
        gmeta = dump_dir / GLOBAL_METADATA
        if gmeta.is_file():
            inputs.append(rjio.file_input(gmeta, root=dump_dir))
        inputs.append({
            "path": f"{SESSIONS_DIRNAME}/*/metadata.yaml",
            "sha256": rjio.corpus_digest(digests),
            "n_files": len(digests),
            "note": f"corpus digest = sha256 of the sorted sha256sum listing in {INPUT_DIGESTS_FILE}",
        })

        rjio.write_manifest(
            out,
            inputs=inputs,
            config={
                "command": "parse",
                "dump": str(dump_dir),
                "dump_realpath": str(dump_dir.resolve()),
                "valid_preferences": list(VALID_PREFERENCES),
                "slot_letters": list(SLOT_LETTERS),
                "numeric_slot_fields": list(NUMERIC_SLOT_FIELDS),
                "video_suffixes": list(VIDEO_SUFFIXES),
                "forced_overwrite": bool(force),
                "validation": (
                    "every slot A..G validated: mapping with a non-empty string "
                    "policy_name; numeric fields must be real finite numbers when "
                    "present (bools/strings rejected, never coerced); text fields "
                    "must be strings; duplicate slot episode-directories rejected; "
                    "unknown preference values are failures and exit the command 2"
                ),
            },
            row_counts={
                "sessions_parsed": stats.parsed,
                "sessions_skipped": stats.skipped,
                "skip_reasons": stats.reasons,
                "exception_classes": stats.exception_classes,
                "preference_counts": stats.preference_counts,
                "unexpected_preference_values": stats.unexpected_preferences,
                "total_policy_episodes": stats.total_episodes,
                "missing_numeric_fields": stats.missing_numeric_fields,
                "slot_vs_episode_dir_reconciliation": {
                    "histogram": dict(sorted(stats.slot_dir_pairs.items())),
                    "sessions_with_mismatch": stats.slot_dir_mismatches,
                },
                "episodes_per_policy": dict(
                    sorted(stats.episode_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                ),
            },
        )
    return final_out / SESSIONS_FILE, stats


def _record_failure(stats: ParseStats, fail_fh: Any, session_id: str, reason: str,
                    detail: str, *, exception_class: str | None = None,
                    traceback_text: str | None = None) -> None:
    stats.skipped += 1
    stats.reasons[reason] = stats.reasons.get(reason, 0) + 1
    if reason == "unexpected_preference":
        stats.unexpected_preferences[detail] = (
            stats.unexpected_preferences.get(detail, 0) + 1
        )
    record: dict[str, Any] = {"session_id": session_id, "reason": reason,
                              "detail": detail}
    if exception_class is not None:
        record["exception_class"] = exception_class
    if traceback_text is not None:
        record["traceback"] = traceback_text
    fail_fh.write(json.dumps(record) + "\n")
