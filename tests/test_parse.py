"""Parser tests against a synthetic dump fixture (never real dump data)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from robojudge import io as rjio
from robojudge import parse as P

GLOBAL_META = {
    "dump_created_at": "2026-02-03T23:18:29.429488Z",
    "total_sessions": 3,
    "total_policy_episodes": 6,
    "policy_index": {"alpha": {"open_source": True}, "beta": {"open_source": False}},
}

# free text with the punctuation that breaks naive line parsing
NASTY_FEEDBACK = (
    "Policy A: it grabbed the cup, then dropped it - twice.\n"
    "Policy B \"hovered\": no progress; e.g. 3s in, {nothing}. "
    "preference: B is what a line parser would wrongly read here."
)


def _write_session(root: Path, sid: str, meta: dict,
                   files: dict[str, list[str]] | None = None) -> Path:
    d = root / P.SESSIONS_DIRNAME / sid
    d.mkdir(parents=True)
    (d / "metadata.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    for slot_dir, names in (files or {}).items():
        sd = d / slot_dir
        sd.mkdir()
        for n in names:
            (sd / n).write_bytes(b"\x00")
    return d


@pytest.fixture
def dump(tmp_path: Path) -> Path:
    """Three sessions: one plain pair, one 7-slot session, one malformed."""
    root = tmp_path / "dump"
    (root / P.SESSIONS_DIRNAME).mkdir(parents=True)
    (root / P.GLOBAL_METADATA).write_text(yaml.safe_dump(GLOBAL_META, sort_keys=False))

    _write_session(
        root, "s1-plain",
        {
            "evaluation_location": "site_04",
            "evaluator_name": "someone@example.com",
            "session_creation_timestamp": "2025-10-17T08:45:57.934664Z",
            "session_completion_timestamp": "2025-10-17T08:52:23.273819Z",
            "language_instruction": "open the fridge door",
            "preference": "TIE",
            "longform_feedback": NASTY_FEEDBACK,
            "policies": {
                "B": {"policy_name": "beta", "binary_success": 0,
                      "partial_success": 0.1, "duration": 399},
                "A": {"policy_name": "alpha", "binary_success": 1,
                      "partial_success": 0.9, "duration": 250},
            },
        },
        files={
            "A_alpha": ["alpha_video_left.mp4", "alpha_video_wrist.mp4",
                        "alpha_npz_file.npz"],
            "B_beta": ["beta_video_left.mp4", "beta_npz_file.npz"],
        },
    )

    _write_session(
        root, "s2-multi",
        {
            "evaluation_location": "site_01",
            "evaluator_name": "Someone Else",
            "session_creation_timestamp": "2025-04-29T17:45:07.197244Z",
            "session_completion_timestamp": "2025-04-29T17:58:38.441185Z",
            "language_instruction": "put the brown bowl in the purple plate",
            "preference": "A",
            "longform_feedback": "A did it, B did not",
            "policies": {
                slot: {"policy_name": name, "binary_success": 0,
                       "partial_success": 0.0, "duration": 399}
                for slot, name in zip("ABCDEFG",
                                      ["alpha", "beta", "gamma", "delta",
                                       "epsilon", "zeta", "eta"])
            },
        },
        files={f"{s}_{n}": [f"{n}_video_left.mp4", f"{n}_npz_file.npz"]
               for s, n in zip("ABCDEFG",
                               ["alpha", "beta", "gamma", "delta",
                                "epsilon", "zeta", "eta"])},
    )

    _write_session(
        root, "s3-broken",
        {
            "evaluation_location": "nowhere",
            "evaluator_name": "x",
            "language_instruction": "do the thing",
            "preference": "MAYBE",
            "longform_feedback": "",
            "policies": {
                "A": {"policy_name": "alpha"},
                "B": {"policy_name": "beta"},
            },
        },
    )
    return root


def test_parse_dump_end_to_end(dump: Path, tmp_path: Path):
    out = tmp_path / "run"
    sessions_path, stats = P.parse_dump(dump, out, progress=False)

    assert stats.parsed == 2
    assert stats.skipped == 1
    assert stats.reasons == {"unexpected_preference": 1}
    assert stats.unexpected_preferences == {"MAYBE": 1}
    assert stats.preference_counts == {"TIE": 1, "A": 1}
    # episodes are counted over every slot A..G
    assert stats.total_episodes == 9
    assert stats.episode_counts["alpha"] == 2
    assert stats.episode_counts["beta"] == 2
    assert stats.episode_counts["eta"] == 1

    table = pq.read_table(sessions_path)
    assert table.schema.equals(P.SESSION_SCHEMA)
    rows = {r["session_id"]: r for r in table.to_pylist()}
    assert set(rows) == {"s1-plain", "s2-multi"}

    s1 = rows["s1-plain"]
    assert s1["preference"] == "TIE"
    assert s1["policy_a"] == "alpha" and s1["policy_b"] == "beta"
    assert s1["a_binary_success"] == 1.0 and s1["b_binary_success"] == 0.0
    assert s1["a_partial_success"] == 0.9 and s1["b_partial_success"] == 0.1
    assert s1["a_duration"] == 250.0 and s1["b_duration"] == 399.0
    assert s1["n_policy_slots"] == 2 and s1["n_episode_dirs"] == 2
    assert s1["longform_feedback"] == NASTY_FEEDBACK  # real YAML parse, not lines
    # relative paths, videos only, npz excluded
    assert s1["a_videos"] == [
        f"{P.SESSIONS_DIRNAME}/s1-plain/A_alpha/alpha_video_left.mp4",
        f"{P.SESSIONS_DIRNAME}/s1-plain/A_alpha/alpha_video_wrist.mp4",
    ]
    assert s1["b_videos"] == [
        f"{P.SESSIONS_DIRNAME}/s1-plain/B_beta/beta_video_left.mp4"
    ]
    assert s1["a_dir"] == f"{P.SESSIONS_DIRNAME}/s1-plain/A_alpha"
    assert s1["episode_slots"] == ["A", "B"]
    assert s1["episode_policies"] == ["alpha", "beta"]

    s2 = rows["s2-multi"]
    assert s2["n_policy_slots"] == 7 and s2["n_episode_dirs"] == 7
    assert s2["episode_slots"] == list("ABCDEFG")
    assert s2["policy_a"] == "alpha" and s2["policy_b"] == "beta"
    assert s2["preference"] == "A"

    failures = [json.loads(l) for l in
                (out / P.FAILURES_FILE).read_text().splitlines() if l.strip()]
    assert failures == [{"session_id": "s3-broken", "reason": "unexpected_preference",
                         "detail": "MAYBE"}]


def test_manifest_is_written_and_complete(dump: Path, tmp_path: Path):
    out = tmp_path / "run"
    P.parse_dump(dump, out, progress=False)
    manifest = json.loads((out / rjio.MANIFEST_NAME).read_text())
    assert set(manifest) >= {"inputs", "config", "git_sha", "created_at", "row_counts"}
    paths = {i["path"] for i in manifest["inputs"]}
    assert P.GLOBAL_METADATA in paths
    assert f"{P.SESSIONS_DIRNAME}/*/metadata.yaml" in paths
    for entry in manifest["inputs"]:
        assert len(entry["sha256"]) == 64
    assert manifest["row_counts"]["sessions_parsed"] == 2
    assert manifest["row_counts"]["sessions_skipped"] == 1
    assert manifest["row_counts"]["total_policy_episodes"] == 9
    assert manifest["row_counts"]["unexpected_preference_values"] == {"MAYBE": 1}

    # the corpus digest is re-derivable from the per-file listing we ship
    listing = (out / P.INPUT_DIGESTS_FILE).read_text()
    assert listing.count("\n") == 3
    corpus = next(i["sha256"] for i in manifest["inputs"]
                  if i["path"].endswith("*/metadata.yaml"))
    assert corpus == rjio.sha256_bytes(listing.encode("utf-8"))


def test_missing_metadata_is_a_logged_failure_not_a_crash(dump: Path, tmp_path: Path):
    (dump / P.SESSIONS_DIRNAME / "s4-empty").mkdir()
    out = tmp_path / "run"
    _, stats = P.parse_dump(dump, out, progress=False)
    assert stats.parsed == 2
    assert stats.skipped == 2
    assert stats.reasons["missing_metadata"] == 1


def test_missing_side_is_a_logged_failure(dump: Path, tmp_path: Path):
    _write_session(dump, "s5-oneside", {
        "preference": "A",
        "policies": {"A": {"policy_name": "alpha"}},
    })
    out = tmp_path / "run"
    _, stats = P.parse_dump(dump, out, progress=False)
    assert stats.reasons["missing_side"] == 1


def test_unknown_slot_letter_is_a_logged_failure(dump: Path, tmp_path: Path):
    _write_session(dump, "s6-slotz", {
        "preference": "A",
        "policies": {"A": {"policy_name": "alpha"}, "B": {"policy_name": "beta"},
                     "Z": {"policy_name": "zzz"}},
    })
    out = tmp_path / "run"
    _, stats = P.parse_dump(dump, out, progress=False)
    assert stats.reasons["unknown_policy_slot"] == 1


def test_iter_session_dirs_is_sorted(dump: Path):
    names = [e.name for e in P.iter_session_dirs(dump)]
    assert names == sorted(names)
    assert "s1-plain" in names


# --------------------------------------------------------------------------
# structural validation of every slot A..G
# --------------------------------------------------------------------------


def _slot_session(policies: dict) -> dict:
    return {
        "evaluation_location": "lab",
        "evaluator_name": "tester",
        "language_instruction": "do the thing",
        "preference": "A",
        "longform_feedback": "",
        "policies": policies,
    }


GOOD_SLOT = {"policy_name": "alpha", "binary_success": 0,
             "partial_success": 0.5, "duration": 100}


def _pair(**extra) -> dict:
    pol = {"A": dict(GOOD_SLOT), "B": dict(GOOD_SLOT, policy_name="beta")}
    pol.update(extra)
    return pol


@pytest.mark.parametrize("bad_c, reason", [
    (None, "slot_not_mapping"),                                   # C: null
    ("paligemma", "slot_not_mapping"),                            # C: a string
    ([{"policy_name": "gamma"}], "slot_not_mapping"),              # C: a list
    ({"binary_success": 1}, "missing_policy_name"),                # no name
    ({"policy_name": None}, "policy_name_not_string"),             # name: null
    ({"policy_name": ["gamma", "delta"]}, "policy_name_not_string"),  # list name
    ({"policy_name": {"a": 1}}, "policy_name_not_string"),         # dict name
    ({"policy_name": True}, "policy_name_not_string"),             # bool name
    ({"policy_name": 7}, "policy_name_not_string"),                # int name
    ({"policy_name": "  "}, "policy_name_empty"),                  # blank name
    ({"policy_name": "gamma", "duration": "399"}, "non_numeric_field"),   # str
    ({"policy_name": "gamma", "binary_success": True}, "non_numeric_field"),
    ({"policy_name": "gamma", "partial_success": [0.1]}, "non_numeric_field"),
    ({"policy_name": "gamma", "duration": float("nan")}, "non_finite_field"),
])
def test_malformed_c_slot_is_a_logged_failure_not_a_crash(dump: Path, tmp_path: Path,
                                                          bad_c, reason):
    """Slots C..G carry no comparison but still gate episode counts."""
    _write_session(dump, "s7-badc", _slot_session(_pair(C=bad_c)))
    out = tmp_path / "run"
    _, stats = P.parse_dump(dump, out, progress=False)
    assert stats.parsed == 2  # the two good fixture sessions, unaffected
    assert stats.reasons[reason] == 1
    failures = [json.loads(l) for l in
                (out / P.FAILURES_FILE).read_text().splitlines() if l.strip()]
    bad = [f for f in failures if f["session_id"] == "s7-badc"]
    assert len(bad) == 1 and bad[0]["reason"] == reason
    # nothing from the broken session leaked into the table or the counts
    table = pq.read_table(out / P.SESSIONS_FILE)
    assert "s7-badc" not in table.column("session_id").to_pylist()
    assert stats.total_episodes == 9  # 2 + 7 from the two good fixture sessions
    assert stats.episode_counts["alpha"] == 2 and stats.episode_counts["gamma"] == 1


def test_non_string_policy_name_never_becomes_a_membership_deciding_name(dump: Path,
                                                                        tmp_path: Path):
    """A list-valued A-side name must not be str()-coerced into a policy."""
    _write_session(dump, "s8-listname",
                   _slot_session(_pair(A={"policy_name": ["alpha", "beta"]})))
    out = tmp_path / "run"
    _, stats = P.parse_dump(dump, out, progress=False)
    assert stats.reasons["policy_name_not_string"] == 1
    assert not any("[" in name for name in stats.episode_counts)


def test_non_string_text_field_is_a_failure_not_a_cast(dump: Path, tmp_path: Path):
    meta = _slot_session(_pair())
    meta["language_instruction"] = {"en": "open the fridge"}
    _write_session(dump, "s9-dictinstr", meta)
    out = tmp_path / "run"
    _, stats = P.parse_dump(dump, out, progress=False)
    assert stats.reasons["non_string_field"] == 1


def test_absent_numeric_field_is_null_and_counted_not_a_failure(dump: Path,
                                                                tmp_path: Path):
    pol = _pair()
    del pol["A"]["duration"]
    _write_session(dump, "s10-nodur", _slot_session(pol))
    out = tmp_path / "run"
    _, stats = P.parse_dump(dump, out, progress=False)
    assert stats.parsed == 3
    assert stats.missing_numeric_fields == {"A.duration": 1}
    rows = {r["session_id"]: r for r in
            pq.read_table(out / P.SESSIONS_FILE).to_pylist()}
    assert rows["s10-nodur"]["a_duration"] is None
    assert rows["s10-nodur"]["a_partial_success"] == 0.5


def test_duplicate_slot_episode_directories_are_a_failure(dump: Path, tmp_path: Path):
    """Two A_* dirs would silently replace one another's file list."""
    _write_session(dump, "s11-dupdir", _slot_session(_pair()),
                   files={"A_alpha": ["alpha_video_left.mp4"],
                          "A_alpha_v2": ["alpha_video_wrist.mp4"],
                          "B_beta": ["beta_video_left.mp4"]})
    out = tmp_path / "run"
    _, stats = P.parse_dump(dump, out, progress=False)
    assert stats.reasons["duplicate_slot_dir"] == 1
    failures = [json.loads(l) for l in
                (out / P.FAILURES_FILE).read_text().splitlines() if l.strip()]
    detail = next(f["detail"] for f in failures if f["session_id"] == "s11-dupdir")
    assert detail.startswith("A:") and "A_alpha" in detail and "A_alpha_v2" in detail


def test_slot_vs_episode_dir_reconciliation_is_recorded(dump: Path, tmp_path: Path):
    """A slot with no episode directory is recorded, not silently equalised."""
    _write_session(dump, "s12-missingdir", _slot_session(_pair()),
                   files={"A_alpha": ["alpha_video_left.mp4"]})
    out = tmp_path / "run"
    _, stats = P.parse_dump(dump, out, progress=False)
    assert stats.slot_dir_mismatches == 1
    assert stats.slot_dir_pairs["slots=2,dirs=1"] == 1
    rows = {r["session_id"]: r for r in
            pq.read_table(out / P.SESSIONS_FILE).to_pylist()}
    bad = rows["s12-missingdir"]
    assert bad["n_policy_slots"] == 2 and bad["n_episode_dirs"] == 1
    assert bad["slot_dir_mismatch"] is True
    # the well-formed fixture sessions reconcile
    assert rows["s1-plain"]["slot_dir_mismatch"] is False
    assert rows["s2-multi"]["n_policy_slots"] == rows["s2-multi"]["n_episode_dirs"]
    manifest = json.loads((out / rjio.MANIFEST_NAME).read_text())
    rec = manifest["row_counts"]["slot_vs_episode_dir_reconciliation"]
    assert rec["sessions_with_mismatch"] == 1
    assert rec["histogram"]["slots=7,dirs=7"] == 1


def test_unexpected_exception_is_routed_to_failures_with_its_class(dump: Path,
                                                                   tmp_path: Path,
                                                                   monkeypatch):
    """Anything the validators miss still cannot crash the run."""
    real = P._scan_session_dir

    def boom(session_path):
        if session_path.name == "s2-multi":
            raise RuntimeError("scandir exploded")
        return real(session_path)

    monkeypatch.setattr(P, "_scan_session_dir", boom)
    out = tmp_path / "run"
    _, stats = P.parse_dump(dump, out, progress=False)
    assert stats.parsed == 1
    assert stats.reasons["unhandled_exception"] == 1
    assert stats.exception_classes == {"RuntimeError": 1}
    failures = [json.loads(l) for l in
                (out / P.FAILURES_FILE).read_text().splitlines() if l.strip()]
    rec = next(f for f in failures if f["session_id"] == "s2-multi")
    assert rec["exception_class"] == "RuntimeError"
    assert "scandir exploded" in rec["traceback"]
    assert "Traceback" in rec["traceback"]


def test_non_string_preference_is_not_coerced(dump: Path, tmp_path: Path):
    meta = _slot_session(_pair())
    meta["preference"] = ["A"]
    _write_session(dump, "s13-listpref", meta)
    out = tmp_path / "run"
    _, stats = P.parse_dump(dump, out, progress=False)
    # s3-broken ("MAYBE") from the fixture, plus this one
    assert stats.reasons["unexpected_preference"] == 2
    assert stats.unexpected_preferences["<list>['A']"] == 1
    assert "MAYBE" in stats.unexpected_preferences


def test_validate_slot_accepts_a_well_formed_slot():
    rec = P.validate_slot("C", dict(GOOD_SLOT, policy_name="gamma"))
    assert rec.name == "gamma"
    assert rec.values == {"binary_success": 0.0, "partial_success": 0.5,
                          "duration": 100.0}
    assert rec.missing == []
