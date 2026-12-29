"""End-to-end CLI wiring: freeze semantics, H3 simulation, manifests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from robojudge import cli
from robojudge import h3 as H
from robojudge import io as rjio
from robojudge import parse as P
from robojudge import ranking as R


NAMES = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]


def _make_dump(root: Path, n_sessions: int = 900) -> Path:
    """Synthetic dump: 8 policies with a clear strength order, plus ties."""
    (root / P.SESSIONS_DIRNAME).mkdir(parents=True)
    (root / P.GLOBAL_METADATA).write_text(yaml.safe_dump({"total_sessions": n_sessions}))
    names = NAMES
    strength = dict(zip(names, np.linspace(2.2, -2.2, len(names))))
    rng = np.random.default_rng(0)
    for i in range(n_sessions):
        a, b = rng.choice(len(names), size=2, replace=False)
        pa, pb = names[a], names[b]
        p = 1.0 / (1.0 + np.exp(-(strength[pa] - strength[pb])))
        u = rng.random()
        pref = "TIE" if u < 0.15 else ("A" if rng.random() < p else "B")
        sid = f"sess-{i:04d}"
        d = root / P.SESSIONS_DIRNAME / sid
        d.mkdir()
        d.joinpath("metadata.yaml").write_text(yaml.safe_dump({
            "evaluation_location": "lab",
            "evaluator_name": "tester",
            "session_creation_timestamp": "2025-01-01T00:00:00Z",
            "session_completion_timestamp": "2025-01-01T00:10:00Z",
            "language_instruction": "do the thing",
            "preference": pref,
            "longform_feedback": "n/a",
            "policies": {
                "A": {"policy_name": pa, "binary_success": 0,
                      "partial_success": 0.0, "duration": 100},
                "B": {"policy_name": pb, "binary_success": 0,
                      "partial_success": 0.0, "duration": 100},
            },
        }, sort_keys=False))
        for slot, name in (("A", pa), ("B", pb)):
            sd = d / f"{slot}_{name}"
            sd.mkdir()
            (sd / f"{name}_video_left.mp4").write_bytes(b"\x00")
    return root


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    base = tmp_path_factory.mktemp("pipeline")
    dump = _make_dump(base / "dump")
    parse_out = base / "runs" / "parse"
    assert cli.main(["parse", "--dump", str(dump), "--out", str(parse_out),
                     "--quiet"]) == 0
    return dump, parse_out


def _csv_rows(path: Path):
    """Data lines of a CSV that carries ``#`` header comments."""
    return [l for l in path.read_text().splitlines() if not l.startswith("#")]


def test_cli_parse_then_rank_then_h3(pipeline, tmp_path: Path):
    _dump, parse_out = pipeline
    freeze = tmp_path / "runs" / "freeze" / "2026-08-02"
    rc = cli.main(["rank", "--sessions", str(parse_out / P.SESSIONS_FILE),
                   "--out", str(freeze), "--min-episodes", "40",
                   "--n-bootstrap", "64", "--seed", "1", "--quiet"])
    assert rc == 0
    for f in (R.BT_SCORES_FILE, R.BT_SCORES_ALL_FILE, R.RANK_FLIP_FILE,
              R.RANK_FLIP_ALL_FILE, R.PAIRWISE_FILE, R.PAIRWISE_ALL_FILE,
              R.DRAWS_FILE, rjio.MANIFEST_NAME):
        assert (freeze / f).is_file(), f
    # the staging directory is gone once the run is published
    assert not rjio.staging_dir_for(freeze).exists()

    manifest = json.loads((freeze / rjio.MANIFEST_NAME).read_text())
    assert manifest["config"]["tie_handling"].startswith("TIE contributes 0.5")
    assert manifest["config"]["bootstrap_unit"].startswith("session")
    assert manifest["config"]["min_episodes"] == 40
    assert manifest["row_counts"]["n_policies_all"] == len(NAMES)
    assert set(manifest["results"]) == {"primary", "all"}
    # the estimand of the CIs is on the record, in the manifest and the CSV
    for name in ("primary", "all"):
        est = manifest["results"][name]["ci_estimand"]
        assert ("penalized-BT" in est) == ("MAP" in est)
        assert manifest["config"][f"ci_estimand_{name}"] == est
        diag = manifest["results"][name]["bootstrap_diagnostics"]
        assert diag["n_draws"] == 64
        assert "n_draws_not_converged" in diag and "grad_max_over_draws" in diag
    assert R.RANK_FLIP_FILE in manifest["matrix_semantics"]

    npz = np.load(freeze / R.DRAWS_FILE, allow_pickle=False)
    assert npz["all_draws"].shape == (64, len(NAMES))
    assert sorted(str(p) for p in npz["all_policies"]) == sorted(NAMES)
    # per-draw convergence and separation flags travel with the draws
    for prefix in ("primary", "all"):
        assert npz[f"{prefix}_converged"].shape == (64,)
        assert npz[f"{prefix}_grad_max"].shape == (64,)
        assert npz[f"{prefix}_separated"].shape == (64,)
        assert np.array_equal(
            npz[f"{prefix}_separated"],
            np.abs(npz[f"{prefix}_draws"]).max(axis=1) > npz["separation_threshold"],
        )

    # the strongest synthetic policy tops the ranking
    header, *body = _csv_rows(freeze / R.BT_SCORES_ALL_FILE)
    assert header.split(",")[:3] == ["rank", "policy", "episodes"]
    assert header.split(",")[-1] == "ci_estimand"
    assert body[0].split(",")[1] == "alpha"
    comments = [l for l in (freeze / R.BT_SCORES_ALL_FILE).read_text().splitlines()
                if l.startswith("#")]
    assert any("ci_estimand:" in c for c in comments)

    h3_out = tmp_path / "runs" / "h3"
    rc = cli.main(["h3", "--ranking", str(freeze), "--out", str(h3_out),
                   "--n-min", "4", "--n-max", "8", "--n-iter", "200",
                   "--seed", "2", "--quiet"])
    assert rc == 0
    for f in (H.FIG_PNG, H.FIG_PDF, H.DRAWS_FILE, rjio.MANIFEST_NAME):
        assert (h3_out / f).is_file(), f
    hm = json.loads((h3_out / rjio.MANIFEST_NAME).read_text())
    assert hm["config"]["r_stars"] == list(H.DEFAULT_R_STARS)
    assert hm["inputs"][0]["path"].endswith(R.DRAWS_FILE)
    # the n=7 headline band is computed, recorded and brackets its median
    assert set(hm["n7_bands"]) == {"0.929", "0.989"}
    for key, band in hm["n7_bands"].items():
        assert band["lo"] <= band["median"] <= band["hi"]
    assert hm["n7_bands"]["0.929"]["label"] == "SC3-Eval"
    assert hm["n7_bands"]["0.989"]["label"] == "RoboWorld"


def test_freeze_refuses_overwrite_without_force(pipeline, tmp_path: Path):
    _dump, parse_out = pipeline
    freeze = tmp_path / "runs" / "freeze2"
    args = ["rank", "--sessions", str(parse_out / P.SESSIONS_FILE),
            "--out", str(freeze), "--min-episodes", "40",
            "--n-bootstrap", "16", "--seed", "1", "--quiet"]
    assert cli.main(args) == 0
    before = (freeze / R.BT_SCORES_FILE).read_bytes()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        cli.main(args)
    # the refused run left the freeze byte-identical and no staging litter
    assert (freeze / R.BT_SCORES_FILE).read_bytes() == before
    assert not rjio.staging_dir_for(freeze).exists()
    assert cli.main(args + ["--force"]) == 0


def test_every_command_refuses_to_clobber_another_commands_freeze(pipeline,
                                                                  tmp_path: Path):
    """The guard is on the directory, not on which subcommand is writing."""
    dump, parse_out = pipeline
    freeze = tmp_path / "cross" / "freeze"
    assert cli.main(["rank", "--sessions", str(parse_out / P.SESSIONS_FILE),
                     "--out", str(freeze), "--min-episodes", "40",
                     "--n-bootstrap", "16", "--seed", "1", "--quiet"]) == 0
    scores = (freeze / R.BT_SCORES_FILE).read_bytes()

    # parse pointed at the freeze directory
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        cli.main(["parse", "--dump", str(dump), "--out", str(freeze), "--quiet"])
    # h3 pointed at the freeze directory
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        cli.main(["h3", "--ranking", str(freeze), "--out", str(freeze),
                  "--n-min", "4", "--n-max", "5", "--n-iter", "50", "--quiet"])
    # rank pointed at a parse run directory
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        cli.main(["rank", "--sessions", str(parse_out / P.SESSIONS_FILE),
                  "--out", str(parse_out), "--min-episodes", "40",
                  "--n-bootstrap", "8", "--seed", "1", "--quiet"])

    assert (freeze / R.BT_SCORES_FILE).read_bytes() == scores
    assert (parse_out / P.SESSIONS_FILE).is_file()
    assert (parse_out / rjio.MANIFEST_NAME).is_file()

    # ... and --force lets the operator through
    assert cli.main(["parse", "--dump", str(dump), "--out", str(freeze),
                     "--quiet", "--force"]) == 0


def test_partial_freeze_without_a_manifest_is_still_protected(pipeline,
                                                              tmp_path: Path):
    """An interrupted freeze (artifacts, no manifest) is not free real estate."""
    _dump, parse_out = pipeline
    for artifact in (R.BT_SCORES_FILE, R.BT_SCORES_ALL_FILE, R.DRAWS_FILE):
        partial = tmp_path / f"partial-{artifact}"
        partial.mkdir()
        (partial / artifact).write_bytes(b"partial")
        assert rjio.protected_artifacts(partial) == [artifact]
        with pytest.raises(FileExistsError, match="PARTIAL freeze"):
            cli.main(["rank", "--sessions", str(parse_out / P.SESSIONS_FILE),
                      "--out", str(partial), "--min-episodes", "40",
                      "--n-bootstrap", "8", "--seed", "1", "--quiet"])
        assert (partial / artifact).read_bytes() == b"partial"
        with pytest.raises(FileExistsError, match="PARTIAL freeze"):
            rjio.prepare_out_dir(partial)
        rjio.prepare_out_dir(partial, force=True)  # explicit override works


def test_out_dir_guard_ignores_unrelated_files(tmp_path: Path):
    d = tmp_path / "notes"
    d.mkdir()
    (d / "README.txt").write_text("scratch")
    assert rjio.protected_artifacts(d) == []
    rjio.prepare_out_dir(d)  # no manifest, no freeze artifacts -> allowed


def test_staged_out_dir_publishes_atomically(tmp_path: Path):
    out = tmp_path / "run"
    with rjio.staged_out_dir(out) as staged:
        assert staged == rjio.staging_dir_for(out)
        assert staged.is_dir() and not out.exists()
        (staged / rjio.MANIFEST_NAME).write_text("{}")
    assert (out / rjio.MANIFEST_NAME).read_text() == "{}"
    assert not rjio.staging_dir_for(out).exists()


def test_staged_out_dir_leaves_the_previous_run_intact_on_failure(tmp_path: Path):
    out = tmp_path / "run"
    with rjio.staged_out_dir(out) as staged:
        (staged / rjio.MANIFEST_NAME).write_text('{"v": 1}')
    with pytest.raises(RuntimeError):
        with rjio.staged_out_dir(out, force=True) as staged:
            (staged / rjio.MANIFEST_NAME).write_text('{"v": 2}')
            raise RuntimeError("boom halfway through")
    # the old evidence is untouched and no half-written directory survives
    assert (out / rjio.MANIFEST_NAME).read_text() == '{"v": 1}'
    assert not rjio.staging_dir_for(out).exists()


def test_staged_out_dir_replaces_a_forced_run_completely(tmp_path: Path):
    out = tmp_path / "run"
    with rjio.staged_out_dir(out) as staged:
        (staged / rjio.MANIFEST_NAME).write_text("{}")
        (staged / "stale.csv").write_text("old")
    with rjio.staged_out_dir(out, force=True) as staged:
        (staged / rjio.MANIFEST_NAME).write_text("{}")
    assert not (out / "stale.csv").exists()
    assert not any(p.name.startswith("run.replaced-") for p in tmp_path.iterdir())


def test_parse_exits_2_on_unknown_preference_values(tmp_path: Path, capsys):
    dump = tmp_path / "dump"
    (dump / P.SESSIONS_DIRNAME).mkdir(parents=True)
    for sid, pref in (("s1", "A"), ("s2", "MAYBE")):
        d = dump / P.SESSIONS_DIRNAME / sid
        d.mkdir()
        (d / "metadata.yaml").write_text(yaml.safe_dump({
            "preference": pref,
            "policies": {"A": {"policy_name": "alpha", "binary_success": 0,
                               "partial_success": 0.0, "duration": 1},
                         "B": {"policy_name": "beta", "binary_success": 0,
                               "partial_success": 0.0, "duration": 1}},
        }, sort_keys=False))
    out = tmp_path / "run"
    rc = cli.main(["parse", "--dump", str(dump), "--out", str(out), "--quiet"])
    assert rc == cli.EXIT_UNKNOWN_PREFERENCE == 2
    err = capsys.readouterr().err
    assert "UNEXPECTED preference values" in err and "MAYBE" in err
    # the run directory is still complete evidence of what was seen
    manifest = json.loads((out / rjio.MANIFEST_NAME).read_text())
    assert manifest["row_counts"]["unexpected_preference_values"] == {"MAYBE": 1}


def test_flip_and_pairwise_csvs_carry_their_semantics(pipeline, tmp_path: Path):
    _dump, parse_out = pipeline
    freeze = tmp_path / "semantics" / "freeze"
    assert cli.main(["rank", "--sessions", str(parse_out / P.SESSIONS_FILE),
                     "--out", str(freeze), "--min-episodes", "40",
                     "--n-bootstrap", "32", "--seed", "1", "--quiet"]) == 0

    flip_text = (freeze / R.RANK_FLIP_FILE).read_text()
    assert "OUTRANKED BY" in flip_text and "UPPER triangle" in flip_text
    flip_rows = [r.split(",") for r in _csv_rows(freeze / R.RANK_FLIP_FILE)]
    beats_rows = [r.split(",") for r in _csv_rows(freeze / R.PAIRWISE_FILE)]
    order = flip_rows[0][1:]
    assert order == beats_rows[0][1:]
    assert [r[0] for r in flip_rows[1:]] == order  # ranked order, best first

    k = len(order)
    for i in range(1, k + 1):
        for j in range(1, k + 1):
            flip = flip_rows[i][j]
            beats = float(beats_rows[i][j])
            if j > i:  # upper triangle: row ranked above column
                assert float(flip) == pytest.approx(1.0 - beats, abs=1e-4)
            else:
                assert flip == "NaN"
    # the top-ranked policy's flip probabilities are 1 - P(it beats the other)
    assert all(0.0 <= float(flip_rows[1][j]) <= 1.0 for j in range(2, k + 1))


def test_ridge_sensitivity_mode_records_the_bound(pipeline, tmp_path: Path):
    _dump, parse_out = pipeline
    freeze = tmp_path / "sens" / "freeze"
    assert cli.main(["rank", "--sessions", str(parse_out / P.SESSIONS_FILE),
                     "--out", str(freeze), "--min-episodes", "40",
                     "--n-bootstrap", "16", "--seed", "1", "--quiet",
                     "--ridge-sensitivity", "--ridge-sensitivity-draws", "16",
                     "--ridge-sensitivity-values", "1e-5", "1e-7"]) == 0
    manifest = json.loads((freeze / rjio.MANIFEST_NAME).read_text())
    assert manifest["config"]["ridge_sensitivity_run"] is True
    sens = manifest["ridge_sensitivity"]["all"]
    assert sens["ridges"] == [1e-5, 1e-7]
    assert sens["n_draws"] == 16
    assert sens["max_ci_endpoint_movement"] >= 0.0
    assert set(sens["per_ridge"]) == {"1e-05", "1e-07"}


# --------------------------------------------------------------------------
# H3 simulation
# --------------------------------------------------------------------------


def test_weighted_choice_without_replacement_is_distinct_and_weighted():
    rng = np.random.default_rng(0)
    w = np.array([100.0, 100.0, 1.0, 1.0])
    sel = H.weighted_choice_without_replacement(rng, w, 2, 4000)
    assert sel.shape == (4000, 2)
    assert all(len(set(row)) == 2 for row in sel[:200])
    freq = np.bincount(sel.ravel(), minlength=4) / sel.shape[0]
    assert freq[0] > 0.9 and freq[1] > 0.9
    assert freq[2] < 0.15 and freq[3] < 0.15


def test_weighted_choice_full_pool_returns_everything():
    rng = np.random.default_rng(0)
    sel = H.weighted_choice_without_replacement(rng, np.arange(1, 6.0), 5, 50)
    for row in sel:
        assert sorted(row) == [0, 1, 2, 3, 4]


def test_simulate_band_narrows_with_n_and_is_seed_reproducible():
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(500, 12)) * 0.3 + np.linspace(-1, 1, 12)
    draws -= draws.mean(axis=1, keepdims=True)
    episodes = np.full(12, 100.0)
    kw = dict(n_values=(4, 8, 12), r_stars=(0.929,), n_iter=800, seed=4)
    a = H.simulate(draws, episodes, **kw)
    b = H.simulate(draws, episodes, **kw)
    assert np.array_equal(a.measured_r, b.measured_r)
    widths = a.hi[0] - a.lo[0]
    assert widths[0] > widths[1] > widths[2]
    assert a.measured_r.shape == (1, 3, 800)
    assert a.n_nan.sum() == 0


def test_simulate_recovers_r_star_on_the_copula_scale():
    """With a normal-ish strength marginal the measured r sits near r*."""
    rng = np.random.default_rng(1)
    draws = rng.normal(size=(400, 15))
    draws -= draws.mean(axis=1, keepdims=True)
    res = H.simulate(draws, np.full(15, 10.0), n_values=(15,),
                     r_stars=(0.9,), n_iter=2000, seed=6)
    assert abs(float(np.nanmedian(res.copula_r)) - 0.9) < 0.05
    assert 0.6 < float(np.nanmedian(res.measured_r)) < 1.0


def test_band_at_and_figure(tmp_path: Path):
    rng = np.random.default_rng(2)
    draws = rng.normal(size=(200, 15)) * 0.5
    draws -= draws.mean(axis=1, keepdims=True)
    res = H.simulate(draws, np.full(15, 10.0), n_values=range(4, 16),
                     r_stars=H.DEFAULT_R_STARS, n_iter=300, seed=8)
    band = H.band_at(res, 7)
    assert set(band) == {0.929, 0.989}
    for lo, med, hi in band.values():
        assert lo <= med <= hi
    paths = H.make_figure(res, tmp_path)
    assert [p.name for p in paths] == [H.FIG_PNG, H.FIG_PDF]
    for p in paths:
        assert p.stat().st_size > 1000


def test_simulate_rejects_n_larger_than_pool():
    with pytest.raises(ValueError, match="without replacement"):
        H.simulate(np.zeros((5, 3)), np.ones(3), n_values=(4,), n_iter=2)


def test_standardize_rows_gives_exact_unit_variance():
    from scipy.stats import norm

    for n in (4, 7, 15):
        raw = norm.ppf(np.arange(1.0, n + 1.0) / (n + 1.0))[None, :]
        assert (raw * raw).mean() < 1.0  # van der Waerden scores are under-dispersed
        z = H.standardize_rows(raw)
        assert z.mean(axis=1) == pytest.approx([0.0], abs=1e-12)
        assert (z * z).mean(axis=1) == pytest.approx([1.0], abs=1e-12)
    # a degenerate (constant) row stays finite instead of dividing by zero
    assert np.all(H.standardize_rows(np.zeros((1, 5))) == 0.0)


def test_unit_variance_scores_make_the_copula_correlation_exactly_r_star():
    """Without the rescale the realised copula correlation sits below r*."""
    from scipy.stats import norm

    n, iters, r_star = 5, 40_000, 0.9
    rng = np.random.default_rng(0)
    raw = np.tile(norm.ppf(np.arange(1.0, n + 1.0) / (n + 1.0)), (iters, 1))
    eps = rng.standard_normal((iters, n))
    resid = np.sqrt(1.0 - r_star ** 2)

    z = H.standardize_rows(raw)
    r_fixed = np.corrcoef(z.ravel(), (r_star * z + resid * eps).ravel())[0, 1]
    r_raw = np.corrcoef(raw.ravel(), (r_star * raw + resid * eps).ravel())[0, 1]

    assert r_fixed == pytest.approx(r_star, abs=0.01)
    assert r_raw < r_star - 0.02  # the bug this replaces


def test_simulate_copula_scale_is_centred_on_r_star_at_small_n():
    rng = np.random.default_rng(3)
    draws = rng.normal(size=(400, 12))
    draws -= draws.mean(axis=1, keepdims=True)
    res = H.simulate(draws, np.full(12, 10.0), n_values=(12,), r_stars=(0.7,),
                     n_iter=4000, seed=11)
    assert float(np.nanmean(res.copula_r)) == pytest.approx(0.7, abs=0.03)


def test_band_at_reports_both_scales(tmp_path: Path):
    rng = np.random.default_rng(5)
    draws = rng.normal(size=(200, 10)) * 0.5
    draws -= draws.mean(axis=1, keepdims=True)
    res = H.simulate(draws, np.full(10, 10.0), n_values=(7,), r_stars=(0.929,),
                     n_iter=500, seed=12)
    raw = H.band_at(res, 7)
    cop = H.band_at(res, 7, scale="copula")
    assert set(raw) == set(cop) == {0.929}
    for lo, med, hi in cop.values():
        assert lo <= med <= hi
    assert raw[0.929] != cop[0.929]
    with pytest.raises(ValueError, match="unknown scale"):
        H.band_at(res, 7, scale="nope")
