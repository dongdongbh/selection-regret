"""The property that motivated Deviation 3, plus the review bootstrap's exactness.

Deviation 3 exists because the method promised in prereg section 3 cannot move
the locked statistic.  ``test_monotone_rescoring_of_a_scalar_cannot_move_tau``
is that claim as a runnable check: re-score every episode with any strictly
increasing function of the judge's own scalar and Kendall's tau does not budge.
``test_vector_rescoring_can_move_tau`` is the contrast that makes the fix
meaningful.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from robojudge.judge import aggregate as aggmod
from robojudge.review import core as C

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A7 = _load("review_a7")


def _toy(seed: int = 7, n_sessions: int = 400):
    """Sessions over the frozen policy set, with a judge scalar per episode."""
    rng = np.random.default_rng(seed)
    k = C.N_POLICIES
    pa = rng.integers(0, k, n_sessions)
    pb = (pa + 1 + rng.integers(0, k - 1, n_sessions)) % k
    scores = rng.normal(size=2 * n_sessions)
    ia = np.arange(0, 2 * n_sessions, 2)
    ib = ia + 1
    # a plausible human side: the lower-indexed policy tends to win
    hp = np.where(pa < pb, 1.0, -1.0)
    hp[rng.random(n_sessions) < 0.25] = 0.0
    return pa, pb, scores, ia, ib, hp


def _tau(scores, ia, ib, pa, pb, hp):
    h = A7.bt_from_pref(hp, pa, pb)
    j = A7.bt_from_pref(A7.pref_from_scores(scores, ia, ib), pa, pb)
    return float(C.tau_rows(h, j)[0])


@pytest.mark.parametrize("f", [
    lambda s: 3.0 * s + 1.0,                  # affine
    lambda s: np.exp(s),                      # convex
    lambda s: np.sign(s) * np.abs(s) ** 0.5,  # concave
    lambda s: 1.0 / (1.0 + np.exp(-2.0 * s)),  # squashing
])
def test_monotone_rescoring_of_a_scalar_cannot_move_tau(f):
    pa, pb, s, ia, ib, hp = _toy()
    before = _tau(s, ia, ib, pa, pb, hp)
    after = _tau(f(s), ia, ib, pa, pb, hp)
    assert before == after
    # the stronger statement: not one within-session winner moved
    assert np.array_equal(A7.pref_from_scores(s, ia, ib),
                          A7.pref_from_scores(f(s), ia, ib))


def test_vector_rescoring_can_move_tau():
    """The whole point of Deviation 3: a second input can reverse a session."""
    pa, pb, s, ia, ib, hp = _toy()
    rng = np.random.default_rng(11)
    second = rng.normal(size=s.size)
    before = _tau(s, ia, ib, pa, pb, hp)
    moved = [_tau(s + w * second, ia, ib, pa, pb, hp) for w in (0.5, 1.0, 2.0, 5.0)]
    assert any(m != before for m in moved)


def test_pairwise_fit_recovers_a_known_direction():
    """A tie expands to two half-weight rows, so the fit is BT with ties as half."""
    rng = np.random.default_rng(3)
    n, k = 800, 3
    D = rng.normal(size=(n, k))
    truth = np.array([2.0, -1.0, 0.0])
    y = np.where(rng.random(n) < 1 / (1 + np.exp(-(D @ truth))), 1.0, -1.0)
    b = A7.fit_pairwise(D, y, np.ones(n), lam=1e-3)
    assert np.corrcoef(b, truth)[0, 1] > 0.95
    assert b[0] > b[2] > b[1]


def test_group_bootstrap_reproduces_the_campaign_stream():
    """The joint pass must be the campaign's draws, not an approximation."""
    rng = np.random.default_rng(5)
    n = 300
    pols = list(C.POLICIES)
    sids = [f"s{i}" for i in range(n)]
    a = [pols[i] for i in rng.integers(0, len(pols), n)]
    b = [pols[(pols.index(x) + 1 + int(rng.integers(0, len(pols) - 1))) % len(pols)]
         for x in a]
    hp = [["A", "B", "TIE"][int(i)] for i in rng.integers(0, 3, n)]
    jp = [["A", "B", "TIE"][int(i)] for i in rng.integers(0, 3, n)]
    human = aggmod.InducedPreferences(sids, a, b, hp, 0, {}, hp.count("TIE"))
    judge = aggmod.InducedPreferences(sids, a, b, jp, 0, {}, jp.count("TIE"))

    ref = aggmod.paired_bootstrap_agreement(human, judge, pols, n_draws=100)
    got = C.group_bootstrap(human, [C.ArmSpec("j", judge, {})], n_draws=100)
    tau = C.tau_rows(got.human_draws, got.arm_draws["j"])
    lo, hi = C.percentile_ci(tau)
    assert np.isclose(float(C.tau_rows(got.human_point, got.arm_point["j"])[0]),
                      ref["point"]["kendall_tau"], atol=1e-9)
    assert np.isclose(lo, ref["ci"]["kendall_tau"]["lo"], atol=1e-9)
    assert np.isclose(hi, ref["ci"]["kendall_tau"]["hi"], atol=1e-9)


def test_tau_and_rho_match_scipy():
    C.check_tau_matches_scipy()


def test_cluster_bootstrap_keeps_whole_clusters():
    """Every drawn cluster brings all of its sessions, so n varies by draw."""
    rng = np.random.default_rng(9)
    n = 120
    pols = list(C.POLICIES)
    sids = [f"s{i}" for i in range(n)]
    a = [pols[i] for i in rng.integers(0, len(pols), n)]
    b = [pols[(pols.index(x) + 1) % len(pols)] for x in a]
    pref = ["A"] * n
    human = aggmod.InducedPreferences(sids, a, b, pref, 0, {}, 0)
    clusters = {s: f"c{i // 10}" for i, s in enumerate(sids)}
    got = C.group_bootstrap(human, [C.ArmSpec("j", human, {})], n_draws=20,
                            clusters=clusters)
    # 12 clusters of 10 -> every draw is exactly 120 sessions here
    assert got.human_draws.shape == (20, C.N_POLICIES)
    assert not np.isnan(got.human_draws).any()


def test_wilson_interval_brackets_the_point():
    lo, hi = C.wilson_ci(30, 100)
    assert lo < 0.30 < hi
    assert 0.0 <= lo and hi <= 1.0
