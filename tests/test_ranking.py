"""Bradley-Terry maths: tie half-wins, hand-computed cases, bootstrap seeding.

Naming note: policies are ``P1/P2/P3``; the third element of a row is the
*slot* preference the human recorded, i.e. ``"A"`` = the first-named policy
won, ``"B"`` = the second-named policy won, ``"TIE"`` = a draw.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from robojudge import ranking as R

POLICIES3 = ["P1", "P2", "P3"]


def _cmp(rows, policies=POLICIES3):
    """rows: sequence of (policy_a, policy_b, slot_preference)."""
    pa = [r[0] for r in rows]
    pb = [r[1] for r in rows]
    pref = [r[2] for r in rows]
    return R.build_comparisons(pa, pb, pref, policies)


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


# --------------------------------------------------------------------------
# tie -> half a win to each side
# --------------------------------------------------------------------------


def test_tie_is_half_a_win_to_each_side_in_the_win_matrix():
    W = R.win_matrix(_cmp([("P1", "P2", "TIE")]))
    assert W[0, 1] == 0.5
    assert W[1, 0] == 0.5
    assert W.sum() == 1.0


def test_decisive_preference_is_a_whole_win():
    W = R.win_matrix(_cmp([("P1", "P2", "A"), ("P1", "P2", "B")]))
    assert W[0, 1] == 1.0 and W[1, 0] == 1.0


def test_unexpected_preference_value_raises():
    with pytest.raises(ValueError, match="unexpected preference"):
        _cmp([("P1", "P2", "DRAW")])


def test_two_policy_closed_form_with_ties():
    """Hand-computed: for two policies, theta_1 - theta_2 = log(w_1 / w_2).

    3 wins for P1 + 1 win for P2 + 2 ties  ->  half-wins P1 = 3 + 1.0 = 4,
    P2 = 1 + 1.0 = 2, so the exact MLE is theta_1 - theta_2 = log(4/2) = log 2
    and, with mean(theta) = 0, theta = (+log2/2, -log2/2).
    """
    rows = ([("P1", "P2", "A")] * 3 + [("P1", "P2", "B")]
            + [("P1", "P2", "TIE")] * 2)
    W = R.win_matrix(_cmp(rows, ["P1", "P2"]))
    assert W[0, 1] == pytest.approx(4.0)
    assert W[1, 0] == pytest.approx(2.0)
    theta = R.bt_log_strengths(W, ridge=0.0)
    assert theta[0] - theta[1] == pytest.approx(math.log(2.0), abs=1e-6)
    assert theta.mean() == pytest.approx(0.0, abs=1e-12)
    assert theta == pytest.approx([math.log(2) / 2, -math.log(2) / 2], abs=1e-6)


def test_ties_equal_an_even_split_of_decisive_wins():
    """4 ties between a pair == 2 wins each way, for every policy's strength."""
    base = [("P1", "P2", "A"), ("P2", "P3", "A"),
            ("P1", "P3", "A"), ("P1", "P3", "B")]
    with_ties = base + [("P1", "P2", "TIE")] * 4
    with_split = base + [("P1", "P2", "A")] * 2 + [("P1", "P2", "B")] * 2
    t1 = R.bt_log_strengths(R.win_matrix(_cmp(with_ties)), ridge=0.0)
    t2 = R.bt_log_strengths(R.win_matrix(_cmp(with_split)), ridge=0.0)
    assert t1 == pytest.approx(t2, abs=1e-6)


def test_all_ties_three_policies_gives_equal_strengths():
    rows = [("P1", "P2", "TIE"), ("P2", "P3", "TIE"), ("P1", "P3", "TIE")]
    theta = R.bt_log_strengths(R.win_matrix(_cmp(rows)), ridge=0.0)
    assert theta == pytest.approx([0.0, 0.0, 0.0], abs=1e-7)


def test_hand_computed_three_policy_example_with_one_tie():
    """P1 > P2, P2 > P3, P1 ~ P3 (tie); one comparison per pair.

    Half-wins: P1 = 1 + 0.5 = 1.5, P2 = 1, P3 = 0.5.  The design is
    antisymmetric under (P1 <-> P3, theta -> -theta), so the MLE has
    theta_2 = 0 and theta_1 = -theta_3 = t, and P1's stationarity condition
    reduces to the scalar equation

        sigmoid(t) + sigmoid(2t) = 3/2 .

    Solve that independently (Brent) and compare against the solver.
    """
    rows = [("P1", "P2", "A"), ("P2", "P3", "A"), ("P1", "P3", "TIE")]
    W = R.win_matrix(_cmp(rows))
    assert W.sum(axis=1) == pytest.approx([1.5, 1.0, 0.5])

    t = brentq(lambda x: _sigmoid(x) + _sigmoid(2 * x) - 1.5, 0.0, 5.0, xtol=1e-14)
    theta = R.bt_log_strengths(W, ridge=0.0)
    assert theta == pytest.approx([t, 0.0, -t], abs=1e-5)
    # sanity: the scalar root is where we hand-computed it
    assert t == pytest.approx(0.7563076, abs=1e-6)


def test_mean_log_strength_is_zero():
    rows = ([("P1", "P2", "A")] * 5 + [("P2", "P3", "A")] * 3
            + [("P1", "P3", "TIE")] * 2)
    for ridge in (0.0, 1e-6, 1e-3):
        theta = R.bt_log_strengths(R.win_matrix(_cmp(rows)), ridge=ridge)
        assert theta.mean() == pytest.approx(0.0, abs=1e-9)


def test_stationarity_of_the_solution():
    """The returned theta really is a stationary point of the BT log-likelihood."""
    rows = ([("P1", "P2", "A")] * 7 + [("P1", "P2", "B")] * 3
            + [("P2", "P3", "TIE")] * 4 + [("P2", "P3", "B")] * 2
            + [("P1", "P3", "B")] * 5 + [("P1", "P3", "A")] * 6)
    W = R.win_matrix(_cmp(rows))
    theta = R.bt_log_strengths(W, ridge=0.0)
    N = W + W.T
    np.fill_diagonal(N, 0.0)
    d = theta[:, None] - theta[None, :]
    grad = (N / (1.0 + np.exp(-d))).sum(axis=1) - W.sum(axis=1)
    assert np.abs(grad).max() < 1e-6


def test_matches_choix_with_ties_expanded_to_half_wins():
    """Cross-check against an independent BT implementation.

    ``choix`` takes integer (winner, loser) pairs, so the half-win encoding is
    expressed by doubling every comparison: a decisive result becomes two
    copies in the same direction, a tie becomes one copy in each direction.
    Scaling all counts by 2 leaves the MLE unchanged.
    """
    choix = pytest.importorskip("choix")
    rows = ([("P1", "P2", "A")] * 9 + [("P1", "P2", "B")] * 4
            + [("P1", "P2", "TIE")] * 3
            + [("P2", "P3", "A")] * 6 + [("P2", "P3", "B")] * 7
            + [("P2", "P3", "TIE")] * 5
            + [("P1", "P3", "A")] * 8 + [("P1", "P3", "B")] * 2
            + [("P1", "P3", "TIE")] * 1)
    idx = {p: i for i, p in enumerate(POLICIES3)}
    data = []
    for pa, pb, pref in rows:
        a, b = idx[pa], idx[pb]
        if pref == "A":
            data += [(a, b), (a, b)]
        elif pref == "B":
            data += [(b, a), (b, a)]
        else:
            data += [(a, b), (b, a)]
    ref = np.asarray(choix.ilsr_pairwise(len(POLICIES3), data, alpha=0.0))
    ref = ref - ref.mean()
    theta = R.bt_log_strengths(R.win_matrix(_cmp(rows)), ridge=0.0)
    assert theta == pytest.approx(ref, abs=1e-4)


def test_tiny_ridge_barely_moves_a_well_conditioned_estimate():
    rows = ([("P1", "P2", "A")] * 40 + [("P1", "P2", "B")] * 25
            + [("P2", "P3", "TIE")] * 30 + [("P2", "P3", "A")] * 20
            + [("P1", "P3", "B")] * 15 + [("P1", "P3", "A")] * 35)
    W = R.win_matrix(_cmp(rows))
    t0 = R.bt_log_strengths(W, ridge=0.0)
    t1 = R.bt_log_strengths(W, ridge=R.DEFAULT_RIDGE)
    assert np.abs(t0 - t1).max() < 1e-4


def test_policies_outside_the_set_are_dropped():
    rows = [("P1", "P2", "A"), ("P1", "other", "A"), ("other", "P3", "B")]
    cmp = _cmp(rows)
    assert cmp.n_sessions == 1


# --------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------


def _big_cmp(seed=7, n=400):
    rng = np.random.default_rng(seed)
    pairs = [("P1", "P2"), ("P2", "P3"), ("P1", "P3")]
    prefs = ["A", "B", "TIE"]
    rows = []
    for _ in range(n):
        pa, pb = pairs[rng.integers(0, 3)]
        rows.append((pa, pb, prefs[rng.integers(0, 3)]))
    return _cmp(rows)


def test_bootstrap_is_reproducible_with_a_fixed_seed():
    cmp = _big_cmp()
    a = R.bootstrap_bt(cmp, n_draws=64, seed=123, ridge=R.DEFAULT_RIDGE)
    b = R.bootstrap_bt(cmp, n_draws=64, seed=123, ridge=R.DEFAULT_RIDGE)
    assert np.array_equal(a.draws, b.draws)
    assert np.array_equal(a.point, b.point)


def test_bootstrap_differs_across_seeds():
    cmp = _big_cmp()
    a = R.bootstrap_bt(cmp, n_draws=64, seed=1, ridge=R.DEFAULT_RIDGE)
    b = R.bootstrap_bt(cmp, n_draws=64, seed=2, ridge=R.DEFAULT_RIDGE)
    assert not np.array_equal(a.draws, b.draws)


def test_bootstrap_resamples_sessions_not_comparisons():
    cmp = _big_cmp()
    res = R.bootstrap_bt(cmp, n_draws=32, seed=5, ridge=R.DEFAULT_RIDGE)
    assert res.draws.shape == (32, cmp.n_policies)
    assert res.n_sessions == cmp.n_sessions
    # every draw is mean-centred (identifiability holds draw by draw)
    assert np.abs(res.draws.mean(axis=1)).max() < 1e-9


def test_bootstrap_ci_brackets_the_point_estimate(seed=3):
    cmp = _big_cmp(seed=11, n=900)
    res = R.bootstrap_bt(cmp, n_draws=300, seed=seed, ridge=R.DEFAULT_RIDGE)
    lo, hi = R.strength_cis(res.draws)
    assert np.all(lo < res.point + 1e-9)
    assert np.all(hi > res.point - 1e-9)


def test_pairwise_win_prob_is_p_row_beats_col():
    """The full square matrix is P(theta_row > theta_col), NOT a flip prob."""
    draws = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [1.0, -1.0, 0.0]])
    beats = R.pairwise_win_prob(draws)
    assert beats.shape == (3, 3)
    assert np.allclose(np.diag(beats), 0.0)
    off = ~np.eye(3, dtype=bool)
    assert np.all((beats[off] >= 0) & (beats[off] <= 1))
    assert beats[0, 1] == pytest.approx(2 / 3)
    assert beats[1, 0] == pytest.approx(1 / 3)
    assert beats[0, 2] == pytest.approx(1.0)
    # exact complement off the diagonal
    assert beats[off] + beats.T[off] == pytest.approx(np.ones(6))


def test_rank_flip_matrix_is_the_probability_of_being_outranked():
    """F[i, j] = P(i outranked by j), upper triangle of the point ranking only.

    Point ranking is P1 (0.6) > P2 (0.0) > P3 (-0.6).  P2 beats P1 in 1 of the
    3 draws, so the frozen P1-over-P2 ordering flips with probability 1/3;
    P3 never beats P1 (flip 0) and beats P2 in 1 of 3 draws.
    """
    draws = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [1.0, -1.0, 0.0]])
    point = np.array([0.6, 0.0, -0.6])
    flip = R.rank_flip_matrix(draws, point)

    # upper triangle (row ranked above column) carries the flip probability
    assert flip[0, 1] == pytest.approx(1 / 3)
    assert flip[0, 2] == pytest.approx(0.0)
    assert flip[1, 2] == pytest.approx(1 / 3)
    # a flip probability is NOT the same number as P(row beats col)
    beats = R.pairwise_win_prob(draws)
    assert flip[0, 1] == pytest.approx(1.0 - beats[0, 1])
    assert flip[0, 1] != pytest.approx(beats[0, 1])
    # everything else is NaN: diagonal and the lower triangle
    assert np.isnan(np.diag(flip)).all()
    assert np.isnan(flip[1, 0]) and np.isnan(flip[2, 0]) and np.isnan(flip[2, 1])
    assert np.isnan(flip).sum() == 6


def test_rank_flip_matrix_follows_the_point_ranking_not_the_index_order():
    """Rows are policy-indexed; which cells are defined follows the ranking."""
    draws = np.array([[-1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]])
    point = np.array([-0.5, 0.5])  # P2 is ranked first
    flip = R.rank_flip_matrix(draws, point)
    assert np.isnan(flip[0, 1])
    assert flip[1, 0] == pytest.approx(1 / 3)


def test_rank_flip_matrix_splits_exact_ties():
    draws = np.array([[0.0, 0.0], [1.0, -1.0]])
    flip = R.rank_flip_matrix(draws, np.array([0.5, -0.5]))
    assert flip[0, 1] == pytest.approx(0.25)


def test_bootstrap_diagnostics_flags_separation():
    draws = np.array([[0.1, -0.1], [12.0, -12.0], [0.2, -0.2], [0.0, 0.0]])
    diag = R.bootstrap_diagnostics(draws, threshold=5.0)
    assert diag["n_draws"] == 4
    assert diag["n_draws_above_threshold"] == 1
    assert diag["max_abs_theta"] == pytest.approx(12.0)


def test_bootstrap_diagnostics_records_convergence():
    draws = np.array([[0.1, -0.1], [12.0, -12.0], [0.2, -0.2], [0.0, 0.0]])
    conv = np.array([True, False, True, True])
    grad = np.array([1e-12, 3e-4, 1e-11, 0.0])
    diag = R.bootstrap_diagnostics(draws, threshold=5.0, converged=conv,
                                   grad_max=grad)
    assert diag["n_draws_not_converged"] == 1
    assert diag["n_draws_not_converged_and_separated"] == 1
    assert diag["frac_draws_converged"] == pytest.approx(0.75)
    assert diag["grad_max_over_draws"] == pytest.approx(3e-4)


def test_estimand_label_names_the_penalized_map_when_draws_separate():
    sep = R.bootstrap_diagnostics(np.array([[9.0, -9.0], [0.1, -0.1]]))
    label = R.estimand_label(sep, 1e-6)
    assert "penalized-BT" in label and "MAP" in label and "NOT an MLE" in label
    assert R.estimand_token(sep, 1e-6).startswith("penalized-BT-MAP")

    clean = R.bootstrap_diagnostics(np.array([[0.2, -0.2], [0.1, -0.1]]))
    assert R.estimand_label(clean, 1e-6).startswith("BT MLE")
    assert R.estimand_token(clean, 1e-6).startswith("BT-MLE")


def test_bt_fit_reports_convergence_and_a_flat_gradient():
    rows = ([("P1", "P2", "A")] * 30 + [("P1", "P2", "B")] * 20
            + [("P2", "P3", "A")] * 25 + [("P1", "P3", "TIE")] * 10)
    fit = R.bt_fit(R.win_matrix(_cmp(rows)), ridge=R.DEFAULT_RIDGE)
    assert fit.success and fit.converged
    assert fit.grad_max < R.GRAD_TOL
    assert fit.n_iter >= 1
    # the wrapper returns exactly the fit's theta
    assert np.array_equal(
        fit.theta, R.bt_log_strengths(R.win_matrix(_cmp(rows)), ridge=R.DEFAULT_RIDGE)
    )


def test_bootstrap_records_per_draw_convergence_and_separation():
    cmp = _big_cmp()
    res = R.bootstrap_bt(cmp, n_draws=24, seed=9, ridge=R.DEFAULT_RIDGE)
    assert res.converged.shape == (24,) and res.converged.dtype == bool
    assert res.grad_max.shape == (24,)
    assert res.separated.shape == (24,) and res.separated.dtype == bool
    assert res.converged.all()
    assert not res.separated.any()  # dense 3-policy design never separates
    assert res.point_fit is not None and res.point_fit.converged
    expected = np.abs(res.draws).max(axis=1) > R.SEPARATION_THRESHOLD
    assert np.array_equal(res.separated, expected)


def test_ridge_sensitivity_bounds_the_ci_movement():
    cmp = _big_cmp(seed=13, n=300)
    sens = R.ridge_sensitivity(cmp, ridges=(1e-5, 1e-7), n_draws=40, seed=3)
    assert sens["ridges"] == [1e-5, 1e-7]
    assert set(sens["per_ridge"]) == {"1e-05", "1e-07"}
    assert sens["max_ci_endpoint_movement"] >= 0.0
    # a well-conditioned dense design barely notices the penalty
    assert sens["max_ci_endpoint_movement"] < 1e-3
    assert sens["max_ci_endpoint_movement_policy"] in cmp.policies
    assert set(sens["per_policy_max_movement"]) == set(cmp.policies)


def test_episode_counts_and_ordering():
    counts = R.episode_counts([["x", "y"], ["x", "z", "y"], ["x"]])
    assert counts == {"x": 3, "y": 2, "z": 1}
    assert R.order_policies(counts) == ["x", "y", "z"]


def test_comparison_tallies():
    rows = [("P1", "P2", "A"), ("P1", "P2", "B"), ("P1", "P2", "TIE"),
            ("P2", "P3", "TIE")]
    t = R.comparison_tallies(_cmp(rows))
    assert list(t["wins"]) == [1, 1, 0]
    assert list(t["losses"]) == [1, 1, 0]
    assert list(t["ties"]) == [1, 2, 1]
    assert list(t["n_comparisons"]) == [3, 4, 1]
    assert list(t["half_wins"]) == [1.5, 2.0, 0.5]
