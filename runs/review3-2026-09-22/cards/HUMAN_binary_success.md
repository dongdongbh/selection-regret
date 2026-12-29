# Report card — `HUMAN binary_success`

10,000 paired draws per target, seed 20260802. The human reference and the evaluator are refit on the same resample in every draw.

Targets: `session` resamples sessions; `rater` and `site` resample whole raters or sites; `drop-dominant` removes the most prolific rater; `site-equal` and `rater-equal` weight every site or rater equally. Regret is the human log-strength the pick gives up against the human winner of the same draw (0 when they agree).

## Own cohort (all episodes)

Sessions with both episodes scored: **2,553** (0 dropped as unscored). Share from the most prolific rater: 0.537.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **+0.619** [+0.429, +1.000] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0345**.
- Point τ vs the frozen full-data ranking: +0.619.

### 2. Selection

- Pick: **pi0_fast_droid**, rank **1** of 7 in the human reference (human log-strength gap 0.000).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2553 | +0.619 [+0.429, +1.000] | 0.831 | 0.869 | 0.024 [0.000, 0.248] | 0.871 | 0.894 | 0.952 | 0.989 | 1.000 |
| rater | 2553 | +0.619 [-0.048, +0.905] | 0.666 | 0.722 | 0.079 [0.000, 0.438] | 0.695 | 0.727 | 0.804 | 0.892 | 0.990 |
| site | 2553 | +0.619 [-0.048, +0.810] | 0.681 | 0.728 | 0.072 [0.000, 0.422] | 0.711 | 0.745 | 0.819 | 0.917 | 0.988 |
| drop-dominant | 1183 | +0.143 [-0.048, +0.714] | 0.110 | 0.526 | 0.205 [0.000, 0.472] | 0.173 | 0.255 | 0.483 | 0.742 | 0.985 |
| site-equal | 2553 | +0.429 [-0.143, +0.810] | 0.232 | 0.640 | 0.210 [0.000, 0.689] | 0.306 | 0.383 | 0.546 | 0.705 | 0.904 |
| rater-equal | 2553 | +0.619 [-0.048, +0.810] | 0.194 | 0.942 | 0.296 [0.000, 0.909] | 0.245 | 0.302 | 0.428 | 0.557 | 0.785 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.860**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.642** [0.634, 0.651]; always-tie baseline on the same sessions 0.573 [0.566, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | +0.524 [+0.238, +0.905] | pi0_fast_droid (1) | 0.608 | 0.629 | 0.076 [0.000, 0.346] |
| rater | +0.524 [+0.143, +0.810] | pi0_fast_droid (1) | 0.614 | 0.601 | 0.085 [0.000, 0.411] |
| site | +0.524 [+0.143, +0.810] | pi0_fast_droid (1) | 0.639 | 0.595 | 0.079 [0.000, 0.387] |
| drop-dominant | +0.333 [+0.048, +0.810] | paligemma_fast_droid (5) | 0.225 | 0.414 | 0.168 [0.000, 0.465] |

Mean-score τ permutation p: 0.0681. The equal-weight targets are not computed for mean score.

