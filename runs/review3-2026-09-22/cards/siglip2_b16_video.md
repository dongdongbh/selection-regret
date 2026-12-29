# Report card — `siglip2_b16/video`

10,000 paired draws per target, seed 20260802. The human reference and the evaluator are refit on the same resample in every draw.

Targets: `session` resamples sessions; `rater` and `site` resample whole raters or sites; `drop-dominant` removes the most prolific rater; `site-equal` and `rater-equal` weight every site or rater equally. Regret is the human log-strength the pick gives up against the human winner of the same draw (0 when they agree).

## Own cohort (all episodes)

Sessions with both episodes scored: **2,553** (0 dropped as unscored). Share from the most prolific rater: 0.537.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **-0.714** [-0.905, -0.238] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0151**.
- Point τ vs the frozen full-data ranking: -0.714.

### 2. Selection

- Pick: **paligemma_binning_droid**, rank **7** of 7 in the human reference (human log-strength gap 3.117).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2553 | -0.714 [-0.905, -0.238] | 0.000 | 1.000 | 3.134 [2.797, 3.514] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| rater | 2553 | -0.714 [-0.810, -0.048] | 0.002 | 0.989 | 3.004 [2.086, 3.852] | 0.003 | 0.004 | 0.006 | 0.008 | 0.011 |
| site | 2553 | -0.714 [-0.810, +0.048] | 0.001 | 0.990 | 3.029 [2.119, 3.975] | 0.001 | 0.001 | 0.002 | 0.005 | 0.009 |
| drop-dominant | 1183 | -0.333 [-0.714, +0.143] | 0.001 | 0.994 | 2.477 [2.105, 2.915] | 0.002 | 0.002 | 0.003 | 0.005 | 0.006 |
| site-equal | 2553 | +0.143 [-0.619, +0.333] | 0.005 | 0.985 | 1.767 [0.766, 3.260] | 0.005 | 0.006 | 0.008 | 0.009 | 0.013 |
| rater-equal | 2553 | -0.333 [-0.619, +0.429] | 0.090 | 0.326 | 0.974 [0.000, 3.156] | 0.117 | 0.153 | 0.234 | 0.331 | 0.518 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.000**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.432** [0.415, 0.450]; always-tie baseline on the same sessions 0.573 [0.566, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | -0.810 [-0.905, -0.333] | paligemma_binning_droid (7) | 0.000 | 0.969 | 3.048 [0.451, 3.511] |
| rater | -0.810 [-0.905, -0.143] | paligemma_binning_droid (7) | 0.002 | 0.909 | 2.842 [0.293, 3.852] |
| site | -0.810 [-0.905, -0.048] | paligemma_binning_droid (7) | 0.002 | 0.872 | 2.786 [0.287, 3.975] |
| drop-dominant | -0.619 [-0.810, -0.048] | paligemma_binning_droid (7) | 0.010 | 0.722 | 1.893 [0.146, 2.885] |

Mean-score τ permutation p: 0.0054. The equal-weight targets are not computed for mean score.

