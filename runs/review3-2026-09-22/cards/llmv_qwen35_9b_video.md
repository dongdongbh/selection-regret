# Report card — `llmv_qwen35_9b/video`

10,000 paired draws per target, seed 20260802. The human reference and the evaluator are refit on the same resample in every draw.

Targets: `session` resamples sessions; `rater` and `site` resample whole raters or sites; `drop-dominant` removes the most prolific rater; `site-equal` and `rater-equal` weight every site or rater equally. Regret is the human log-strength the pick gives up against the human winner of the same draw (0 when they agree).

## Own cohort (all episodes)

Sessions with both episodes scored: **2,506** (47 dropped as unscored). Share from the most prolific rater: 0.538.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **+0.810** [+0.429, +1.000] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0054**.
- Point τ vs the frozen full-data ranking: +0.810.

### 2. Selection

- Pick: **pi0_fast_droid**, rank **1** of 7 in the human reference (human log-strength gap 0.000).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2506 | +0.810 [+0.429, +1.000] | 0.827 | 0.841 | 0.023 [0.000, 0.229] | 0.862 | 0.893 | 0.961 | 0.994 | 1.000 |
| rater | 2506 | +0.810 [+0.333, +0.905] | 0.661 | 0.868 | 0.052 [0.000, 0.296] | 0.711 | 0.773 | 0.902 | 0.976 | 0.998 |
| site | 2506 | +0.810 [+0.333, +0.905] | 0.614 | 0.842 | 0.053 [0.000, 0.286] | 0.682 | 0.768 | 0.918 | 0.980 | 0.998 |
| drop-dominant | 1157 | +0.810 [+0.143, +0.905] | 0.258 | 0.806 | 0.112 [0.000, 0.355] | 0.381 | 0.520 | 0.787 | 0.939 | 0.999 |
| site-equal | 2506 | +0.619 [-0.143, +0.905] | 0.387 | 0.554 | 0.125 [0.000, 0.494] | 0.481 | 0.570 | 0.723 | 0.848 | 0.976 |
| rater-equal | 2506 | +0.333 [-0.143, +0.714] | 0.250 | 0.309 | 0.268 [0.000, 0.961] | 0.302 | 0.364 | 0.496 | 0.619 | 0.817 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.000**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.716** [0.700, 0.732]; always-tie baseline on the same sessions 0.572 [0.565, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | +0.619 [+0.429, +0.905] | pi0_fast_droid (1) | 0.915 | 0.950 | 0.011 [0.000, 0.197] |
| rater | +0.619 [+0.143, +0.810] | pi0_fast_droid (1) | 0.687 | 0.729 | 0.080 [0.000, 0.453] |
| site | +0.619 [+0.238, +0.810] | pi0_fast_droid (1) | 0.695 | 0.737 | 0.077 [0.000, 0.442] |
| drop-dominant | +0.429 [+0.143, +0.810] | paligemma_fast_droid (5) | 0.147 | 0.596 | 0.214 [0.000, 0.496] |

Mean-score τ permutation p: 0.0345. The equal-weight targets are not computed for mean score.

