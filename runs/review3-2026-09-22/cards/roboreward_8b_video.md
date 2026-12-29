# Report card — `roboreward_8b/video`

10,000 paired draws per target, seed 20260802. The human reference and the evaluator are refit on the same resample in every draw.

Targets: `session` resamples sessions; `rater` and `site` resample whole raters or sites; `drop-dominant` removes the most prolific rater; `site-equal` and `rater-equal` weight every site or rater equally. Regret is the human log-strength the pick gives up against the human winner of the same draw (0 when they agree).

## Own cohort (all episodes)

Sessions with both episodes scored: **2,553** (0 dropped as unscored). Share from the most prolific rater: 0.537.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **+0.714** [+0.333, +0.905] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0151**.
- Point τ vs the frozen full-data ranking: +0.714.

### 2. Selection

- Pick: **pi0_fast_droid**, rank **1** of 7 in the human reference (human log-strength gap 0.000).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2553 | +0.714 [+0.333, +0.905] | 0.422 | 0.399 | 0.094 [0.000, 0.317] | 0.477 | 0.570 | 0.815 | 0.966 | 1.000 |
| rater | 2553 | +0.714 [+0.238, +0.905] | 0.485 | 0.433 | 0.075 [0.000, 0.288] | 0.548 | 0.638 | 0.882 | 0.979 | 0.999 |
| site | 2553 | +0.714 [+0.238, +0.905] | 0.524 | 0.507 | 0.067 [0.000, 0.299] | 0.598 | 0.690 | 0.905 | 0.976 | 0.997 |
| drop-dominant | 1183 | +0.429 [+0.048, +0.810] | 0.298 | 0.601 | 0.095 [0.000, 0.330] | 0.439 | 0.586 | 0.840 | 0.959 | 0.999 |
| site-equal | 2553 | +0.905 [+0.143, +1.000] | 0.485 | 0.751 | 0.091 [0.000, 0.464] | 0.592 | 0.679 | 0.820 | 0.904 | 0.983 |
| rater-equal | 2553 | +0.429 [+0.048, +0.810] | 0.269 | 0.730 | 0.190 [0.000, 0.654] | 0.340 | 0.420 | 0.590 | 0.737 | 0.921 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.404**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.750** [0.739, 0.763]; always-tie baseline on the same sessions 0.573 [0.566, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | +0.429 [+0.143, +0.810] | paligemma_fast_droid (5) | 0.288 | 0.434 | 0.169 [0.000, 0.416] |
| rater | +0.429 [+0.048, +0.810] | paligemma_fast_droid (5) | 0.288 | 0.496 | 0.186 [0.000, 0.442] |
| site | +0.429 [+0.048, +0.810] | paligemma_fast_droid (5) | 0.320 | 0.475 | 0.181 [0.000, 0.443] |
| drop-dominant | +0.333 [+0.048, +0.714] | paligemma_fast_droid (5) | 0.096 | 0.702 | 0.235 [0.000, 0.500] |

Mean-score τ permutation p: 0.1194. The equal-weight targets are not computed for mean score.

