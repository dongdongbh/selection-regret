# Report card — `roboreward_4b/video`

10,000 paired draws per target, seed 20260802. The human reference and the evaluator are refit on the same resample in every draw.

Targets: `session` resamples sessions; `rater` and `site` resample whole raters or sites; `drop-dominant` removes the most prolific rater; `site-equal` and `rater-equal` weight every site or rater equally. Regret is the human log-strength the pick gives up against the human winner of the same draw (0 when they agree).

## Own cohort (all episodes)

Sessions with both episodes scored: **2,553** (0 dropped as unscored). Share from the most prolific rater: 0.537.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **+0.810** [+0.238, +0.905] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0054**.
- Point τ vs the frozen full-data ranking: +0.810.

### 2. Selection

- Pick: **pi0_fast_droid**, rank **1** of 7 in the human reference (human log-strength gap 0.000).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2553 | +0.810 [+0.238, +0.905] | 0.398 | 0.385 | 0.109 [0.000, 0.345] | 0.443 | 0.521 | 0.749 | 0.938 | 1.000 |
| rater | 2553 | +0.810 [+0.238, +0.905] | 0.519 | 0.418 | 0.078 [0.000, 0.329] | 0.579 | 0.657 | 0.846 | 0.960 | 0.998 |
| site | 2553 | +0.810 [+0.238, +0.905] | 0.567 | 0.439 | 0.056 [0.000, 0.278] | 0.642 | 0.741 | 0.938 | 0.983 | 0.998 |
| drop-dominant | 1183 | +0.429 [+0.143, +0.810] | 0.279 | 0.601 | 0.113 [0.000, 0.374] | 0.402 | 0.530 | 0.776 | 0.928 | 0.998 |
| site-equal | 2553 | +0.619 [+0.048, +0.905] | 0.359 | 0.665 | 0.138 [0.000, 0.570] | 0.456 | 0.544 | 0.710 | 0.837 | 0.957 |
| rater-equal | 2553 | +0.619 [+0.143, +0.905] | 0.269 | 0.420 | 0.207 [0.000, 0.677] | 0.326 | 0.394 | 0.550 | 0.697 | 0.906 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.409**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.733** [0.720, 0.746]; always-tie baseline on the same sessions 0.573 [0.566, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | +0.429 [+0.143, +0.810] | paligemma_fast_droid (5) | 0.319 | 0.379 | 0.161 [0.000, 0.415] |
| rater | +0.429 [+0.143, +0.714] | paligemma_fast_droid (5) | 0.300 | 0.506 | 0.194 [0.000, 0.460] |
| site | +0.429 [+0.143, +0.810] | paligemma_fast_droid (5) | 0.332 | 0.483 | 0.179 [0.000, 0.457] |
| drop-dominant | +0.333 [+0.048, +0.714] | paligemma_fast_droid (5) | 0.059 | 0.841 | 0.265 [0.000, 0.515] |

Mean-score τ permutation p: 0.1194. The equal-weight targets are not computed for mean score.

