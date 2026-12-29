# Report card — `HUMAN partial_success`

10,000 paired draws per target, seed 20260802. The human reference and the evaluator are refit on the same resample in every draw.

Targets: `session` resamples sessions; `rater` and `site` resample whole raters or sites; `drop-dominant` removes the most prolific rater; `site-equal` and `rater-equal` weight every site or rater equally. Regret is the human log-strength the pick gives up against the human winner of the same draw (0 when they agree).

## Own cohort (all episodes)

Sessions with both episodes scored: **2,553** (0 dropped as unscored). Share from the most prolific rater: 0.537.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **+0.905** [+0.714, +1.000] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0014**.
- Point τ vs the frozen full-data ranking: +0.905.

### 2. Selection

- Pick: **pi0_fast_droid**, rank **1** of 7 in the human reference (human log-strength gap 0.000).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2553 | +0.905 [+0.714, +1.000] | 0.954 | 0.982 | 0.001 [0.000, 0.020] | 0.994 | 1.000 | 1.000 | 1.000 | 1.000 |
| rater | 2553 | +0.905 [+0.619, +1.000] | 0.850 | 0.786 | 0.011 [0.000, 0.133] | 0.913 | 0.957 | 0.993 | 0.999 | 1.000 |
| site | 2553 | +0.905 [+0.619, +1.000] | 0.821 | 0.809 | 0.017 [0.000, 0.194] | 0.887 | 0.937 | 0.976 | 0.992 | 1.000 |
| drop-dominant | 1183 | +0.714 [+0.524, +1.000] | 0.616 | 0.429 | 0.026 [0.000, 0.150] | 0.780 | 0.904 | 0.995 | 1.000 | 1.000 |
| site-equal | 2553 | +0.905 [+0.429, +1.000] | 0.691 | 0.388 | 0.027 [0.000, 0.194] | 0.805 | 0.894 | 0.977 | 0.995 | 1.000 |
| rater-equal | 2553 | +0.810 [+0.524, +1.000] | 0.706 | 0.356 | 0.034 [0.000, 0.249] | 0.789 | 0.858 | 0.951 | 0.988 | 1.000 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.195**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.969** [0.964, 0.974]; always-tie baseline on the same sessions 0.573 [0.566, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | +0.429 [+0.429, +0.905] | pi0_fast_droid (1) | 0.864 | 0.904 | 0.018 [0.000, 0.222] |
| rater | +0.429 [+0.333, +0.905] | pi0_fast_droid (1) | 0.716 | 0.692 | 0.064 [0.000, 0.399] |
| site | +0.429 [+0.238, +0.810] | pi0_fast_droid (1) | 0.703 | 0.695 | 0.073 [0.000, 0.446] |
| drop-dominant | +0.429 [+0.143, +0.810] | paligemma_fast_droid (5) | 0.194 | 0.610 | 0.190 [0.000, 0.465] |

Mean-score τ permutation p: 0.1194. The equal-weight targets are not computed for mean score.

