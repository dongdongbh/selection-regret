# Report card — `claude_opus55`

10,000 paired draws per target, seed 20260802. The human reference and the evaluator are refit on the same resample in every draw.

Targets: `session` resamples sessions; `rater` and `site` resample whole raters or sites; `drop-dominant` removes the most prolific rater; `site-equal` and `rater-equal` weight every site or rater equally. Regret is the human log-strength the pick gives up against the human winner of the same draw (0 when they agree).

## Own cohort (all episodes)

Sessions with both episodes scored: **2,551** (2 dropped as unscored). Share from the most prolific rater: 0.537.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **+0.905** [+0.524, +1.000] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0014**.
- Point τ vs the frozen full-data ranking: +0.905.

### 2. Selection

- Pick: **pi0_fast_droid**, rank **1** of 7 in the human reference (human log-strength gap 0.000).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2551 | +0.905 [+0.524, +1.000] | 0.933 | 0.988 | 0.003 [0.000, 0.050] | 0.975 | 0.991 | 0.999 | 1.000 | 1.000 |
| rater | 2551 | +0.905 [+0.238, +1.000] | 0.734 | 0.919 | 0.040 [0.000, 0.291] | 0.779 | 0.826 | 0.925 | 0.978 | 0.999 |
| site | 2551 | +0.905 [+0.143, +1.000] | 0.727 | 0.925 | 0.039 [0.000, 0.285] | 0.774 | 0.835 | 0.938 | 0.979 | 0.998 |
| drop-dominant | 1181 | +0.810 [+0.143, +0.905] | 0.300 | 0.736 | 0.099 [0.000, 0.337] | 0.435 | 0.571 | 0.820 | 0.953 | 0.999 |
| site-equal | 2551 | +0.905 [+0.238, +0.905] | 0.394 | 0.515 | 0.111 [0.000, 0.473] | 0.502 | 0.598 | 0.767 | 0.883 | 0.982 |
| rater-equal | 2551 | +0.238 [-0.238, +0.714] | 0.118 | 0.412 | 0.353 [0.000, 1.019] | 0.155 | 0.201 | 0.318 | 0.473 | 0.743 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.528**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.711** [0.700, 0.723]; always-tie baseline on the same sessions 0.573 [0.566, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | +0.714 [+0.429, +1.000] | pi0_fast_droid (1) | 0.905 | 0.957 | 0.009 [0.000, 0.133] |
| rater | +0.714 [+0.238, +0.905] | pi0_fast_droid (1) | 0.777 | 0.814 | 0.030 [0.000, 0.265] |
| site | +0.714 [+0.238, +0.905] | pi0_fast_droid (1) | 0.755 | 0.834 | 0.030 [0.000, 0.236] |
| drop-dominant | +0.619 [+0.143, +0.905] | pi0_fast_droid (3) | 0.330 | 0.461 | 0.103 [0.000, 0.374] |

Mean-score τ permutation p: 0.0151. The equal-weight targets are not computed for mean score.

## Matched cohort (the paper's 2,498 sessions)

Sessions with both episodes scored: **2,496** (57 dropped as unscored). Share from the most prolific rater: 0.539.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **+0.905** [+0.524, +1.000] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0014**.
- Point τ vs the frozen full-data ranking: +0.905.

### 2. Selection

- Pick: **pi0_fast_droid**, rank **1** of 7 in the human reference (human log-strength gap 0.000).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2496 | +0.905 [+0.524, +1.000] | 0.934 | 0.985 | 0.003 [0.000, 0.045] | 0.977 | 0.991 | 0.999 | 1.000 | 1.000 |
| rater | 2496 | +0.905 [+0.238, +1.000] | 0.751 | 0.892 | 0.036 [0.000, 0.276] | 0.795 | 0.842 | 0.934 | 0.981 | 0.999 |
| site | 2496 | +0.905 [+0.143, +1.000] | 0.747 | 0.901 | 0.034 [0.000, 0.274] | 0.800 | 0.857 | 0.945 | 0.982 | 0.998 |
| drop-dominant | 1151 | +0.810 [+0.143, +0.905] | 0.341 | 0.660 | 0.090 [0.000, 0.325] | 0.469 | 0.610 | 0.845 | 0.962 | 0.999 |
| site-equal | 2496 | +0.714 [+0.143, +0.905] | 0.381 | 0.557 | 0.125 [0.000, 0.524] | 0.480 | 0.573 | 0.737 | 0.851 | 0.969 |
| rater-equal | 2496 | +0.238 [-0.238, +0.714] | 0.124 | 0.411 | 0.352 [0.000, 1.012] | 0.161 | 0.207 | 0.327 | 0.475 | 0.744 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.530**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.712** [0.701, 0.724]; always-tie baseline on the same sessions 0.572 [0.565, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | +0.714 [+0.429, +1.000] | pi0_fast_droid (1) | 0.900 | 0.950 | 0.010 [0.000, 0.154] |
| rater | +0.714 [+0.238, +0.905] | pi0_fast_droid (1) | 0.788 | 0.782 | 0.030 [0.000, 0.270] |
| site | +0.714 [+0.238, +0.905] | pi0_fast_droid (1) | 0.769 | 0.807 | 0.028 [0.000, 0.232] |
| drop-dominant | +0.619 [+0.143, +0.905] | pi0_fast_droid (3) | 0.353 | 0.368 | 0.106 [0.000, 0.394] |

Mean-score τ permutation p: 0.0151. The equal-weight targets are not computed for mean score.

