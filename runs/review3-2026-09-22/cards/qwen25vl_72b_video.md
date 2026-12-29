# Report card — `qwen25vl_72b/video`

10,000 paired draws per target, seed 20260802. The human reference and the evaluator are refit on the same resample in every draw.

Targets: `session` resamples sessions; `rater` and `site` resample whole raters or sites; `drop-dominant` removes the most prolific rater; `site-equal` and `rater-equal` weight every site or rater equally. Regret is the human log-strength the pick gives up against the human winner of the same draw (0 when they agree).

## Own cohort (all episodes)

Sessions with both episodes scored: **2,553** (0 dropped as unscored). Share from the most prolific rater: 0.537.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **+0.714** [+0.429, +0.905] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0151**.
- Point τ vs the frozen full-data ranking: +0.714.

### 2. Selection

- Pick: **pi0_fast_droid**, rank **1** of 7 in the human reference (human log-strength gap 0.000).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2553 | +0.714 [+0.429, +0.905] | 0.591 | 0.584 | 0.063 [0.000, 0.302] | 0.641 | 0.718 | 0.880 | 0.974 | 1.000 |
| rater | 2553 | +0.714 [+0.143, +1.000] | 0.529 | 0.593 | 0.083 [0.000, 0.406] | 0.581 | 0.656 | 0.843 | 0.930 | 0.993 |
| site | 2553 | +0.714 [+0.143, +1.000] | 0.519 | 0.621 | 0.074 [0.000, 0.359] | 0.578 | 0.679 | 0.888 | 0.955 | 0.993 |
| drop-dominant | 1183 | +0.333 [-0.048, +0.810] | 0.184 | 0.346 | 0.167 [0.000, 0.446] | 0.268 | 0.367 | 0.604 | 0.815 | 0.991 |
| site-equal | 2553 | +0.429 [-0.143, +0.810] | 0.115 | 0.612 | 0.243 [0.000, 0.627] | 0.174 | 0.248 | 0.440 | 0.644 | 0.915 |
| rater-equal | 2553 | +0.524 [+0.143, +0.905] | 0.309 | 0.308 | 0.190 [0.000, 0.681] | 0.373 | 0.441 | 0.586 | 0.724 | 0.918 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.481**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.711** [0.699, 0.723]; always-tie baseline on the same sessions 0.573 [0.566, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | +0.714 [+0.429, +1.000] | pi0_fast_droid (1) | 0.889 | 0.938 | 0.013 [0.000, 0.206] |
| rater | +0.714 [+0.143, +1.000] | pi0_fast_droid (1) | 0.718 | 0.772 | 0.062 [0.000, 0.413] |
| site | +0.714 [+0.143, +1.000] | pi0_fast_droid (1) | 0.689 | 0.775 | 0.071 [0.000, 0.441] |
| drop-dominant | +0.429 [+0.048, +0.810] | paligemma_fast_droid (5) | 0.153 | 0.471 | 0.191 [0.000, 0.474] |

Mean-score τ permutation p: 0.0151. The equal-weight targets are not computed for mean score.

