# Report card — `qwen25vl_7b/video`

10,000 paired draws per target, seed 20260802. The human reference and the evaluator are refit on the same resample in every draw.

Targets: `session` resamples sessions; `rater` and `site` resample whole raters or sites; `drop-dominant` removes the most prolific rater; `site-equal` and `rater-equal` weight every site or rater equally. Regret is the human log-strength the pick gives up against the human winner of the same draw (0 when they agree).

## Own cohort (all episodes)

Sessions with both episodes scored: **2,553** (0 dropped as unscored). Share from the most prolific rater: 0.537.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **+0.714** [+0.333, +0.905] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0151**.
- Point τ vs the frozen full-data ranking: +0.714.

### 2. Selection

- Pick: **paligemma_diffusion_droid**, rank **2** of 7 in the human reference (human log-strength gap 0.176).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2553 | +0.714 [+0.333, +0.905] | 0.392 | 0.611 | 0.102 [0.000, 0.327] | 0.446 | 0.542 | 0.787 | 0.956 | 1.000 |
| rater | 2553 | +0.714 [+0.238, +0.905] | 0.247 | 0.623 | 0.126 [0.000, 0.316] | 0.309 | 0.412 | 0.740 | 0.966 | 0.998 |
| site | 2553 | +0.714 [+0.238, +0.905] | 0.262 | 0.593 | 0.121 [0.000, 0.304] | 0.319 | 0.431 | 0.765 | 0.973 | 0.998 |
| drop-dominant | 1183 | +0.429 [+0.048, +0.905] | 0.205 | 0.398 | 0.138 [0.000, 0.391] | 0.306 | 0.431 | 0.699 | 0.898 | 0.997 |
| site-equal | 2553 | +0.619 [-0.048, +0.810] | 0.230 | 0.611 | 0.177 [0.000, 0.550] | 0.316 | 0.402 | 0.597 | 0.771 | 0.958 |
| rater-equal | 2553 | -0.048 [-0.143, +0.619] | 0.063 | 0.557 | 0.419 [0.000, 1.077] | 0.086 | 0.117 | 0.226 | 0.372 | 0.671 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.361**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.706** [0.693, 0.719]; always-tie baseline on the same sessions 0.573 [0.566, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | +0.619 [+0.143, +0.810] | paligemma_diffusion_droid (2) | 0.401 | 0.553 | 0.109 [0.000, 0.360] |
| rater | +0.619 [-0.143, +0.810] | paligemma_diffusion_droid (2) | 0.278 | 0.534 | 0.142 [0.000, 0.418] |
| site | +0.619 [-0.143, +0.905] | paligemma_diffusion_droid (2) | 0.302 | 0.500 | 0.119 [0.000, 0.362] |
| drop-dominant | +0.048 [-0.238, +0.619] | paligemma_diffusion_droid (4) | 0.113 | 0.288 | 0.198 [0.000, 0.478] |

Mean-score τ permutation p: 0.0345. The equal-weight targets are not computed for mean score.

