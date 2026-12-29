# Report card — `cosmos_reason2_8b/video`

10,000 paired draws per target, seed 20260802. The human reference and the evaluator are refit on the same resample in every draw.

Targets: `session` resamples sessions; `rater` and `site` resample whole raters or sites; `drop-dominant` removes the most prolific rater; `site-equal` and `rater-equal` weight every site or rater equally. Regret is the human log-strength the pick gives up against the human winner of the same draw (0 when they agree).

## Own cohort (all episodes)

Sessions with both episodes scored: **2,545** (8 dropped as unscored). Share from the most prolific rater: 0.537.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **+0.619** [+0.238, +0.905] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0345**.
- Point τ vs the frozen full-data ranking: +0.619.

### 2. Selection

- Pick: **paligemma_diffusion_droid**, rank **2** of 7 in the human reference (human log-strength gap 0.165).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2545 | +0.619 [+0.238, +0.905] | 0.233 | 0.693 | 0.133 [0.000, 0.352] | 0.299 | 0.416 | 0.712 | 0.925 | 1.000 |
| rater | 2545 | +0.619 [+0.048, +0.905] | 0.110 | 0.839 | 0.182 [0.000, 0.444] | 0.153 | 0.237 | 0.570 | 0.867 | 0.988 |
| site | 2545 | +0.619 [+0.143, +0.905] | 0.112 | 0.805 | 0.174 [0.000, 0.399] | 0.155 | 0.243 | 0.583 | 0.902 | 0.993 |
| drop-dominant | 1179 | +0.429 [-0.048, +0.810] | 0.109 | 0.738 | 0.186 [0.000, 0.435] | 0.176 | 0.272 | 0.542 | 0.814 | 0.993 |
| site-equal | 2545 | +0.238 [-0.143, +0.810] | 0.096 | 0.650 | 0.303 [0.000, 0.726] | 0.141 | 0.194 | 0.331 | 0.509 | 0.828 |
| rater-equal | 2545 | +0.143 [-0.143, +0.810] | 0.246 | 0.443 | 0.259 [0.000, 0.824] | 0.297 | 0.355 | 0.485 | 0.611 | 0.823 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.413**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.667** [0.653, 0.679]; always-tie baseline on the same sessions 0.572 [0.566, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | +0.524 [+0.143, +0.810] | pi0_fast_droid (1) | 0.415 | 0.427 | 0.136 [0.000, 0.410] |
| rater | +0.524 [-0.143, +0.810] | pi0_fast_droid (1) | 0.386 | 0.395 | 0.153 [0.000, 0.426] |
| site | +0.524 [-0.143, +0.810] | pi0_fast_droid (1) | 0.342 | 0.336 | 0.173 [0.000, 0.427] |
| drop-dominant | +0.048 [-0.238, +0.524] | paligemma_diffusion_droid (4) | 0.058 | 0.595 | 0.218 [0.000, 0.473] |

Mean-score τ permutation p: 0.0681. The equal-weight targets are not computed for mean score.

