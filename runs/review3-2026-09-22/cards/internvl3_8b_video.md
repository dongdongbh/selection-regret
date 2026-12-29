# Report card — `internvl3_8b/video`

10,000 paired draws per target, seed 20260802. The human reference and the evaluator are refit on the same resample in every draw.

Targets: `session` resamples sessions; `rater` and `site` resample whole raters or sites; `drop-dominant` removes the most prolific rater; `site-equal` and `rater-equal` weight every site or rater equally. Regret is the human log-strength the pick gives up against the human winner of the same draw (0 when they agree).

## Own cohort (all episodes)

Sessions with both episodes scored: **2,553** (0 dropped as unscored). Share from the most prolific rater: 0.537.

### 1. Rank agreement

- τ vs the human reference refit on these sessions: **+0.714** [+0.238, +0.905] (95% paired session bootstrap).
- Exact one-sided permutation p for τ at n = 7 (5,040 orderings; ignores the reference's own noise): **0.0151**.
- Point τ vs the frozen full-data ranking: +0.714.

### 2. Selection

- Pick: **paligemma_diffusion_droid**, rank **2** of 7 in the human reference (human log-strength gap 0.176).

| target | n | τ [95% CI] | winner agreement | keeps own pick | mean regret [95% CI] | P(regret≤0.05) | P(regret≤0.1) | P(regret≤0.2) | P(regret≤0.3) | P(regret≤0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| session | 2553 | +0.714 [+0.238, +0.905] | 0.205 | 0.625 | 0.148 [0.000, 0.365] | 0.257 | 0.360 | 0.658 | 0.907 | 0.999 |
| rater | 2553 | +0.714 [+0.333, +0.905] | 0.231 | 0.654 | 0.128 [0.000, 0.306] | 0.303 | 0.402 | 0.723 | 0.970 | 0.999 |
| site | 2553 | +0.714 [+0.333, +0.905] | 0.271 | 0.625 | 0.124 [0.000, 0.307] | 0.341 | 0.435 | 0.719 | 0.969 | 0.998 |
| drop-dominant | 1183 | +0.810 [+0.238, +0.905] | 0.414 | 0.457 | 0.083 [0.000, 0.350] | 0.542 | 0.659 | 0.843 | 0.948 | 0.999 |
| site-equal | 2553 | +0.333 [-0.048, +0.810] | 0.201 | 0.397 | 0.209 [0.000, 0.623] | 0.274 | 0.354 | 0.531 | 0.706 | 0.924 |
| rater-equal | 2553 | +0.429 [-0.048, +0.714] | 0.236 | 0.577 | 0.228 [0.000, 0.775] | 0.299 | 0.373 | 0.527 | 0.673 | 0.875 |

### 3. Ties and pairwise accuracy

- Induced tie rate: **0.562**.
- Pairwise accuracy (match 1, call vs tie 0.5, opposite 0): **0.650** [0.638, 0.662]; always-tie baseline on the same sessions 0.573 [0.566, 0.579] (2,000 session draws).

### 4. Decision rule: mean score per policy instead of induced-preference BT

| target | τ [95% CI] | pick (human rank) | winner agreement | keeps own pick | mean regret [95% CI] |
|---|---|---|---|---|---|
| session | +0.333 [+0.048, +0.714] | paligemma_diffusion_droid (2) | 0.032 | 0.734 | 0.201 [0.000, 0.415] |
| rater | +0.333 [+0.048, +0.810] | paligemma_diffusion_droid (2) | 0.057 | 0.650 | 0.217 [0.000, 0.450] |
| site | +0.333 [+0.048, +0.810] | paligemma_diffusion_droid (2) | 0.046 | 0.649 | 0.207 [0.000, 0.402] |
| drop-dominant | +0.143 [-0.143, +0.714] | paligemma_fast_droid (5) | 0.115 | 0.559 | 0.227 [0.000, 0.497] |

Mean-score τ permutation p: 0.1907. The equal-weight targets are not computed for mean score.

## 6. Second configuration (`--rerun-scores`)

- Episode scores changed: **747 / 5,105 = 0.146**.
- Session outcomes changed: **463 / 2,552**: tie formed 210, tie broken 218, A-B reversal 35.
- Adjacent rank exchanges between the two point rankings: **1** [('paligemma_fast_specialist_droid', 'paligemma_fast_droid')] (τ between them +0.905; τ vs human +0.714 → +0.619).
- Pick changed: **no** (paligemma_diffusion_droid → paligemma_diffusion_droid).

