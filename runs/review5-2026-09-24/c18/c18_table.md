# C18 — main table on the matched cohort

All arms on the same **2,498** sessions (every non-clean evaluator scored them; c1's matched cohort). Winner agreement = share of paired bootstrap draws where the evaluator's top-1 equals the reference top-1 of the same draw. Point values: c1 (10,000 draws, seed 20260802). Frozen regret: c9 (copied).

## Main table (matched cohort)

Winner-agreement columns: resampling unit session / rater / site; reweighted targets site-equal / rater-equal; drop-dominant removes the dominant rater's sessions (1,153 left). τ, point pick and regret use the session scheme. The session column's interval is the double bootstrap (400 outer × 1000 inner). Regret = reference log-strength of the reference winner minus that of the evaluator's pick, same draw; frozen regret fixes the evaluator's pick at its whole-cohort point pick.

| arm | status | τ [95% CI] | point pick (ref. rank) | session [double-bootstrap 95%] | rater | site | site-equal | rater-equal | drop-dominant | regret, session [95%] | frozen regret, session [95%] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| roboreward_4b/video | registered | +0.619 [+0.143, +0.810] | paligemma_diffusion_droid (2) | 0.325 [0.037, 0.868] | 0.426 | 0.491 | 0.318 | 0.252 | 0.215 | 0.131 [0.000, 0.375] | 0.182 [0.000, 0.382] |
| roboreward_8b/video | registered | +0.810 [+0.238, +0.905] | pi0_fast_droid (1) | 0.419 [0.069, 0.912] | 0.461 | 0.489 | 0.477 | 0.266 | 0.273 | 0.097 [0.000, 0.324] | 0.002 [0.000, 0.034] |
| cosmos_reason2_8b/video | registered | +0.619 [+0.238, +0.905] | paligemma_diffusion_droid (2) | 0.159 [0.010, 0.665] | 0.059 | 0.049 | 0.088 | 0.234 | 0.102 | 0.162 [0.000, 0.386] | 0.182 [0.000, 0.382] |
| qwen25vl_7b/video | registered | +0.714 [+0.333, +0.905] | paligemma_diffusion_droid (2) | 0.299 [0.036, 0.878] | 0.199 | 0.219 | 0.240 | 0.067 | 0.193 | 0.122 [0.000, 0.346] | 0.182 [0.000, 0.382] |
| internvl3_8b/video | registered | +0.714 [+0.238, +0.905] | paligemma_diffusion_droid (2) | 0.169 [0.012, 0.772] | 0.224 | 0.244 | 0.222 | 0.228 | 0.413 | 0.158 [0.000, 0.380] | 0.182 [0.000, 0.382] |
| siglip2_b16/video | registered | -0.714 [-0.905, -0.238] | paligemma_binning_droid (7) | 0.000 [0.000, 0.000] | 0.002 | 0.002 | 0.005 | 0.082 | 0.001 | 3.125 [2.794, 3.493] | 3.125 [2.794, 3.493] |
| qwen25vl_72b/video | exploratory | +0.714 [+0.429, +1.000] | pi0_fast_droid (1) | 0.573 [0.128, 0.938] | 0.445 | 0.462 | 0.133 | 0.303 | 0.198 | 0.066 [0.000, 0.299] | 0.002 [0.000, 0.034] |
| llmv_qwen35_9b/video | exploratory | +0.810 [+0.429, +1.000] | pi0_fast_droid (1) | 0.795 [0.196, 0.981] | 0.616 | 0.571 | 0.382 | 0.246 | 0.247 | 0.026 [0.000, 0.230] | 0.002 [0.000, 0.034] |
| HUMAN partial_success | human-ceiling | +0.905 [+0.714, +1.000] | pi0_fast_droid (1) | 0.967 [0.683, 0.999] | 0.858 | 0.833 | 0.725 | 0.715 | 0.633 | 0.001 [0.000, 0.007] | 0.002 [0.000, 0.034] |

## Reference winner and keep-rate per scheme (matched cohort)

Keep-rate = share of draws where the reference top-1 equals its own point top-1.

| scheme | n | reference winner | keep-rate |
|---|---|---|---|
| session | 2498 | pi0_fast_droid | 0.945 |
| rater | 2498 | pi0_fast_droid | 0.690 |
| site | 2498 | pi0_fast_droid | 0.692 |
| site-equal | 2498 | paligemma_fast_specialist_droid | 0.449 |
| rater-equal | 2498 | paligemma_vq_droid | 0.530 |
| drop-dominant | 1153 | paligemma_vq_droid | 0.536 |

## Regret (resampled) per scheme, mean [single-level 95%]

| arm | session | rater | site | site-equal | rater-equal | drop-dominant |
|---|---|---|---|---|---|---|
| roboreward_4b/video | 0.131 [0.000, 0.375] | 0.101 [0.000, 0.346] | 0.070 [0.000, 0.298] | 0.161 [0.000, 0.630] | 0.219 [0.000, 0.699] | 0.138 [0.000, 0.410] |
| roboreward_8b/video | 0.097 [0.000, 0.324] | 0.081 [0.000, 0.301] | 0.071 [0.000, 0.295] | 0.097 [0.000, 0.489] | 0.197 [0.000, 0.663] | 0.104 [0.000, 0.345] |
| cosmos_reason2_8b/video | 0.162 [0.000, 0.386] | 0.201 [0.000, 0.454] | 0.196 [0.000, 0.414] | 0.313 [0.000, 0.732] | 0.274 [0.000, 0.848] | 0.198 [0.000, 0.458] |
| qwen25vl_7b/video | 0.122 [0.000, 0.346] | 0.138 [0.000, 0.327] | 0.132 [0.000, 0.311] | 0.177 [0.000, 0.567] | 0.412 [0.000, 1.067] | 0.147 [0.000, 0.418] |
| internvl3_8b/video | 0.158 [0.000, 0.380] | 0.131 [0.000, 0.308] | 0.128 [0.000, 0.313] | 0.196 [0.000, 0.604] | 0.234 [0.000, 0.771] | 0.085 [0.000, 0.354] |
| siglip2_b16/video | 3.125 [2.794, 3.493] | 2.988 [2.050, 3.847] | 3.010 [2.064, 3.976] | 1.745 [0.772, 3.238] | 1.096 [0.000, 3.165] | 2.452 [2.086, 2.883] |
| qwen25vl_72b/video | 0.066 [0.000, 0.299] | 0.092 [0.000, 0.373] | 0.076 [0.000, 0.284] | 0.231 [0.000, 0.615] | 0.198 [0.000, 0.695] | 0.154 [0.000, 0.439] |
| llmv_qwen35_9b/video | 0.026 [0.000, 0.230] | 0.059 [0.000, 0.301] | 0.060 [0.000, 0.292] | 0.128 [0.000, 0.501] | 0.268 [0.000, 0.967] | 0.114 [0.000, 0.364] |
| HUMAN partial_success | 0.001 [0.000, 0.007] | 0.010 [0.000, 0.121] | 0.015 [0.000, 0.169] | 0.022 [0.000, 0.181] | 0.033 [0.000, 0.254] | 0.024 [0.000, 0.144] |

## Checks

- Single-level recomputation (10,000 draws, c1 stream, fastbt) equals c1's matched session p_agree for all 9 arms: **EXACT**; regret mean max |diff| 6.5e-11.
- Frozen regret (c9, copied) cross-check: roboreward_4b/video c9 0.182156 vs recomputed 0.182156; all arms: same pick True, P(ref winner = pick) exact True, max |regret diff| 6.5e-11.
- Double bootstrap: c11's matched arms ['llmv_qwen35_9b/video', 'internvl3_8b/video', 'roboreward_8b/video', 'roboreward_4b/video'] reproduce c11's per-outer agreement: max |diff| 0.0 (**EXACT**).
- Session-index groups on the matched cohort: 1 (sizes [2498]); runtime 154 s.
