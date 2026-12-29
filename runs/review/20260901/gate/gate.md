# Gate — the paper's tables, recomputed

**Overall: PASS** — every recomputed value equals the published one to three decimals.

Table 1 of the paper (`experiments.tex`, `tab:headline`):

| arm | n | tau (recomputed) | 95% CI (recomputed) | top-1 (recomputed) | tau (paper) | 95% CI (paper) | top-1 (paper) | verdict |
|---|---|---|---|---|---|---|---|---|
| roboreward_4b/video | 2553 | +0.810 | [+0.238, +0.905] | pi0_fast_droid | +0.810 | [+0.238, +0.905] | pi0_fast_droid | MATCH |
| roboreward_4b/video#clean | 1839 | +0.714 | [+0.238, +0.905] | pi0_fast_droid | +0.714 | [+0.238, +0.905] | pi0_fast_droid | MATCH |
| roboreward_8b/video | 2553 | +0.714 | [+0.333, +0.905] | pi0_fast_droid | +0.714 | [+0.333, +0.905] | pi0_fast_droid | MATCH |
| roboreward_8b/video#clean | 1839 | +0.714 | [+0.238, +0.905] | pi0_fast_droid | +0.714 | [+0.238, +0.905] | pi0_fast_droid | MATCH |
| cosmos_reason2_8b/video | 2545 | +0.619 | [+0.238, +0.905] | paligemma_diffusion_droid | +0.619 | [+0.238, +0.905] | paligemma_diffusion_droid | MATCH |
| qwen25vl_7b/video | 2553 | +0.714 | [+0.333, +0.905] | paligemma_diffusion_droid | +0.714 | [+0.333, +0.905] | paligemma_diffusion_droid | MATCH |
| internvl3_8b/video | 2553 | +0.714 | [+0.238, +0.905] | paligemma_diffusion_droid | +0.714 | [+0.238, +0.905] | paligemma_diffusion_droid | MATCH |
| siglip2_b16/video | 2553 | -0.714 | [-0.905, -0.238] | paligemma_binning_droid | -0.714 | [-0.905, -0.238] | paligemma_binning_droid | MATCH |

Appendix rows (`tab:a3`, `tab:72b`), gated the same way:

| arm | n | tau (recomputed) | 95% CI (recomputed) | top-1 (recomputed) | tau (paper) | 95% CI (paper) | top-1 (paper) | verdict |
|---|---|---|---|---|---|---|---|---|
| internvl3_8b/shuffled | 2553 | +0.714 | [+0.238, +0.905] | paligemma_diffusion_droid | +0.714 | [+0.238, +0.905] | paligemma_diffusion_droid | MATCH |
| internvl3_8b/first_frame | 2553 | -0.524 | [-0.714, +0.429] | pi0_droid | -0.524 | [-0.714, +0.429] | pi0_droid | MATCH |
| siglip2_b16/shuffled | 2553 | -0.714 | [-0.905, -0.238] | paligemma_binning_droid | -0.714 | [-0.905, -0.238] | paligemma_binning_droid | MATCH |
| siglip2_b16/first_frame | 2553 | +0.524 | [-0.048, +0.810] | pi0_fast_droid | +0.524 | [-0.048, +0.810] | pi0_fast_droid | MATCH |
| qwen25vl_72b/video | 2553 | +0.714 | [+0.429, +0.905] | pi0_fast_droid | +0.714 | [+0.429, +0.905] | pi0_fast_droid | MATCH |

Method: one joint paired session bootstrap, 10,000 draws, seed 20260802, induced-preference Bradley–Terry, ties as half a win. Arms that share a paired-session index share the resample stream, which is what the campaign's per-arm runs produce as well (same seed, same n).

Kendall's tau is computed in closed form from the fitted log-strengths and checked against `scipy.stats.kendalltau` before use.
