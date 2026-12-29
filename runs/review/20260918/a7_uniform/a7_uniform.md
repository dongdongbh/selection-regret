# A7b: uniform-average ensemble (2026-09-18, post-review)

Best single judge: `roboreward_4b`. Human top-1 (point): `pi0_fast_droid`. Paired session bootstrap, 10000 draws, seed 20260802.

| scorer | tau | 95% CI | delta vs best (point) | 95% CI of delta | top-1 | P(top-1 differs from human) | verdict |
|---|---|---|---|---|---|---|---|
| uniform6 | +0.619 | [+0.238, +0.905] | -0.190 | [-0.286, +0.381] | paligemma_diffusion_droid | 0.756 | NULL |
| uniform5 | +0.714 | [+0.333, +0.905] | -0.095 | [-0.286, +0.381] | paligemma_diffusion_droid | 0.688 | NULL |
| roboreward_4b | +0.810 | [+0.238, +0.905] | +0.000 | [+0.000, +0.000] | pi0_fast_droid | 0.602 |  |
| roboreward_8b | +0.714 | [+0.333, +0.905] | -0.095 | [-0.286, +0.381] | pi0_fast_droid | 0.578 |  |
| cosmos_reason2_8b | +0.619 | [+0.238, +0.905] | -0.190 | [-0.381, +0.381] | paligemma_diffusion_droid | 0.767 |  |
| qwen25vl_7b | +0.714 | [+0.333, +0.905] | -0.095 | [-0.286, +0.476] | paligemma_diffusion_droid | 0.608 |  |
| internvl3_8b | +0.714 | [+0.238, +0.905] | -0.095 | [-0.381, +0.381] | paligemma_diffusion_droid | 0.795 |  |
| siglip2_b16 | -0.714 | [-0.905, -0.238] | -1.524 | [-1.619, -0.667] | paligemma_binning_droid | 1.000 |  |

`uniform5` drops SigLIP2 using its campaign sign: post hoc, labelled.
