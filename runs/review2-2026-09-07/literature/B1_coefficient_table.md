# B1 — coefficient-level extraction table

One row per coefficient the paper reanalyses. 82 rows, matching the locked audit set. Each row gives the paper, its arXiv id and the source location (table, figure or section); the full machine-readable table with all columns is `B1_coefficient_table.csv`.

**Coefficient types.** **A** ordinary r on n policies; **B** AVERAGE of k correlations, not a correlation; **C** POOLED r over n x k dependent points; **D** correlation whose unit is not a policy; **E** n never stated.

## WorldEval (arXiv:2505.19017)

**What the source prints as raw data:** nothing: the 4 (real, predicted) pairs exist only as unlabelled points in the Figure 4 scatter

| # | coefficient | where | type | printed | paper's interval (n) | valid method | corrected interval or label |
|---|---|---|---|---|---|---|---|
| 1 | WorldEval vs real, Place Cup | Table 1 (Pearson r row, WorldEval) | A | +0.958 | [-0.039, +0.999] (width 1.038) (n=4) | Fisher-z at n=4 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.039, +0.999] (width 1.038) |
| 2 | WorldEval vs real, Strike Block | Table 1 | A | +0.887 | [-0.502, +0.998] (width 1.500) (n=4) | Fisher-z at n=4 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.502, +0.998] (width 1.500) |
| 3 | WorldEval vs real, Handover Block | Table 1 | A | +0.98 | [+0.325, +1.000] (width 0.674) (n=4) | Fisher-z at n=4 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [+0.325, +1.000] (width 0.674) |
| 4 | WorldEval vs real, task average (HEADLINE) | Table 1, Avg. column | B | +0.942 | [-0.202, +0.999] (width 1.200) (n=4) | none: an average of k correlations has no single-n interval. The valid objects are the k per-task intervals, listed on their own rows. | SENSITIVITY APPROXIMATION ONLY mean of 3 per-task Pearson r |
| 5 | Real-to-Sim baseline, Place Cup | Table 1 | A | +0.328 | [-0.925, +0.980] (width 1.905) (n=4) | Fisher-z at n=4 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.925, +0.980] (width 1.905) |
| 6 | Real-to-Sim baseline, Strike Block | Table 1 | A | +0.442 | [-0.902, +0.985] (width 1.887) (n=4) | Fisher-z at n=4 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.902, +0.985] (width 1.887) |
| 7 | Real-to-Sim baseline, Handover Block | Table 1 | A | +0.465 | [-0.897, +0.986] (width 1.883) (n=4) | Fisher-z at n=4 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.897, +0.986] (width 1.883) |
| 8 | Real-to-Sim baseline, task average | Table 1, Avg. column | B | +0.411 | [-0.909, +0.984] (width 1.893) (n=4) | none: an average of k correlations has no single-n interval. The valid objects are the k per-task intervals, listed on their own rows. | SENSITIVITY APPROXIMATION ONLY mean of 3 per-task Pearson r |
| 9 | Policy2Vec encoding (ours) | Table 2, 'across five tasks' | D | +0.939 | [+0.331, +0.996] (width 0.665) (n=5) | Fisher-z at n=5 independent units of type 'task', SE = 1/sqrt(n-3), valid under bivariate normality. The unit here is NOT a policy, so this interval does not speak to the policy-ranking claim. | [+0.331, +0.996] (width 0.665) |
| 10 | VQVAE encoding | Table 2 | D | -0.862 | [-0.991, +0.085] (width 1.075) (n=5) | Fisher-z at n=5 independent units of type 'task', SE = 1/sqrt(n-3), valid under bivariate normality. The unit here is NOT a policy, so this interval does not speak to the policy-ranking claim. | [-0.991, +0.085] (width 1.075) |
| 11 | One-hot encoding | Table 2 | D | -0.333 | [-0.939, +0.778] (width 1.717) (n=5) | Fisher-z at n=5 independent units of type 'task', SE = 1/sqrt(n-3), valid under bivariate normality. The unit here is NOT a policy, so this interval does not speak to the policy-ranking claim. | [-0.939, +0.778] (width 1.717) |

## SC3-Eval (arXiv:2606.18610)

**What the source prints as raw data:** the REAL side only: Table 3 prints all 21 real-world success rates; the world-model side is only in the Figure 4 scatter

| # | coefficient | where | type | printed | paper's interval (n) | valid method | corrected interval or label |
|---|---|---|---|---|---|---|---|
| 12 | SC3-Eval closed-loop (HEADLINE 0.929) | Abstract + Table 2 'Full model' | C | +0.929 | [+0.586, +0.990] (width 0.404) (n=7) | Fisher-z at the 7 independent checkpoints behind this cell | [+0.586, +0.990] (width 0.404) |
| 13 | SC3-Eval InD offline | Table 1 | C | +0.959 | [+0.741, +0.994] (width 0.253) (n=7) | Fisher-z at the 4 independent checkpoints behind this cell | [-0.027, +0.999] (width 1.026) |
| 14 | SC3-Eval InD online | Table 1 | C | +0.984 | [+0.892, +0.998] (width 0.106) (n=7) | Fisher-z at the 4 independent checkpoints behind this cell | [+0.422, +1.000] (width 0.578) |
| 15 | SC3-Eval OOD offline | Table 1 | C | +0.962 | [+0.758, +0.995] (width 0.236) (n=7) | Fisher-z at the 3 independent checkpoints of this split | UNDEFINED (n<4): the split has 3 checkpoints |
| 16 | SC3-Eval OOD online | Table 1 | C | +0.87 | [+0.339, +0.981] (width 0.641) (n=7) | Fisher-z at the 3 independent checkpoints of this split | UNDEFINED (n<4): the split has 3 checkpoints |
| 17 | Ctrl-World baseline InD offline | Table 1 | C | +0.878 | [+0.369, +0.982] (width 0.613) (n=7) | Fisher-z at the 4 independent checkpoints behind this cell | [-0.532, +0.997] (width 1.529) |
| 18 | Ctrl-World baseline InD online | Table 1 | C | +0.871 | [+0.343, +0.981] (width 0.638) (n=7) | Fisher-z at the 4 independent checkpoints behind this cell | [-0.553, +0.997] (width 1.550) |
| 19 | Ctrl-World baseline OOD offline | Table 1 | C | +0.821 | [+0.178, +0.973] (width 0.795) (n=7) | Fisher-z at the 3 independent checkpoints of this split | UNDEFINED (n<4): the split has 3 checkpoints |
| 20 | Ctrl-World baseline OOD online | Table 1 | C | +0.832 | [+0.211, +0.974] (width 0.763) (n=7) | Fisher-z at the 3 independent checkpoints of this split | UNDEFINED (n<4): the split has 3 checkpoints |
| 21 | IRASim baseline InD offline | Table 1 | C | +0.773 | [+0.048, +0.965] (width 0.917) (n=7) | Fisher-z at the 4 independent checkpoints behind this cell | [-0.732, +0.995] (width 1.727) |
| 22 | IRASim baseline InD online | Table 1 | C | +0.73 | [-0.051, +0.957] (width 1.008) (n=7) | Fisher-z at the 4 independent checkpoints behind this cell | [-0.774, +0.994] (width 1.768) |
| 23 | IRASim baseline OOD offline | Table 1 | C | +0.7 | [-0.112, +0.951] (width 1.064) (n=7) | Fisher-z at the 3 independent checkpoints of this split | UNDEFINED (n<4): the split has 3 checkpoints |
| 24 | IRASim baseline OOD online | Table 1 | C | +0.663 | [-0.180, +0.944] (width 1.124) (n=7) | Fisher-z at the 3 independent checkpoints of this split | UNDEFINED (n<4): the split has 3 checkpoints |
| 25 | Cosmos-Predict 2.5 InD offline | Table 1 | C | +0.807 | [+0.138, +0.970] (width 0.833) (n=7) | Fisher-z at the 4 independent checkpoints behind this cell | [-0.687, +0.996] (width 1.682) |
| 26 | Cosmos-Predict 2.5 InD online | Table 1 | C | +0.897 | [+0.444, +0.985] (width 0.541) (n=7) | Fisher-z at the 4 independent checkpoints behind this cell | [-0.465, +0.998] (width 1.463) |
| 27 | Cosmos-Predict 2.5 OOD offline | Table 1 | C | +0.808 | [+0.140, +0.971] (width 0.830) (n=7) | Fisher-z at the 3 independent checkpoints of this split | UNDEFINED (n<4): the split has 3 checkpoints |
| 28 | Cosmos-Predict 2.5 OOD online | Table 1 | C | +0.871 | [+0.343, +0.981] (width 0.638) (n=7) | Fisher-z at the 3 independent checkpoints of this split | UNDEFINED (n<4): the split has 3 checkpoints |
| 29 | ablation w/o inverse dynamics | Table 2 | C | +0.842 | [+0.243, +0.976] (width 0.733) (n=7) | Fisher-z at the 7 independent checkpoints behind this cell | [+0.243, +0.976] (width 0.733) |
| 30 | ablation w/o cross-view inpainting | Table 2 | C | +0.802 | [+0.124, +0.970] (width 0.846) (n=7) | Fisher-z at the 7 independent checkpoints behind this cell | [+0.124, +0.970] (width 0.846) |
| 31 | ablation w/o early termination | Table 2 | C | +0.871 | [+0.343, +0.981] (width 0.638) (n=7) | Fisher-z at the 7 independent checkpoints behind this cell | [+0.343, +0.981] (width 0.638) |
| 32 | ablation w/o horizon decoupling | Table 2 | C | +0.807 | [+0.138, +0.970] (width 0.833) (n=7) | Fisher-z at the 7 independent checkpoints behind this cell | [+0.138, +0.970] (width 0.833) |

## RoboWorld (arXiv:2607.01060)

**What the source prints as raw data:** nothing: no per-policy score table exists; the 8 pairs are unlabelled points in Figures 5a/9/10. Four p-values are printed

| # | coefficient | where | type | printed | paper's interval (n) | valid method | corrected interval or label |
|---|---|---|---|---|---|---|---|
| 33 | RoboWorld vs RoboArena (HEADLINE 0.989) | Abstract, Sec. 5, Figure 5a | A | +0.989 | [+0.938, +0.998] (width 0.060) (n=8) | Fisher-z at n=8 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [+0.938, +0.998] (width 0.060) |
| 34 | RoboWorld vs RoboArena rank (HEADLINE 0.970) | Abstract, Figure 5a, Table 7 | A | +0.97 | [+0.822, +0.995] (width 0.173) (n=8) | Fisher-z at n=8 independent policies, Bonett-Wright SE, valid under bivariate normality. | [+0.822, +0.995] (width 0.173) |
| 35 | RoboWorld score, Gemini-2.5-Flash judge | App., Figure 9 (p<0.001) | A | +0.944 | [+0.715, +0.990] (width 0.275) (n=8) | Fisher-z at n=8 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [+0.715, +0.990] (width 0.275) |
| 36 | RoboWorld success rate, GPT-4o judge | App., Figure 10 (p=0.002) | A | +0.901 | [+0.538, +0.982] (width 0.444) (n=8) | Fisher-z at n=8 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [+0.538, +0.982] (width 0.444) |
| 37 | RoboWorld success rate, Gemini-2.5-Flash judge | App., Figure 10 (p=0.004) | A | +0.876 | [+0.448, +0.977] (width 0.530) (n=8) | Fisher-z at n=8 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [+0.448, +0.977] (width 0.530) |
| 38 | ablation w/ wrist-view success judgments | Table 7 | A | +0.862 | [+0.356, +0.977] (width 0.621) (n=8) | Fisher-z at n=8 independent policies, Bonett-Wright SE, valid under bivariate normality. | [+0.356, +0.977] (width 0.621) |
| 39 | ablation success-rate baseline | Table 7 | A | +0.922 | [+0.587, +0.987] (width 0.400) (n=8) | Fisher-z at n=8 independent policies, Bonett-Wright SE, valid under bivariate normality. | [+0.587, +0.987] (width 0.400) |

## PolaRiS (arXiv:2512.16881)

**What the source prints as raw data:** nothing: the paper has no numeric results table at all; every result is a figure

| # | coefficient | where | type | printed | paper's interval (n) | valid method | corrected interval or label |
|---|---|---|---|---|---|---|---|
| 40 | PolaRiS real-to-sim, average over environments (HEADLINE 0.9) | Abstract, Sec. 5.2, Figure 6 | B | +0.9 | [+0.086, +0.993] (width 0.907) (n=5) | none: an average of k correlations has no single-n interval. The valid objects are the k per-task intervals, listed on their own rows. | SENSITIVITY APPROXIMATION ONLY mean of 6 per-environment Pearson r |
| 41 | PolaRiS vs RoboArena scores (HEADLINE 0.98) | Abstract, Figure 8 | A | +0.98 | [+0.722, +0.999] (width 0.277) (n=5) | Fisher-z at n=4 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [+0.325, +1.000] (width 0.674) |

## WorldGym (arXiv:2506.00613)

**What the source prints as raw data:** EVERYTHING: Table 5 prints all 51 (real, WorldGym) success pairs, 17 tasks x 3 policies

| # | coefficient | where | type | printed | paper's interval (n) | valid method | corrected interval or label |
|---|---|---|---|---|---|---|---|
| 42 | WorldGym vs real per-task success (HEADLINE 0.78) | Figure 4a (r=0.78, p<0.001); points are (task,policy) pairs for 3 policies: RT-1-X, Octo, OpenVLA | C | +0.78 | UNDEFINED (n<4) (n=3) | cluster bootstrap over the 17 published tasks, 10,000 draws, seed 20260802, on the 51 printed pairs | r = 0.7848 recomputed; [+0.681, +0.870] over task clusters. For the POLICY-ranking claim n = 3 and nothing can be said. |

## PiL-World (arXiv:2606.05773)

**What the source prints as raw data:** 3 of an unknown number of points: Table 1 gives real and imagined success for 3 tasks at the 40k checkpoint only

| # | coefficient | where | type | printed | paper's interval (n) | valid method | corrected interval or label |
|---|---|---|---|---|---|---|---|
| 43 | PiL-World real vs imagined success (HEADLINE 0.94) | Sec. 4.3, Figure 3: 'Pearson correlation of 0.94 ... across task-checkpoint settings' | E | +0.94 | UNDEFINED (n<4) (n=) | none: n is never stated in the source | CANNOT BE RECONSTRUCTED |

## SimRealRecipe (arXiv:2606.10366)

**What the source prints as raw data:** the RANKS: Table 1 prints the full 5-policy ordering for every cell and for the real world, so every Spearman rho is recomputable. Success rates are printed nowhere, so no Pearson r is

| # | coefficient | where | type | printed | paper's interval (n) | valid method | corrected interval or label |
|---|---|---|---|---|---|---|---|
| 44 | VLA-Arena Vision (Spearman rho) | Table 2 | A | +0 | [-0.899, +0.899] (width 1.799) (n=5) | exact permutation test over all 5! = 120 orderings, from the ranks printed in Table 1 | rho verified exactly; exact p in b1_recompute.json; rho can only take multiples of 0.05 at n=5 |
| 45 | VLA-Arena Vision (Pearson r) | Table 2 | A | +0.241 | [-0.814, +0.926] (width 1.741) (n=5) | Fisher-z at n=5 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.814, +0.926] (width 1.741) |
| 46 | VLA-Arena Layout (Spearman rho) | Table 2 | A | +0.8 | [-0.354, +0.988] (width 1.343) (n=5) | exact permutation test over all 5! = 120 orderings, from the ranks printed in Table 1 | rho verified exactly; exact p in b1_recompute.json; rho can only take multiples of 0.05 at n=5 |
| 47 | VLA-Arena Layout (Pearson r) | Table 2 | A | +0.858 | [-0.100, +0.990] (width 1.090) (n=5) | Fisher-z at n=5 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.100, +0.990] (width 1.090) |
| 48 | VLA-Arena Language (Spearman rho) | Table 2 | A | +1 | DEGENERATE (|r|=1) (n=5) | exact permutation test over all 5! = 120 orderings, from the ranks printed in Table 1 | rho verified exactly; exact p in b1_recompute.json; rho can only take multiples of 0.05 at n=5 |
| 49 | VLA-Arena Language (Pearson r) | Table 2 | A | +0.987 | [+0.811, +0.999] (width 0.189) (n=5) | Fisher-z at n=5 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [+0.811, +0.999] (width 0.189) |
| 50 | VLA-Arena Behavior (Spearman rho) | Table 2 | A | +0.5 | [-0.726, +0.965] (width 1.691) (n=5) | exact permutation test over all 5! = 120 orderings, from the ranks printed in Table 1 | rho verified exactly; exact p in b1_recompute.json; rho can only take multiples of 0.05 at n=5 |
| 51 | VLA-Arena Behavior (Pearson r) | Table 2 | A | +0.814 | [-0.242, +0.987] (width 1.229) (n=5) | Fisher-z at n=5 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.242, +0.987] (width 1.229) |
| 52 | VLA-Arena Avg (Spearman rho) | Table 2 | B | +0.575 | [-0.672, +0.972] (width 1.644) (n=5) | none: an average of k correlations has no single-n interval. The valid objects are the k per-task intervals, listed on their own rows. | SENSITIVITY APPROXIMATION ONLY mean of the per-dimension correlations in the same column |
| 53 | VLA-Arena Avg (Pearson r) | Table 2 | B | +0.725 | [-0.436, +0.980] (width 1.417) (n=5) | none: an average of k correlations has no single-n interval. The valid objects are the k per-task intervals, listed on their own rows. | SENSITIVITY APPROXIMATION ONLY mean of the per-dimension correlations in the same column |
| 54 | SIMPLER Vision (Spearman rho) | Table 2 | A | +0.7 | [-0.538, +0.981] (width 1.520) (n=5) | exact permutation test over all 5! = 120 orderings, from the ranks printed in Table 1 | rho verified exactly; exact p in b1_recompute.json; rho can only take multiples of 0.05 at n=5 |
| 55 | SIMPLER Vision (Pearson r) | Table 2 | A | +0.701 | [-0.475, +0.978] (width 1.453) (n=5) | Fisher-z at n=5 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.475, +0.978] (width 1.453) |
| 56 | SIMPLER Layout (Spearman rho) | Table 2 | A | +0.3 | [-0.821, +0.945] (width 1.765) (n=5) | exact permutation test over all 5! = 120 orderings, from the ranks printed in Table 1 | rho verified exactly; exact p in b1_recompute.json; rho can only take multiples of 0.05 at n=5 |
| 57 | SIMPLER Layout (Pearson r) | Table 2 | A | +0.42 | [-0.734, +0.950] (width 1.685) (n=5) | Fisher-z at n=5 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.734, +0.950] (width 1.685) |
| 58 | SIMPLER Language (Spearman rho) | Table 2 | A | +0.2 | [-0.853, +0.932] (width 1.785) (n=5) | exact permutation test over all 5! = 120 orderings, from the ranks printed in Table 1 | rho verified exactly; exact p in b1_recompute.json; rho can only take multiples of 0.05 at n=5 |
| 59 | SIMPLER Language (Pearson r) | Table 2 | A | +0.086 | [-0.862, +0.900] (width 1.762) (n=5) | Fisher-z at n=5 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.862, +0.900] (width 1.762) |
| 60 | SIMPLER Avg (Spearman rho) | Table 2 | B | +0.4 | [-0.780, +0.956] (width 1.736) (n=5) | none: an average of k correlations has no single-n interval. The valid objects are the k per-task intervals, listed on their own rows. | SENSITIVITY APPROXIMATION ONLY mean of the per-dimension correlations in the same column |
| 61 | SIMPLER Avg (Pearson r) | Table 2 | B | +0.402 | [-0.744, +0.948] (width 1.692) (n=5) | none: an average of k correlations has no single-n interval. The valid objects are the k per-task intervals, listed on their own rows. | SENSITIVITY APPROXIMATION ONLY mean of the per-dimension correlations in the same column |
| 62 | REALM Vision (Spearman rho) | Table 2 | A | +0.6 | [-0.650, +0.974] (width 1.624) (n=5) | exact permutation test over all 5! = 120 orderings, from the ranks printed in Table 1 | rho verified exactly; exact p in b1_recompute.json; rho can only take multiples of 0.05 at n=5 |
| 63 | REALM Vision (Pearson r) | Table 2 | A | +0.672 | [-0.516, +0.976] (width 1.492) (n=5) | Fisher-z at n=5 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.516, +0.976] (width 1.492) |
| 64 | REALM Layout (Spearman rho) | Table 2 | A | +0.9 | [+0.003, +0.994] (width 0.991) (n=5) | exact permutation test over all 5! = 120 orderings, from the ranks printed in Table 1 | rho verified exactly; exact p in b1_recompute.json; rho can only take multiples of 0.05 at n=5 |
| 65 | REALM Layout (Pearson r) | Table 2 | A | +0.865 | [-0.073, +0.991] (width 1.064) (n=5) | Fisher-z at n=5 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.073, +0.991] (width 1.064) |
| 66 | REALM Language (Spearman rho) | Table 2 | A | +0.6 | [-0.650, +0.974] (width 1.624) (n=5) | exact permutation test over all 5! = 120 orderings, from the ranks printed in Table 1 | rho verified exactly; exact p in b1_recompute.json; rho can only take multiples of 0.05 at n=5 |
| 67 | REALM Language (Pearson r) | Table 2 | A | +0.722 | [-0.442, +0.980] (width 1.422) (n=5) | Fisher-z at n=5 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.442, +0.980] (width 1.422) |
| 68 | REALM Behavior (Spearman rho) | Table 2 | A | +0.7 | [-0.538, +0.981] (width 1.520) (n=5) | exact permutation test over all 5! = 120 orderings, from the ranks printed in Table 1 | rho verified exactly; exact p in b1_recompute.json; rho can only take multiples of 0.05 at n=5 |
| 69 | REALM Behavior (Pearson r) | Table 2 | A | +0.882 | [-0.001, +0.992] (width 0.993) (n=5) | Fisher-z at n=5 independent policies, SE = 1/sqrt(n-3), valid under bivariate normality. | [-0.001, +0.992] (width 0.993) |
| 70 | REALM Avg (Spearman rho) | Table 2 | B | +0.7 | [-0.538, +0.981] (width 1.520) (n=5) | none: an average of k correlations has no single-n interval. The valid objects are the k per-task intervals, listed on their own rows. | SENSITIVITY APPROXIMATION ONLY mean of the per-dimension correlations in the same column |
| 71 | REALM Avg (Pearson r) | Table 2 | B | +0.785 | [-0.316, +0.985] (width 1.301) (n=5) | none: an average of k correlations has no single-n interval. The valid objects are the k per-task intervals, listed on their own rows. | SENSITIVITY APPROXIMATION ONLY mean of the per-dimension correlations in the same column |
| 72 | policy-ranking rho BEFORE post-training (HEADLINE 0.700) | Obs. 3, l.464-465 | B | +0.7 | [-0.538, +0.981] (width 1.520) (n=5) | none: an average of k correlations has no single-n interval. The valid objects are the k per-task intervals, listed on their own rows. | SENSITIVITY APPROXIMATION ONLY equals REALM Avg. rho, a mean of 4 per-dimension Spearman rho |
| 73 | policy-ranking rho AFTER post-training (HEADLINE 0.875) | Obs. 3, l.464-465 | B | +0.875 | [-0.115, +0.993] (width 1.107) (n=5) | none: an average of k correlations has no single-n interval. The valid objects are the k per-task intervals, listed on their own rows. | SENSITIVITY APPROXIMATION ONLY mean of 4 per-dimension Spearman rho after fine-tuning |
| 74 | sensitivity rho before post-training | Obs. 3, l.468 | E | +0.924 | [+0.146, +0.996] (width 0.850) (n=5) | none: n is never stated in the source | CANNOT BE RECONSTRUCTED |
| 75 | sensitivity rho after post-training | Obs. 3, l.468 | E | +0.955 | [+0.394, +0.998] (width 0.603) (n=5) | none: n is never stated in the source | CANNOT BE RECONSTRUCTED |
| 76 | sensitivity r before post-training | Obs. 3, l.469 | E | +0.875 | [-0.032, +0.992] (width 1.024) (n=5) | none: n is never stated in the source | CANNOT BE RECONSTRUCTED |
| 77 | sensitivity r after post-training | Obs. 3, l.469 | E | +0.97 | [+0.608, +0.998] (width 0.390) (n=5) | none: n is never stated in the source | CANNOT BE RECONSTRUCTED |

## dWorldEval (arXiv:2604.22152)

**What the source prints as raw data:** nothing: every correlation lives in a Figure 7 scatter; no table in the paper contains a success rate

| # | coefficient | where | type | printed | paper's interval (n) | valid method | corrected interval or label |
|---|---|---|---|---|---|---|---|
| 78 | dWorldEval RoboTwin, heterogeneous policies | Sec. 4.2, Fig. 7(c) | A | +0.927 | UNDEFINED (n<4) (n=3) | Fisher-z at n=3 | UNDEFINED (n<4) |
| 79 | dWorldEval LIBERO multi-view | Sec. 4.2, Fig. 7(b) | E | +0.91 | UNDEFINED (n<4) (n=) | none: n is never stated in the source | CANNOT BE RECONSTRUCTED |
| 80 | dWorldEval real-world tasks | Sec. 4.2, Fig. 7(d) | E | +0.918 | UNDEFINED (n<4) (n=) | none: n is never stated in the source | CANNOT BE RECONSTRUCTED |
| 81 | dWorldEval w/o-history ablation, multi-view | Sec. 4.2 | E | +0.786 | UNDEFINED (n<4) (n=) | none: n is never stated in the source | CANNOT BE RECONSTRUCTED |

## GigaWorld-1 (arXiv:2607.02642)

**What the source prints as raw data:** Gen-Real success-rate DIFFERENCES only (Figure 17), never the absolute pairs

| # | coefficient | where | type | printed | paper's interval (n) | valid method | corrected interval or label |
|---|---|---|---|---|---|---|---|
| 82 | submitted metric vs human score | Sec. on WMES; Spearman 0.7574, Kendall tau_b also reported; 95% bootstrap CIs (10,000 iters) ARE reported for the metric-level Pearson correlations | D | +0.7574 | UNDEFINED (n<4) (n=) | not applicable: this is a VLM-vs-human agreement over 5,000+ videos, a different estimand from a policy-ranking correlation | OUT OF SCOPE — should not sit in a policy-ranking audit |

## Type counts

| type | meaning | coefficients |
|---|---|---|
| A | ordinary r on n policies | 37 |
| B | AVERAGE of k correlations, not a correlation | 11 |
| C | POOLED r over n x k dependent points | 22 |
| D | correlation whose unit is not a policy | 4 |
| E | n never stated | 8 |
