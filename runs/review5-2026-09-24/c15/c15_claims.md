# c15: what each paper uses its correlation to claim

**Answer: only one of the nine papers (RoboWorld) clearly claims that its evaluator ranks policies in general.** Five papers do it in part: WorldEval, WorldGym, PolaRiS, SC3-Eval and dWorldEval use general wording, but their stated tests are about fixed candidates, tasks, or environments. **Three papers make no such claim: PiL-World, GigaWorld-1 and SimRealRecipe.** If we judge their coefficients as evidence for generalization across policies, we overstate what they say.

## How to read this

- **Categories.**
  - (a) **Fixed-candidate ordering**: the evaluator orders the specific policies or checkpoints tested.
  - (b) **Generalization across tasks, environments or scenes**.
  - (c) **Generalization across policies**: the evaluator ranks or predicts real performance of policies in general, including new ones.
  - (d) **Other**: stated per paper.
- **Verdict.** Does judging the paper's policy-level coefficients as evidence for (c) match the paper's own claim? The answer is yes, partly, or no.
- **Sources.** Quotes come from the cached arXiv text in our local copies (not released). Every cached version equals the latest arXiv version on 2026-09-24; I checked each on arxiv.org/abs. `verify_quotes.py` confirms that all 25 quotes appear verbatim, and it records each quote's first line in `c15_claims.json`.

## Table

| Paper | arXiv | Categories | Verdict | Key quote (location) |
|---|---|---|---|---|
| WorldEval | 2505.19017 v1 | a, b, d; c implicit | **partly** | "We observe a robust correlation in relative performance between generated videos and real-world conditions across all four policies evaluated." (Sec. 4.1) |
| WorldGym | 2506.00613 v3 | b, a, d; c implicit | **partly** | "We find that real-world task performance is strongly correlated with the task performance reported by the world model, achieving a Pearson correlation of r = 0.78." (Sec. 4.1) |
| PolaRiS | 2512.16881 v2 | a, b, d; c implicit | **partly** | "PolaRiS achieves strong real-to-sim correlation in unseen environments, accurately ranking real-world policy performance via simulation." (Fig. 6 caption) |
| SC3-Eval | 2606.18610 v3 | a, b, d; c as a stated goal only | **partly** | "preserving the ranking of policy checkpoints more accurately than every baseline regardless of evaluation mode or task split." (Sec. 4.2) |
| RoboWorld | 2607.01060 v4 | a, b, c, d | **yes** | "showing that world-model rollouts can approximate real-world policy rankings while substantially reducing evaluation cost." (Sec. 6, Conclusion) |
| dWorldEval | 2604.22152 v1 | a, b, d; c implicit | **partly** | "This alignment enables accurate policy ranking across diverse architectures, bringing scalable evaluation closer to practice." (Sec. 5, Conclusion) |
| PiL-World | 2606.05773 v1 | a, d | **no** | "This suggests that PiL-World can reflect relative policy performance" (Sec. 4.3); Limitations: "broader tasks, object configurations, and robot platforms are needed to better assess generalization." |
| GigaWorld-1 | 2607.02642 v1 | d only | **no** | "VLM-based evaluation closely follows human judgment trends and provides a reliable proxy for method-level WMES comparison." (Sec. 5.1, Finding 5) |
| SimRealRecipe | 2606.10366 v1 | d, a | **no** | "Therefore, the results should not be interpreted as a definitive ranking of existing simulators or policies." (Sec. 5) |

## Per paper

**WorldEval (partly).** The correlation covers "all four policies evaluated." The paper then generalizes in words: "WorldEval serves as a reliable proxy for real-world robot evaluation." Its only explicit generalization claim is about new environments and objects (appendix, r = 0.927), not new policies. **Caveat:** Policy2Vec feeds each evaluated policy's own latent actions to the video model. The paper says, "we use latent actions from the final policy checkpoint to fine-tune the video generation model." The evaluator is therefore partly tailored to each evaluated policy.

**WorldGym (partly).** The r = 0.78 pools 51 (task, policy) points from 17 tasks and 3 policies. The paper reads it as **task-level agreement**. Its ranking claims ("preserve relative policy rankings across different policy versions, sizes, and training checkpoints") rest on mean success rates and known orderings, not on the r. **Treating r = 0.78 as policy-level evidence goes beyond how the paper uses it.**

**PolaRiS (partly).** The explicit generalization is **across environments**: zero-shot evaluation in unseen simulated scenes. The paper calls the co-training "policy-agnostic" and pitches the tool "for cheaply and rapidly estimating VLA performance during research and development." Both imply use on new policies, but no held-out-policy test is claimed. The authors themselves hedge the RoboArena r = 0.98. Every evaluated policy is co-finetuned before evaluation.

**SC3-Eval (partly).** The results are framed as **checkpoint ranking**: MMRV is "most directly relevant to checkpoint selection". They are also framed as **one held-out task** (reverse table bussing). The abstract names "the evaluator must generalize to policies whose behaviors lie outside the training distribution" as a challenge. No result is presented as a test of that challenge, and all 7 points are pi0.5 checkpoints. The 0.929 pools 21 (checkpoint, criterion) points.

**RoboWorld (yes).** The paper states the result as general: "world-model rollouts can approximate real-world policy rankings." It frames the experiment as testing whether RoboWorld "can serve as a substitute for real-world evaluations of generalist robot policies." The world model is trained on DROID, not on the evaluated policies' rollouts. There is no held-out policy split; the 8 policies are all the open-source RoboArena policies.

**dWorldEval (partly).** The wording reaches toward (c): "accurate policy ranking across diverse architectures." RQ4 asks whether it can "accurately rank policies across different architectures and training stages". The evidence is pi0 checkpoints (the count is not stated) and three named architectures on RoboTwin. **Unclear, not asserted:** world-model training uses "1k failed rollouts from suboptimal policies". The paper does not say whether these overlap with the evaluated checkpoints.

**PiL-World (no).** The claim is "relative policy performance" across (task, checkpoint) settings of **one policy (pi0) on three tasks**. The Limitations section defers generalization. The world model is fine-tuned on target-task data from the same robot setup. The number of checkpoints behind r = 0.94 is never stated.

**GigaWorld-1 (no).** The audited Spearman 0.7574 measures **agreement between a VLM judge and human raters**. The raters score how faithfully world-model rollouts match the real outcome, over "5,000+ videos". The paper uses it to validate the judge for comparing world models. **It is not an evaluator-to-reality correlation over policies.**

**SimRealRecipe (no).** The coefficients serve to **compare simulators** and to test **post-training choices**. One example: "fine-tuning improves the average policy-ranking Spearman correlation from 0.700 to 0.875". The authors disclaim general conclusions: "Rather than claiming which simulator or policy is universally superior, we aim to study when simulation provides decision-relevant signals". Our small-n critique still applies, but to the claim they do make: which simulator is better, and whether post-training helps, with n = 5 policies.

## Where our framing overstates

1. **PiL-World.** It claims only agreement across checkpoints of one policy, and it says generalization is untested.
2. **GigaWorld-1.** The coefficient is VLM-vs-human agreement, not a policy-level evaluator-vs-reality correlation. It should not be judged as evidence about policies at all.
3. **SimRealRecipe.** It explicitly disclaims general rankings. Frame the critique as "n = 5 cannot separate simulators or show a post-training gain", not as "the paper overclaims generalization."
4. **WorldGym, milder.** Its r is task-level, and the paper reads it that way.
5. **PolaRiS and SC3-Eval, milder.** Their stated generalization is across environments or tasks, not across policies.

A fair, safe phrasing for the paper: **"Most papers report correlations over a fixed set of candidates. Several describe the result in general terms, such as 'reliable proxy', but only RoboWorld states it as a property of policy ranking in general."**

## Problem found in our own table

**c5 row 82 (GigaWorld-1) mislabels the unit as "metric submission".** Table 1 in the paper covers "5,000+ videos", with VLM scores compared against human scores. The metric-submission analysis is a different one: Sec. 5.1, Figure 4, one Pearson correlation per submitted metric. The paper does not say whether the Spearman is computed per video or per world model. Fix the label, or drop the row from the policy audit, as the row's own note already suggests ("OUT OF SCOPE").
