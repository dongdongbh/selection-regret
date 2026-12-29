# B2 — the numerical-sensitivity perturbation model

This is the model the code implements, written as equations. The code is
`robojudge/scripts/review_a2.py` from the 2026-09-01 round; its output of record
is `runs/review/20260901/a2/a2.md`. Nothing here is a plan. Every equation is
what the script does.

The model answers one question: **what would this judge's leaderboard have been
if the other, equally valid configuration had run?** It is not a model of random
noise, and the section on assumptions says where that matters.

## Notation

| Symbol | Meaning |
|---|---|
| $e = 1 \dots E$ | episodes, $E = 5{,}106$ (2,553 sessions, two policy slots each) |
| $i = 1 \dots M$ | sessions, $M = 2{,}553$; session $i$ has slots $a_i$ and $b_i$ |
| $\mathcal{S}$ | the score space $\{1,2,3,4,5,\varnothing\}$; $\varnothing$ means the reply did not parse |
| $x_e$ | the recorded full-set score of episode $e$ for this judge |
| $\mathcal{K}$ | the paired shard: the 64 episodes scored under both configurations |
| $c_0, c_1$ | the two numerically equivalent configurations of one axis |
| $R$ | replicates, $R = 10{,}000$, seed 20260802 |

Discretising a score:

$$
\sigma(x) = \begin{cases}
\operatorname{round}(x) & 1 \le \operatorname{round}(x) \le 5\\
\varnothing & \text{otherwise, or } x \text{ missing}
\end{cases}
$$

**$\varnothing$ is a state, not a gap.** An episode can move into it and out of
it, and both moves reach the leaderboard.

## Step 1 — measure the perturbation on the paired shard

Count every old-to-new transition on the 64 episodes that ran under both
configurations:

$$
N_{s,s'} = \bigl|\{\, e \in \mathcal{K} \;:\; \sigma(x^{c_0}_e) = s,\ \sigma(x^{c_1}_e) = s' \,\}\bigr|,
\qquad s, s' \in \mathcal{S}
$$

Row-normalise into a transition matrix:

$$
P_{s,\cdot} =
\begin{cases}
N_{s,\cdot} \big/ \sum_{s'} N_{s,s'} & \text{if } \sum_{s'} N_{s,s'} > 0\\[4pt]
\delta_s & \text{if } \sum_{s'} N_{s,s'} = 0
\end{cases}
$$

The second line is the rule for an old score the shard never showed: the model
leaves it alone rather than inventing a distribution for it.

The measured change probability, the number the paper used to quote as an
episode-churn percentage, is

$$
\Pr(\text{score changes}) = 1 - \frac{\operatorname{tr} N}{\sum_{s,s'} N_{s,s'}} .
$$

For Cosmos-Reason2 on the torch 2.11 versus 2.9.1 axis this is **32.8%**.

### The continuous case

SigLIP2's score is a cosine similarity, so $\sigma$ does not apply. The model
uses the empirical set of measured differences

$$
\mathcal{D} = \{\, x^{c_1}_e - x^{c_0}_e \;:\; e \in \mathcal{K} \,\}.
$$

Here a change flag is meaningless and the magnitude is the statistic:
$\max_{d \in \mathcal{D}} |d| = 2.48 \times 10^{-8}$.

## Step 2 — propagate to every episode

For each replicate $r = 1 \dots R$, independently for every episode:

$$
X^{(r)}_e \sim \mathrm{Categorical}\bigl(P_{\sigma(x_e), \cdot}\bigr)
\qquad\text{(discrete judges)}
$$

$$
X^{(r)}_e = x_e + d^{(r)}_e, \quad d^{(r)}_e \sim \mathrm{Uniform}(\mathcal{D})
\ \text{with replacement}
\qquad\text{(continuous judges)}
$$

## Step 3 — induce preferences, exactly as the campaign does

$$
p^{(r)}_i =
\begin{cases}
\operatorname{sign}\bigl(X^{(r)}_{a_i} - X^{(r)}_{b_i}\bigr)
  & X^{(r)}_{a_i} \ne \varnothing \ \text{and}\ X^{(r)}_{b_i} \ne \varnothing\\[4pt]
\text{undefined, session dropped} & \text{otherwise}
\end{cases}
$$

A tie is $p^{(r)}_i = 0$.

## Step 4 — refit Bradley–Terry

Let $u(i), v(i)$ be the policies in session $i$. Accumulate a win matrix over
the sessions that survived:

$$
w^{(r)}_i = \begin{cases} 1 & p^{(r)}_i = +1\\ 0.5 & p^{(r)}_i = 0\\ 0 & p^{(r)}_i = -1\end{cases}
\qquad
W^{(r)}_{uv} = \sum_{i:\, u(i)=u,\, v(i)=v} w^{(r)}_i \;+\; \sum_{i:\, u(i)=v,\, v(i)=u} \bigl(1 - w^{(r)}_i\bigr)
$$

$$
\theta^{(r)} = \arg\max_{\theta} \sum_{u \ne v} W^{(r)}_{uv}\,
\log \frac{e^{\theta_u}}{e^{\theta_u} + e^{\theta_v}} \;-\; \lambda \lVert \theta \rVert^2,
\qquad \lambda = 10^{-6}
$$

The ridge $\lambda$ is numerical only; it breaks the scale degeneracy and does
not shrink the fit at this data size.

## Step 5 — the reported statistics

With $\theta^{\text{H}}$ the frozen human ranking's log-strengths and $K = 21$
policy pairs:

$$
\tau^{(r)} = \frac{1}{K}\sum_{u<v}
\operatorname{sign}\bigl(\theta^{\text{H}}_u - \theta^{\text{H}}_v\bigr)\,
\operatorname{sign}\bigl(\theta^{(r)}_u - \theta^{(r)}_v\bigr),
\qquad
\Delta\tau^{(r)} = \tau^{(r)} - \tau^{\text{obs}}
$$

$$
\Pr(\text{top-1 changes}) = \frac{1}{R}\sum_{r}
\mathbb{1}\Bigl[\arg\max_u \theta^{(r)}_u \ne \arg\max_u \theta^{\text{obs}}_u\Bigr]
$$

$$
\text{flip}^{(r)} = \frac{\bigl|\{\, i : p^{(r)}_i \ne p^{\text{obs}}_i \,\}\bigr|}
{\bigl|\{\, i : p^{(r)}_i,\, p^{\text{obs}}_i \text{ both defined} \,\}\bigr|}
$$

Intervals are the 2.5th and 97.5th percentiles over the $R$ replicates.

For Cosmos-Reason2 on the torch axis: $\Pr(\text{top-1 changes}) = 0.436$,
median $\Delta\tau = +0.095$ with interval $[-0.190, +0.381]$, session winner
flip rate $0.153\ [0.140, 0.166]$.

## Assumptions, and whether the data support each one

| # | Assumption | Do the data support it? | Direction of the error |
|---|---|---|---|
| 1 | **Episodes perturb independently.** $X^{(r)}_e$ are drawn independently given their old states. | **No.** The two configurations differ by a shared kernel and library change. A change that flips one episode is likely to flip similar episodes together. | Understates the variance. The interval is a floor. |
| 2 | **The transition matrix depends only on the old score**, not on the policy, task, video length, or session. | **Untested.** 64 episodes cannot test it. | Unknown. If perturbation probability tracks policy, the true $\Delta\tau$ is larger, because a systematic shift moves a ranking more than independent noise does. |
| 3 | **The 64-episode shard represents the 5,106.** | **Partly.** The shard comes from the same episode index but was not stratified by policy. | Unknown. This is why the measured full-set reruns are reported beside the propagated estimate, not instead of it. |
| 4 | **The transition matrix is known, not estimated.** $P$ enters as a fixed quantity. | **No.** $P$ is estimated from at most 64 observations, and a row conditioned on a rare old score rests on a handful of counts. | Understates the variance. Estimation uncertainty in $P$ is **not** propagated. |
| 5 | **An old score the shard never showed is a fixed point** ($P_{s,\cdot} = \delta_s$). | **No**, adopted as a conservative default. It invents nothing, but it also forbids any movement out of that state. | Understates the variance. The A2a table names the unseen states per axis. |
| 6 | **The perturbation is applied around the recorded full-set scores**, using a matrix measured on a different 64-episode run. | **Yes, by design.** This is what the counterfactual means. | None, but it makes the model **directional**: a median $\Delta\tau$ away from zero is a real level shift between configurations, not a bug. Cosmos's mean score moves 2.647 to 2.808. Read the interval, not the sign of the median. |
| 7 | **A session is dropped when either episode lands in $\varnothing$.** | **Yes.** This is the campaign's own induced-preference rule, applied identically. | None. |
| 8 | **The human reference is fixed.** $\theta^{\text{H}}$ is the frozen point estimate and is not resampled inside this loop. | **Yes, as stated**, but it bounds the meaning. | The $\Delta\tau$ interval is judge-side uncertainty **only**. It is not the total uncertainty on $\tau$; that lives in the paired session bootstrap, which is a separate analysis. |
| 9 | **Continuous case: deltas are additive and i.i.d.** | **No** (same shared-kernel argument), but **immaterial**: $\max\lvert d\rvert = 2.5\times10^{-8}$, so no preference flips and $\Delta\tau$ is exactly zero. | None at this magnitude. |

## What the model does not propagate

State these four wherever a propagated number appears:

1. Uncertainty in the estimated transition matrix (assumption 4).
2. Uncertainty in the human reference ranking (assumption 8).
3. Correlation of the perturbation between episodes (assumption 1).
4. **Any axis that was not measured**: prompt wording, frame sampling rate,
   camera view, decoding temperature, batch composition. A noise floor is only
   ever a floor *for its named axis*. The same judge moves 1.6% on one axis and
   17.2% on another, so an unnamed noise floor means nothing.

## How the propagated numbers must be labelled

Every number produced by this model is a **model-based estimate**, never a
measurement. The two measured full-set reruns, InternVL3 under eager versus sdpa
attention and Cosmos-Reason2 under the second torch configuration, are the
measurements, and the paper reports them beside the propagated estimates.
