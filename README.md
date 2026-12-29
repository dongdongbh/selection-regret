# Selection Regret: Validating Automatic Evaluators for Robot Policies

Code, data and analysis outputs for the paper by Dongda Li and Senem Velipasalar
(ICLR 2027 submission; OpenReview forum and arXiv: to come).

Repository: <https://github.com/dongdongbh/selection-regret>

Automatic evaluators (reward models, vision-language judges, frame-text scores)
are used to choose which robot policy to deploy. They are usually validated by a
rank correlation with real-robot success. A rank correlation does not say
whether the policy the evaluator would deploy is the best one, or what a wrong
pick costs. The paper introduces a decision-level audit. The audit reports the
evaluator's pick, its cost, called **selection regret** (how much worse the pick
is than the best policy under a human reference), and the uncertainty of each
and of the reference.

The audit runs on two real-robot benchmarks:

- **RoboArena**: 2,553 double-blind human comparisons (5,106 episodes) of seven
  policies. Nine evaluators are audited: six registered open-weight
  configurations, Qwen2.5-VL-72B, LLM-as-a-Verifier and Claude Opus 5.5.
- **ArmnetBench v0.1**: 2,518 operator-labeled rollouts of seven policies. The
  eight open-weight configurations are audited.

The repository also has a retrospective on SIMPLER's published success rates, a
second-camera study, and a recount of 82 published evaluator-reality
correlations.

## Contents

| path | what it is |
|---|---|
| `src/robojudge/` | the library: episode index, evaluator runner, induced preferences, Bradley-Terry fit, bootstraps, ArmnetBench index builder |
| `configs/` | evaluator roster with pinned checkpoint revisions, prompts, the frozen inference environment |
| `scripts/` | every script behind a number in the paper (table below) |
| `scripts/report_card.py` | audits any evaluator's per-episode scores |
| `figures/` | the scripts of the paper's figures |
| `tests/` | unit tests |
| `runs/` | analysis outputs (`<name>.md` table, `<name>.json` numbers, `manifest.json` input hashes), the frozen reference ranking, the episode indexes |
| `data/*.tar.xz` | per-episode scores and raw model text of every evaluator run (unpack with `scripts/unpack_data.sh`) |

## Setup

Install [uv](https://docs.astral.sh/uv/). Then run:

```
uv sync                         # Python 3.12; numpy, scipy, pyarrow, choix, matplotlib
bash scripts/unpack_data.sh     # unpacks data/*.tar.xz into runs/
uv run pytest                   # unit tests
```

## What needs a GPU, and what runs on a CPU

**Every table and figure can be rebuilt on a CPU from the stored scores.** You
need no video, no GPU and no model weights for that.

Scoring videos again needs:

- the videos: the RoboArena dump
  ([`RoboArena/DataDump_02-03-2026`](https://huggingface.co/datasets/RoboArena/DataDump_02-03-2026),
  18.5 GB) at `data/dump`, and for ArmnetBench the dataset
  [`armnet/armnetbench_v01_robometer`](https://huggingface.co/datasets/armnet/armnetbench_v01_robometer)
  at revision `087b1d4f42a4e2df4ca79a191a943a4f756865e7`;
- the model weights, at the revisions in `configs/judges.yaml`;
- GPUs: one 48 GB card per process for every evaluator except Qwen2.5-VL-72B,
  which needs two 80 GB cards (GPU times in Appendix A, Table "GPU time of the
  scoring runs");
- the judge environment: `source scripts/env.sh && rj_install` (pinned torch
  2.11.0 and transformers, see `configs/judge-env-requirements.txt`).

`scripts/env.sh` reads every path from an environment variable: `RJ_DUMP` (the
RoboArena dump, default `data/dump`), `RJ_HF_HOME` (the Hugging Face cache),
`RJ_RUNS` (default `runs/`) and `RJ_ENV` (the judge environment). Every
command-line flag overrides the variable.

| step | command | needs |
|---|---|---|
| parse the RoboArena dump into the session table | `uv run python -m robojudge.cli parse --dump data/dump --out runs/parse/dev` | CPU, the dump |
| build the audit episode index | `uv run python -m robojudge.judge.cli index --out runs/judge/2026-08-08/index` (arguments in its `manifest.json`) | CPU |
| score one shard with one evaluator | `source scripts/env.sh && uv run python -m robojudge.judge.cli --dump data/dump judge --judge <id> --arm video --index runs/judge/2026-08-08/index --tag <tag> --shard <k>` | GPU, weights, videos |
| LLM-as-a-Verifier | `scripts/llmv/llmv_shard.py` (needs [llm-as-a-verifier](https://github.com/llm-as-a-verifier/llm-as-a-verifier) v0.2.0, commit `8db8a114`) | GPU |
| Claude Opus 5.5 | `ANTHROPIC_API_KEY=... uv run python scripts/apijudge/apijudge_v2.py --judge claude_opus55 --index runs/judge/2026-08-08/index --dump data/dump --tag full --cap-usd 60` | API key, videos |
| ArmnetBench index | `bash scripts/armnet/download.sh data/armnetbench`, then `uv run python -m robojudge.datasets.armnet index --help` | CPU, the dataset |
| ArmnetBench clip lengths | `uv run python scripts/armnet/probe_durations.py --index runs/armnet-2026-11/index --dump data/armnetbench --out runs/armnet-2026-11/durations` | CPU, the videos |
| second-camera indexes | `uv run python scripts/camera2/make_index.py --out runs/camera2-2026-11/index` | CPU |
| expected-value readout | `scripts/review3/gpu_ev_run.py` | GPU |
| aggregate a finished campaign | `uv run python -m robojudge.judge.cli aggregate --index <index> --tag <tag> --out <dir>` | CPU |

Our stored outputs of these steps are in `runs/` and `data/`. The rerun of a
GPU step gives the same scores only on the same hardware and software (the
paper's Appendix F measures how much they move otherwise).

## Paper tables and figures

Run every command from the repository root. Bootstrap analyses take
`--draws N` (or `--n-boot N`) for a quick run; the paper uses 10,000 draws.
Analyses that split into workers (`--scheme`, `--threshold`, `--unit`) run one
process per value, then `--render` writes the table. Several scripts write into
`runs/` and overwrite the stored outputs; copy the repository first if you want
to compare.

Paper item numbers refer to the paper version of 2026-12-29. The LaTeX label of
each item is given in brackets.

### Main text

| paper item | script | output |
|---|---|---|
| Figure 1 (a) ArmnetBench tau against the cost of the pick; (b) orderings of seven policies [fig:teaser] | `figures/fig_teaser.py` (panel a copies Table 35; panel b enumerates the orderings) | `figures/teaser.pdf` |
| Table 1, the questions the audit answers [tab:questions] | none (summary of the tables below) | |
| Table 2, selection on RoboArena's matched cohort [tab:headline] | `scripts/review5/c18_matched.py`, `scripts/review4/c9_decision.py` (frozen regret), `scripts/review3/c1_selection.py` (P(winner pref.): `runs/review3-2026-09-22/c1/c1.md`); Claude Opus 5.5 row: `scripts/apijudge/aggregate_apijudge.py` | `runs/review5-2026-09-24/c18/`, `runs/review4-2026-09-24/c9/`, `runs/apijudge-2026-11/agg-claude/` |
| Figure 2, regret tolerance and held-out regret [fig:regretagg] | `figures/fig_regret_aggregation.py` | `figures/regret_aggregation.pdf` (reads `c1/c1.json` and `c19/_sens_B1000/`) |
| Figure 3, rank against winner agreement, and winner agreement per target [fig:selection] | `figures/fig_selection.py` | `figures/selection.pdf` (reads `c1.json` and `c18.json`) |
| Table 3, three inclusion rules [tab:thresh] | `scripts/review3/c7_thresholds.py`, `scripts/review5/c12_llmv_thresholds.py`, `scripts/review5/c13_72b_thresholds.py` | `runs/review3-2026-09-22/c7/`, `runs/review5-2026-09-24/c12/`, `c13/` |
| Section 4.1 and the ArmnetBench numbers in the abstract and introduction | `scripts/armnet/analyze_armnet_v3.py`, `scripts/armnet/analyze_armnet.py` | `runs/rebuttal-2026-11/armnetbench/` |

### Appendix

| paper item | script | output |
|---|---|---|
| Figure 4, campaign pipeline [fig:pipeline] | none (drawing: `figures/audit_pipeline.svg`) | |
| Table 4, Cosmos-Reason2 under two parse rules [tab:a6] | `scripts/review_rank.py` | `runs/review/20260901/a6/a6.md` |
| Table 5, GPU time of the scoring runs [tab:compute] | none (our run records; each shard's `manifest.json` holds its hardware) | |
| Table 6, the reference ranking [tab:human] | `python -m robojudge.cli rank --sessions runs/parse/dev/sessions.parquet --out <dir>` | `runs/ranking_freeze/2026-08-02/` |
| Table 7, candidate clustering units [tab:a4clusters] | `scripts/review_a4.py` | `runs/review/20260901/a4/a4.md` |
| Table 8, the question each target answers [tab:inftarget] | none (text) | |
| Table 9, the reference under each target [tab:a3human] | `scripts/review3/c1_selection.py` | `runs/review3-2026-09-22/c1/c1.md`, "Human reference per scheme" |
| Table 10, leave-one-site-out [tab:a3loso] | `scripts/review2/a3_targets.py` | `runs/review2-2026-09-07/a3/a3.md` |
| Table 11, share of draws with regret at most delta [tab:regretcurve] | `scripts/review3/c1_selection.py`; Claude row: `aggregate_apijudge.py` | `c1/c1.md`, `runs/apijudge-2026-11/agg-claude/` |
| Table 12, held-out selection among six policies [tab:heldout6] | `scripts/review5/c19_heldout_uncertainty.py --B 1000` | `runs/review5-2026-09-24/c19/_sens_B1000/` |
| Table 13, held-out selection by budget [tab:heldout] | `scripts/review5/c16_heldout_selection.py` | `runs/review5-2026-09-24/c16/` |
| Table 14, frozen-choice regret under fixed-selector targets [tab:frozen] | `scripts/review4/c9_decision.py` | `runs/review4-2026-09-24/c9/c9.md` |
| Table 15, frozen pick against each reference, with 95% intervals [tab:frozenref]; the held-out gaps among seven policies (Appendix C) | `scripts/rebuttal/regret_noise.py` (reads c9, c18, c19) | `runs/rebuttal-2026-11/regret_noise/` |
| Table 16, double-bootstrap intervals of winner-agreement differences [tab:dboot] | `scripts/review5/c11_uncertainty.py`, `scripts/review4/c9_decision.py` (200 x 500 run) | `runs/review5-2026-09-24/c11/`, `c9/` |
| coverage simulations (Appendix C) | `scripts/review5/c11_sim.py`, `scripts/review5/c17_sim.py` | `runs/review5-2026-09-24/c11/`, `c17/` |
| Table 17, rank agreement and selection, matched cohort [tab:headlinefull] | `scripts/review5/c18_matched.py`; Claude row: `aggregate_apijudge.py` | `runs/review5-2026-09-24/c18/` |
| Table 18, the audit on each evaluator's own sessions [tab:matched] | `scripts/review3/c1_selection.py`, `scripts/review5/c11_uncertainty.py` | `c1/c1.md`, `c11/c11.md` |
| Table 19, rank statistics [tab:full] | `python -m robojudge.judge.cli aggregate` on the campaign, then `scripts/rj_recompute_uncertainty.py` | `runs/judge/full-2026-08/agreement/`, `runs/judge/appendix72b-2026-08-15/agreement/` |
| Table 20, decisiveness [tab:decisive] | `scripts/review_a5.py`, `scripts/review2/a4_table4.py` | `runs/review/20260901/a5/a5.md`, `runs/review2-2026-09-07/a4/a4.md` |
| Table 21, discrete and expected-value readouts [tab:ev] | `scripts/review3/c8_ev_readout.py` | `runs/review3-2026-09-22/c8/` |
| combining evaluators (Appendix E) | `scripts/review_a7.py`, `scripts/review_a7_uniform.py`, `scripts/review3/c4_stack_heldout.py` | `runs/review/20260901/a7/`, `runs/review/20260918/`, `runs/review3-2026-09-22/c4/` |
| Table 22, Bradley-Terry against mean score [tab:meanscore] | `scripts/review3/c6_meanscore.py` | `runs/review3-2026-09-22/c6/c6.md` |
| Table 23, noise floors on 64 episodes [tab:noise] | `scripts/review_a2.py`, `scripts/llmv_noise_floor.py`; Claude row: `aggregate_apijudge.py` | `runs/review/20260901/a2/a2.md`, `runs/judge/llmv-2026-09-04/agreement/` |
| Table 24, measured reruns [tab:rerun] | `scripts/review_rerun_aggregate.py`, `scripts/report_card.py --rerun-scores` | `runs/review/20260901/rerun_*/aggregate/`, `runs/review3-2026-09-22/cards/` |
| Table 25, LLM-as-a-Verifier in three runs [tab:llmvruns] | `scripts/review4/c10_llmv_reruns.py` | `runs/review4-2026-09-24/c10/` |
| Table 26, evaluators under each inclusion rule [tab:threshfull] | as Table 3 | as Table 3 |
| six policies without the worst one (Appendix G) | `scripts/review5/c14_drop_bottom.py` | `runs/review5-2026-09-24/c14/` |
| Table 27, the clean cohort [tab:cleanall] | `scripts/review3/c1_selection.py` (clean schemes), `scripts/review4/c9_decision.py` | `c1/c1.md`, `c9/c9.md` |
| Table 28, frame confounds [tab:a3] | `python -m robojudge.judge.cli aggregate` on `runs/judge/a3-2026-08-09`, `scripts/review_a5.py` | `runs/judge/a3-2026-08-09/` |
| Figure 5, published correlations and their intervals [fig:fisherz] | `scripts/review3/c5_literature.py`, then `figures/fig1_literature_tiers.py` | `runs/review3-2026-09-22/c5/`, `figures/fisherz_intervals.pdf` |
| Table 29, what each paper claims [tab:claims] | none (quotations from the papers) | `runs/review5-2026-09-24/c15/` |
| Table 30, published coefficients by class, and the coverage simulation [tab:b1counts] | `scripts/review3/c5_literature.py` | `runs/review3-2026-09-22/c5/c5.md`, `c5_coefficient_table.csv` |
| Table 31, published coefficients per paper [tab:perpaper] | `scripts/rebuttal/lit_loo.py` | `runs/rebuttal-2026-11/lit_loo/` |
| resolution at n = 7 (Appendix I) | `python -m robojudge.cli h3 --ranking runs/ranking_freeze/2026-08-02 --out <dir>` | `runs/h3_figure/` |
| the RoboLab and PolaRiS values (Appendix I, Appendix N) | `scripts/rebuttal/robolab_polaris_retro.py` | `runs/rebuttal-2026-11/robolab_polaris/` |
| Table 32, SIMPLER retrospective [tab:simpler] | `scripts/rebuttal/simpler_retro_v2.py` (pick, rank, MMRV, Pearson r, pooled rows), `scripts/rebuttal/simpler_retro_v3.py` (M1, M2, P(pick is true best)) | `runs/rebuttal-2026-11/simpler/` |
| Table 33, report card of Claude Opus 5.5 [tab:apijudge] | `scripts/apijudge/aggregate_apijudge.py` | `runs/apijudge-2026-11/agg-claude/card_claude_opus55.md` |
| Table 34, paired contrasts of Claude Opus 5.5 [tab:apipaired] | `scripts/apijudge/paired_contrasts.py` | `runs/rebuttal-2026-11/apijudge-paired/` |
| Table 35, the audit on ArmnetBench [tab:armnet] | `scripts/armnet/analyze_armnet_v3.py` (frozen regret, session-inflated interval, filter checks, winner counts), `scripts/armnet/analyze_armnet.py` (tau, AUROC, sensitivity reference, controls), `scripts/armnet/sim_bands.py` (no-information and AUROC simulation) | `runs/rebuttal-2026-11/armnetbench/` |
| Table 36, orderings of seven policies by tau [tab:taucount] | `scripts/rebuttal/tau_ordering_counts.py` | `runs/rebuttal-2026-11/taucount/` |
| Table 37, registered hypotheses and outcomes [tab:hyp]; Table 38, status of each result [tab:claimstatus] | none (the registered protocol is in the paper's appendix, not in this repository) | none |
| Table 39, the audit under other camera views [tab:camera2] | `scripts/camera2/analyze.py`, `render.py`, `sim_power.py`, `real_nulls.py`, `control_check.py` | `runs/rebuttal-2026-11/camera2/`, `runs/camera2-2026-11/control_check.json` |

### Rerun commands

```
# RoboArena selection audit: one worker per target (at most 6 at once), then render
for s in session rater site drop-dominant site-equal rater-equal; do
  OMP_NUM_THREADS=1 uv run python scripts/review3/c1_selection.py --scheme $s
done
uv run python scripts/review3/c1_selection.py --render

# frozen-choice regret (same streams as c1), then the matched-cohort main table
for s in session rater site drop-dominant site-equal rater-equal; do
  OMP_NUM_THREADS=1 uv run python scripts/review4/c9_decision.py --scheme $s
done
# the clean cohort (paper Table 27) and the strict Cosmos parse need two more steps;
# without them --render skips those sections and prints a warning
for s in session rater site; do
  OMP_NUM_THREADS=1 uv run python scripts/review4/c9_decision.py --clean --scheme $s
done
OMP_NUM_THREADS=1 uv run python scripts/review4/c9_decision.py --strict
uv run python scripts/review4/c9_decision.py --render
OMP_NUM_THREADS=1 uv run python scripts/review5/c18_matched.py

# mean score beside Bradley-Terry
for s in session rater site; do
  OMP_NUM_THREADS=1 uv run python scripts/review3/c6_meanscore.py --scheme $s
done
uv run python scripts/review3/c6_meanscore.py --render

# held-out selection
OMP_NUM_THREADS=1 uv run python scripts/review5/c16_heldout_selection.py
OMP_NUM_THREADS=1 uv run python scripts/review5/c19_heldout_uncertainty.py --B 1000 --R 100 --procs 4

# literature
uv run python scripts/review3/c5_literature.py
uv run python scripts/rebuttal/lit_loo.py runs/rebuttal-2026-11/lit_loo/readout_lit_loo.json

# frozen pick against each reference, with intervals (reads c9, c18, c19)
uv run python scripts/rebuttal/regret_noise.py runs/rebuttal-2026-11/regret_noise/readout_regret_noise.json

# tau ordering counts
uv run python scripts/rebuttal/tau_ordering_counts.py
```

Each script's docstring gives its full command line and inputs. Several
scripts assert that they reproduce an earlier analysis exactly (for example,
`c18_matched.py` checks `c1.json`, and `c10_llmv_reruns.py` checks c1).

### ArmnetBench

```
I=runs/armnet-2026-11/index
uv run python scripts/armnet/analyze_armnet.py --index $I --runs runs/armnet-2026-11 \
    --durations runs/armnet-2026-11/durations/durations.json --out runs/rebuttal-2026-11/armnetbench
uv run python scripts/armnet/analyze_armnet_v3.py --index $I --runs runs/armnet-2026-11 \
    --durations runs/armnet-2026-11/durations/durations.json --out runs/rebuttal-2026-11/armnetbench
uv run python scripts/armnet/sim_bands.py --index $I --out runs/rebuttal-2026-11/armnetbench/sim_bands.json
```

The index was built from the dataset's two parquet files by
`src/robojudge/datasets/armnet.py`. It reproduces the benchmark's Tables 5 and
6 and its label totals (`runs/armnet-2026-11/index/published_check.json`).

### SIMPLER, RoboLab and PolaRiS

These read third-party files that are not redistributed here. Download them
first.

```
bash scripts/rebuttal/fetch_inputs.sh
D=runs/rebuttal-2026-11
uv run python scripts/rebuttal/simpler_retro_v2.py $D/simpler/in/metrics.py $D/simpler/readout_simpler_retro_v2.json
uv run python scripts/rebuttal/simpler_retro_v3.py $D/simpler/in/metrics.py $D/simpler/readout_simpler_retro_v3.json
uv run --with pillow python scripts/rebuttal/robolab_polaris_retro.py $D/robolab_polaris/in \
    runs/parse/dev/sessions.parquet src $D/robolab_polaris/readout_robolab_polaris_retro.json
```

### Second camera and the API judge

```
OMP_NUM_THREADS=4 uv run python scripts/camera2/analyze.py
uv run python scripts/camera2/render.py > runs/rebuttal-2026-11/camera2/tables_camera2.md
OMP_NUM_THREADS=1 uv run python scripts/apijudge/aggregate_apijudge.py \
    --judge claude_opus55=runs/apijudge-2026-11/full/claude_opus55/video \
    --repeat claude_opus55=runs/apijudge-2026-11/repeat/claude_opus55/video --out runs/apijudge-2026-11/agg-claude
OMP_NUM_THREADS=1 uv run python scripts/apijudge/paired_contrasts.py --out runs/rebuttal-2026-11/apijudge-paired
```

## Audit a new evaluator with the report card

Score the 5,106 audit episodes of `runs/judge/2026-08-08/index/episodes.jsonl`
with your evaluator. Write one JSON row per episode:

```
{"episode_id": "<session_id>:<A|B>", "score": <number or null>}
```

Then run:

```
OMP_NUM_THREADS=1 uv run python scripts/report_card.py \
    --scores <scores.jsonl, or a directory of shard-*/scores.jsonl> --name <label> \
    [--clean-ids runs/judge/2026-08-08/contamination/clean_episode_ids.txt] \
    [--rerun-scores <scores under a second configuration>] [--draws 10000] --out <dir>
```

The card reports:

- Kendall tau with its paired session-bootstrap interval and the exact
  permutation p;
- the pick and its reference rank;
- winner agreement and regret under all six reference targets;
- the tie rate and pairwise accuracy beside the always-tie baseline;
- the same under mean-score aggregation;
- on request, the clean cohort and the effect of a second configuration.

The card answers three questions. Which policy would the evaluator select now?
That is the frozen full-data pick. What could the choice cost under the named
reference? That is its frozen-choice regret. How stable is the procedure under
resampling? That is winner agreement. Cards for every evaluator in the paper
are in `runs/review3-2026-09-22/cards/` and
`runs/apijudge-2026-11/agg-claude/`. Run `bash runs/review3-2026-09-22/cards/_inputs/run_all.sh`
to rebuild the twelve RoboArena cards. `scripts/review3/test_report_card.py`
checks that the card reproduces the selection and mean-score analyses exactly.

## Data and licenses

See `DATA.md` for every dataset: its source, license and size, and what is
included here. In short:

- The code is under the MIT license (`LICENSE`).
- Our derived data (evaluator scores and raw model text, the reference
  ranking and its bootstrap draws, the coefficient table, the analysis outputs)
  are under CC BY 4.0 (`LICENSE-DATA`).
- The RoboArena session table ships pseudonymized: raters and sites are
  `rater_NN` and `site_NN`, and the free-text feedback is removed. RoboArena
  releases its data under the MIT license (`LICENSES/RoboArena-MIT.txt`).
- The ArmnetBench index and labels are derived from ArmnetBench v0.1
  (Apache-2.0, `LICENSES/Apache-2.0.txt`).
- No video, model weight or third-party paper text is included. The coefficient table gives, for each row, the paper, its arXiv id and the table, figure or section the value comes from.

## Notes on the pseudonymized session table

Raters and sites are numbered in the sorted order of the normalized original
labels, so cluster membership and order are unchanged, and the rater and site
bootstraps reproduce exactly. One exception: the rater-by-calendar-day unit
sorts its clusters by a text form of the (rater, day) pair, so its bootstrap
draws in `runs/review/20260901/a4/` reproduce only in distribution. The paper
uses only its counts. `scripts/review_a4.py`'s `norm_site` is a pass-through
here, because the shipped labels are already normalized. A table rebuilt from
the public dump carries the original labels, and needs the original
normalization to give the same numbers. Absolute paths in older manifests are
replaced by placeholders such as `<robojudge>` and `<path>`, so their input
hashes refer to the files before this rewrite.

## Citation

```
@misc{li2027selectionregret,
  title     = {Selection Regret: Validating Automatic Evaluators for Robot Policies},
  author    = {Li, Dongda and Velipasalar, Senem},
  howpublished = {Submitted to the International Conference on Learning Representations (ICLR)},
  year      = {2027},
  note      = {OpenReview forum and arXiv: to come},
  url       = {https://github.com/dongdongbh/selection-regret}
}
```
