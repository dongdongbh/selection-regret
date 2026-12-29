# Data

Every dataset that the scripts read, with its source, license and size, and
what this repository includes.

| dataset | source | license | size | in this repository |
|---|---|---|---|---|
| RoboArena data dump, snapshot 2026-02-03 (sessions, preferences, success scores, videos) | [`RoboArena/DataDump_02-03-2026`](https://huggingface.co/datasets/RoboArena/DataDump_02-03-2026); paper [arXiv 2506.18123](https://arxiv.org/abs/2506.18123) | MIT (dataset card) | 18.5 GB | the parsed session table, pseudonymized (`runs/parse/dev/sessions.parquet`, 3,284 sessions); the episode indexes (`runs/judge/2026-08-08/index`, `runs/camera2-2026-11/index`). **No videos.** Rebuild the table with `python -m robojudge.cli parse`. |
| ArmnetBench v0.1 (rollout labels and videos) | [`armnet/armnetbench_v01_robometer`](https://huggingface.co/datasets/armnet/armnetbench_v01_robometer), revision `087b1d4f42a4e2df4ca79a191a943a4f756865e7`; paper [arXiv 2607.24481](https://arxiv.org/abs/2607.24481) | Apache-2.0 (dataset card) | 11,162 files, 6.8 GB | the index and labels of the 2,518 benchmark rollouts (`runs/armnet-2026-11/index`) and the clip lengths (`runs/armnet-2026-11/durations`). **No videos.** Download with `scripts/armnet/download.sh` or `scripts/armnet/fetch_verify.py`. |
| SIMPLER published success rates (`REAL_PERF`, `SIMPLER_PERF`) | [`simpler-env/SimplerEnv`](https://github.com/simpler-env/SimplerEnv), `simpler_env/utils/metrics.py` | MIT (repository) | 7 KB | not included; `scripts/rebuttal/fetch_inputs.sh` downloads it and checks its SHA-256 |
| RoboLab and PolaRiS papers (one table, two figures) | arXiv [2604.09860v4](https://arxiv.org/abs/2604.09860) and [2512.16881v2](https://arxiv.org/abs/2512.16881) | arXiv license of each paper | 52 MB with sources | not included; `scripts/rebuttal/fetch_inputs.sh` downloads them |
| Published evaluator-reality coefficients (82 rows from nine papers) | our transcription; papers cited in the paper's Appendix I | CC BY 4.0 (our table) | 60 KB | `runs/review3-2026-09-22/c5/c5_coefficient_table.csv` |
| Evaluator scores and raw model text (every run in the paper) | ours | CC BY 4.0 | 23 MB compressed (six archives) | `data/*.tar.xz` |
| Frozen reference ranking with 10,000 session bootstrap draws | ours | CC BY 4.0 | 1.8 MB | `runs/ranking_freeze/2026-08-02/` |
| Analysis outputs | ours | CC BY 4.0 | | `runs/` |

## Archives

`bash scripts/unpack_data.sh` unpacks the archives into `runs/`:

| archive | contents |
|---|---|
| `scores-roboarena-campaign.tar.xz` | the registered campaign (`runs/judge/full-2026-08`) and the confound arms (`runs/judge/a3-2026-08-09`) |
| `scores-roboarena-extra.tar.xz` | Qwen2.5-VL-72B, LLM-as-a-Verifier (three runs and repeats), the 64-episode noise-floor shards, the two measured reruns |
| `scores-roboarena-thresh-ev.tar.xz` | the 731 extension sessions (inclusion thresholds) and the expected-value readout runs |
| `scores-apijudge.tar.xz` | Claude Opus 5.5 on the 5,106 audit episodes and its 64-episode repeat |
| `scores-armnet.tar.xz` | the eight evaluators and the frame-confound arms on ArmnetBench |
| `scores-camera2.tar.xz` | the second-camera runs (other exterior camera, wrist camera, the default view re-scored) |

A score row has the episode id, the score, the parse status, the raw model
text, token counts and the input digests (prompt hash, sampled frame indices,
pixel hash). Video paths are relative to the dataset root. API response ids are
removed.

## Not included

- Videos and model weights (download them from the sources above).
- Third-party papers and code.
- Intermediate per-draw caches of `scripts/review4/c9_decision.py`
  (`runs/review4-2026-09-24/c9/_parts/d10000`, 122 MB in all: 95 MB for the six
  targets, 20 MB for the clean cohort, 7 MB for the strict Cosmos parse). Its
  workers write them again (`--scheme`, `--clean --scheme`, `--strict`; see the
  README), and `--render` reads them. The clean-cohort section (paper
  Table 27) needs the clean caches. `c9.json` and `c9.md`, which hold
  every number, are shipped.
- Scheduler logs, job files, smoke runs and internal notes.
