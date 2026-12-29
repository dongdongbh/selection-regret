#!/usr/bin/env bash
# RoboJudge judge-arm environment.  Source this, do not execute it.
#
#     source scripts/env.sh
#     uv run --no-project python -m robojudge.judge.cli doctor
#
# EVERY path below is an environment variable with a default.  Nothing in the
# harness hardcodes an HPC cluster path: the same code runs on an HPC cluster H100 and on
# the lab GPU pool L40S by exporting different values before sourcing this file (or
# by passing the matching --flag on the command line, which always wins).
#
#   RJ_ENV        the uv environment for this task
#   RJ_DUMP       the RoboArena DataDump_02-03-2026 root (holds
#                 evaluation_sessions/ and global_metadata.yaml)
#   RJ_SESSIONS   the parsed session table produced by `robojudge.cli parse`
#   RJ_RUNS       root of the append-only run directories
#   RJ_HF_HOME    the Hugging Face cache holding every judge checkpoint.  This
#                 OVERWRITES any inherited HF_HOME on purpose: the login shell
#                 profile on an HPC cluster exports a personal HF_HOME that does not
#                 contain the judge weights, and silently reading from it would
#                 re-download 200 GB (or fail offline).
#   RJ_OFFLINE    1 => run fully offline (set on compute nodes without egress)

_rj_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")/.." && pwd -P)"
: "${RJ_ENV:=${_rj_repo}/.venv-judge}"
: "${RJ_DUMP:=${_rj_repo}/data/dump}"
: "${RJ_SESSIONS:=}"
: "${RJ_RUNS:=}"
: "${RJ_HF_HOME:=${HF_HOME:-$HOME/.cache/huggingface}}"
: "${RJ_OFFLINE:=0}"
HF_HOME="$RJ_HF_HOME"

: "${RJ_SESSIONS:=${_rj_repo}/runs/parse/dev/sessions.parquet}"
: "${RJ_RUNS:=${_rj_repo}/runs}"

export UV_PROJECT_ENVIRONMENT="$RJ_ENV"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$(dirname "$RJ_ENV")/../uvcache}"
export VIRTUAL_ENV="$RJ_ENV"
export PATH="$RJ_ENV/bin:$PATH"
export PYTHONPATH="${_rj_repo}/src${PYTHONPATH:+:$PYTHONPATH}"
export RJ_ENV RJ_DUMP RJ_SESSIONS RJ_RUNS RJ_HF_HOME HF_HOME RJ_OFFLINE
export RJ_REPO="$_rj_repo"

# Determinism / reproducibility knobs that must be identical on every cluster.
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# Video decoding, pinned by the pre-registration LOCK of 2026-08-08 (item 9:
# "torch 2.11.0+cu128, transformers 4.57.1, PyAV/decord").
#   RJ_VIDEO_DECODER          what backends.install_video_decoder() forces into
#                             transformers' BaseVideoProcessor.fetch_videos.
#   FORCE_QWENVL_VIDEO_READER qwen_vl_utils has its OWN reader list and does not
#                             know PyAV, so the Qwen2.5-VL family uses decord,
#                             which decodes pixels identical to PyAV (max abs
#                             difference 0 over full clips).
# The previous value here was "torchvision", now a BROKEN value: torchvision
# 0.26, which ships with the pinned torch 2.11, deleted io.read_video.
export RJ_VIDEO_DECODER=pyav
export FORCE_QWENVL_VIDEO_READER=decord

if [ "$RJ_OFFLINE" = "1" ]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

rj_install() {
  # Build the environment from the exact pins.  Two steps on purpose: see the
  # comment block in configs/judge-env-requirements.txt.
  uv venv --python 3.12 --allow-existing "$RJ_ENV" || return 1
  uv pip install --python "$RJ_ENV/bin/python" \
     --index-url https://download.pytorch.org/whl/cu128 \
     torch==2.11.0 torchvision==0.26.0 || return 1
  # decord is the qwen_vl_utils reader; it is not in the requirements file
  # because only that one family needs it.
  uv pip install --python "$RJ_ENV/bin/python" decord==0.6.0 || return 1
  uv pip install --python "$RJ_ENV/bin/python" \
     -r "${_rj_repo}/configs/judge-env-requirements.txt" || return 1
  uv pip freeze --python "$RJ_ENV/bin/python" > "${_rj_repo}/configs/judge-env-frozen.txt"
  echo "wrote ${_rj_repo}/configs/judge-env-frozen.txt"
}

echo "[rj] env      : $RJ_ENV"
echo "[rj] dump     : $RJ_DUMP"
echo "[rj] sessions : $RJ_SESSIONS"
echo "[rj] runs     : $RJ_RUNS"
echo "[rj] HF_HOME  : $HF_HOME"
echo "[rj] offline  : $RJ_OFFLINE"
