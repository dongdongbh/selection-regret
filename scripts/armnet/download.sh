#!/usr/bin/env bash
# Download ArmnetBench v0.1 (pinned revision) into project space, retrying past
# the Hub's 1000-requests-per-5-minutes limit (every file costs one token call).
#   download.sh <dest> [filelist]   # filelist: one repo path per line; default = whole repo
set -u
DEST=${1:?dest}; LIST=${2:-}
REPO=armnet/armnetbench_v01_robometer
REV=087b1d4f42a4e2df4ca79a191a943a4f756865e7
for attempt in $(seq 1 40); do
  echo "[dl] attempt $attempt $(date -Iseconds)"
  if [ -n "$LIST" ]; then
    xargs -a "$LIST" hf download "$REPO" --repo-type dataset --revision "$REV" --local-dir "$DEST" --max-workers 4 >/dev/null 2>"$DEST/.dl_err" && break
  else
    hf download "$REPO" --repo-type dataset --revision "$REV" --local-dir "$DEST" --max-workers 4 >/dev/null 2>"$DEST/.dl_err" && break
  fi
  tail -1 "$DEST/.dl_err"; sleep 310
done
echo "[dl] done $(date -Iseconds) rc=$?"
