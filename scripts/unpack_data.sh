#!/usr/bin/env bash
# Unpack the per-episode evaluator scores (data/*.tar.xz) into runs/.
# Run once after cloning; every analysis reads the unpacked files.
set -euo pipefail
cd "$(dirname "$0")/.."
for f in data/*.tar.xz; do
  echo "unpacking $f"
  tar -xJf "$f"
done
