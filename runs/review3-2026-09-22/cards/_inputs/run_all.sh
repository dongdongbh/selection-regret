#!/usr/bin/env bash
# Build all 12 report cards, at most 4 at once.
cd "$(dirname "$0")/../../../.."
export OMP_NUM_THREADS=1
mkdir -p runs/review3-2026-09-22/cards/_logs
while IFS='|' read -r name scores extra; do
  printf '%s\0' "$name" "$scores" "$extra"
done < runs/review3-2026-09-22/cards/_inputs/jobs.txt |
xargs -0 -n3 -P4 sh -c 'log="runs/review3-2026-09-22/cards/_logs/$(echo "$0" | tr "/# " "___").log";
  nice -n 10 uv run python scripts/report_card.py --scores "$1" --name "$0" $2 \
    --out runs/review3-2026-09-22/cards > "$log" 2>&1 && echo "done $0" || echo "FAILED $0"'
