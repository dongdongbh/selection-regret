"""The report card must reproduce c1 and c6 exactly on RoboReward-4B (own cohort).

    OMP_NUM_THREADS=1 uv run python scripts/review3/test_report_card.py

Runs `scripts/report_card.py` at 200 draws (clean cohort included) and compares
with the 200-draw smoke parts of c1 (`c1/_parts/d200/`) and c6 (`c6/_smoke/_parts/`).
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "runs/review3-2026-09-22"
ARM = "roboreward_4b/video"


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, str(REPO / "scripts/report_card.py"),
                        "--scores", str(REPO / "runs/judge/full-2026-08/roboreward_4b/video"),
                        "--clean-ids", str(REPO / "runs/judge/2026-08-08/contamination/"
                                           "clean_episode_ids.txt"),
                        "--name", ARM, "--draws", "200", "--out", d], check=True)
        card = json.loads((Path(d) / "roboreward_4b_video.json").read_text())

    n = 0
    for sc in card["meta"]["schemes"]:
        c1 = json.loads((RUN / f"c1/_parts/d200/{sc}.json").read_text())["own"]["arms"]
        for cohort, label in (("own", ARM), ("clean", ARM + "#clean")):
            ref = {k: v for k, v in c1[label].items() if k != "pair_order_probability"}
            got = card[cohort]["schemes"][sc]
            assert got == ref, (sc, cohort, {k: (got[k], ref[k]) for k in ref
                                             if got.get(k) != ref[k]})
            n += 1
    for sc in ("session", "rater", "site"):
        c6 = json.loads((RUN / f"c6/_smoke/_parts/{sc}.json").read_text())["arms"]
        for cohort, label in (("own", ARM), ("clean", ARM + "#clean")):
            ref = {k: v for k, v in c6[label]["mean"].items() if not k.startswith("bca_")}
            got = {k: v for k, v in card[cohort]["mean_score"][sc].items()
                   if k != "tau_perm_p_one_sided"}
            assert got == ref, (sc, cohort, {k: (got[k], ref[k]) for k in ref
                                             if got.get(k) != ref[k]})
            n += 1
    print(f"PASS: {n} (scheme, cohort) blocks identical to c1/c6 at 200 draws")


if __name__ == "__main__":
    main()
