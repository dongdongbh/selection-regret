"""Recompute the should-be-uncertain check in place, from stored pair matrices.

    python scripts/rj_recompute_uncertainty.py runs/judge/<tag>/agreement/agreement.json

Why this exists. The first version of `uncertainty_where_humans_are` tested
judge confidence as `p(i>j) >= 0.95 or p(i>j) <= 0.05`. The second half is
wrong for a judge with no opinion: an arm whose Bradley-Terry strengths come out
exactly equal has p(i>j) == p(j>i) == 0, and `<= 0.05` reads that as
"confidently ranks j above i". Every blind arm is exactly that case, so the old
rule reported them over-confident on 5 of 5 human-uncertain pairs when they are
in fact mute on all of them — the opposite of the truth, and a claim that would
have gone straight into the paper.

No GPU and no bootstrap re-run is needed: `paired_bootstrap_agreement` stores
the full per-pair probability matrices for both sides, so the corrected metric
is a pure function of what is already on disk. The file is rewritten in place
with the old values preserved under `uncertainty_where_humans_are_SUPERSEDED`.
"""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from robojudge.judge import aggregate as agg  # noqa: E402


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1
                else "runs/judge/full-2026-08/agreement/agreement.json")
    d = json.load(open(path))
    shutil.copy(path, path.with_suffix(".json.before_uncertainty_fix"))

    changed = 0
    for key, v in d.items():
        if key == "human" or not isinstance(v, dict):
            continue
        paired = v.get("agreement")
        if not paired or "pair_order_probability" not in paired:
            continue
        old = v.get("uncertainty_where_humans_are")
        new = agg.uncertainty_where_humans_are(paired)
        if old and (old.get("n_judge_over_confident")
                    != new.get("n_judge_over_confident")):
            changed += 1
            print(f"{key:<34} over-confident "
                  f"{old.get('n_judge_over_confident')}/"
                  f"{old.get('n_human_uncertain_pairs')} -> "
                  f"{new['n_judge_over_confident']}/"
                  f"{new['n_human_uncertain_pairs']}"
                  + ("   [judge is MUTE on every pair]"
                     if new.get("judge_is_degenerate") else ""))
        v["uncertainty_where_humans_are_SUPERSEDED"] = old
        v["uncertainty_where_humans_are"] = new

    path.write_text(json.dumps(d, indent=2, default=float) + "\n")
    print(f"\nrewrote {path} ({changed} arms changed); previous version kept at "
          f"{path.with_suffix('.json.before_uncertainty_fix').name}")


if __name__ == "__main__":
    main()
