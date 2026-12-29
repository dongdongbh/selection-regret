"""camera2 control band from REAL reruns (no view change), run before the lock.

Two stored full reruns under an equally valid configuration:
  InternVL3-8B, attention kernel sdpa vs eager (runs/review/20260901/rerun_internvl3_8b_attention)
  LLM-as-a-Verifier, sampling repeat (llmv-rerun1-2026-09-24, llmv-rerun2-2026-09-24)
Each is pushed through camera2_core.compare exactly as a view variant will be,
on the matched cohort and on the 884-session both-exteriors cohort.  How often
the result classes fire here is the control band for the view result.

    cd robojudge && OMP_NUM_THREADS=4 uv run python <this file>
"""

from __future__ import annotations

import json
from pathlib import Path

import camera2_core as K
from camera2_core import C, C1, RC, RJ

OUT = RJ / "runs/rebuttal-2026-11/camera2/real_nulls.json"
PAIRS = {
    "internvl3_8b sdpa vs eager": (
        RJ / "runs/judge/full-2026-08/internvl3_8b/video",
        RJ / "runs/review/20260901/rerun_internvl3_8b_attention"),
    "llmv original vs rerun1": (
        RJ / "runs/judge/llmv-2026-09-04/llmv_qwen35_9b/video",
        RJ / "runs/judge/llmv-rerun1-2026-09-24/llmv_qwen35_9b/video"),
    "llmv original vs rerun2": (
        RJ / "runs/judge/llmv-2026-09-04/llmv_qwen35_9b/video",
        RJ / "runs/judge/llmv-rerun2-2026-09-24/llmv_qwen35_9b/video"),
}


def main() -> None:
    st, scores = C.load_sessions(), C1.load_scores()
    matched, _ = C1.matched_sessions(st, scores)
    cohorts = {"matched": matched, "both_exteriors": matched & K.both_ext_sessions()}
    out = {}
    for name, (a, b) in PAIRS.items():
        v = {"first": RC.read_scores(a), "second": RC.read_scores(b)}
        out[name] = {c: K.compare(st, v, "first", ids) for c, ids in cohorts.items()}
        for c in cohorts:
            p = out[name][c]["paired_vs_base"]["second"]
            print(name, c, out[name][c]["n_sessions"], json.dumps(
                {k: p[k] for k in p if k.startswith(("class", "dtau", "dagree"))}), flush=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
