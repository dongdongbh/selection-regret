"""C14 — the audit on six policies: the clearly worst policy removed (review 5).

    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c14_drop_bottom.py [--draws 200]

The seven-policy reference puts paligemma_binning_droid far below the rest
(log-strength -2.47 against +0.11..+0.65).  A reviewer asks how much of each
evaluator's rank agreement comes from separating that one policy.  Same
procedure as c7 (its functions are imported): sessions comparing two of the six
remaining policies, paired session bootstrap, seed 20260802, own cohort per
evaluator.  Evaluators: the six registered video arms, Qwen2.5-VL-72B and
LLM-as-a-Verifier (their original campaign-episode runs).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review3"))

import c7_thresholds as C7                         # noqa: E402
from c7_thresholds import C, K, aggmod, rjio        # noqa: E402

OUT = REPO / "runs/review5-2026-09-24/c14"
DROP = "paligemma_binning_droid"
EXTRA = {"qwen25vl_72b/video": ("appendix72b-2026-08-15", "qwen25vl_72b", "video"),
         "llmv_qwen35_9b/video": ("llmv-2026-09-04", "llmv_qwen35_9b", "video")}
C7_600 = REPO / "runs/review3-2026-09-22/c7/c7_ge600.json"


def scores(label):
    if label in EXTRA:
        return C.arm_scores(*EXTRA[label])[0]
    return C7.judge_scores(label)[0]


def run(n_draws: int) -> dict:
    t0 = time.time()
    cols, _, sets = C7.policy_sets()
    assert sets["ge600"][-1] == DROP or DROP in sets["ge600"]
    pols = [p for p in sets["ge600"] if p != DROP]
    rows = C7.session_rows(cols, pols)
    human = aggmod.human_preferences_from_sessions(rows)
    labels = list(C7.JUDGES) + list(EXTRA)
    specs = {l: C.ArmSpec(l, aggmod.induce_preferences(scores(l), [r[:3] for r in rows]), {})
             for l in labels}
    groups: dict = {}
    for l in labels:
        groups.setdefault(C.group_key(human, specs[l].induced), []).append(specs[l])
    arms = {}
    for grp in groups.values():
        g = C7.group_bootstrap(human, grp, pols, n_draws=n_draws)
        for l in g.labels:
            arms[l] = C7.arm_stats(g, l, pols)
        print(f"[c14] n={g.n_sessions} {g.labels} {time.time() - t0:.0f}s", flush=True)
    seven = json.loads(C7_600.read_text())["arms"]
    return {"policies": pols, "dropped": DROP, "n_sessions": len(rows), "n_draws": n_draws,
            "arms": arms, "seven_policy_tau": {l: seven[l]["tau"] for l in seven},
            "seconds": time.time() - t0}


def render(res: dict, d: Path) -> None:
    f3 = lambda x: C.fmt(x, sign=False)   # noqa: E731
    rows = [[l.split("/")[0], a["n_sessions"],
             C.fmt(res["seven_policy_tau"][l]) if l in res["seven_policy_tau"] else "",
             f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}", a["judge_top1"],
             a["paired_human_top1"], f3(a["p_agree"]),
             f"{f3(a['regret_mean'])} {K.rate_ci(*a['regret_ci'])}"]
            for l, a in res["arms"].items()]
    lines = [f"# C14 — six policies ({res['dropped']} removed)", "",
             f"{res['n_sessions']} sessions; c7's procedure, {res['n_draws']} draws, seed {C.SEED}.",
             "", C.md_table(["evaluator", "sessions", "tau (7 policies)", "tau 6 [95%]", "pick",
                             "paired human top-1", "winner agreement", "mean regret [95%]"],
                            rows), ""]
    (d / "c14.md").write_text("\n".join(lines) + "\n")
    rjio.write_manifest(d, inputs=[rjio.file_input(p) for p in (d / "c14.json", C.SESSIONS_PARQUET, C7_600)],
                        config={"analysis": "c14", "seed": C.SEED, "ridge": C.RIDGE,
                                "dropped": DROP, "n_draws": res["n_draws"]},
                        row_counts={l: a["n_sessions"] for l, a in res["arms"].items()})
    print((d / "c14.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=C.N_BOOTSTRAP)
    a = ap.parse_args()
    d = OUT if a.draws == C.N_BOOTSTRAP else OUT / "_smoke"
    d.mkdir(parents=True, exist_ok=True)
    res = run(a.draws)
    (d / "c14.json").write_text(json.dumps(res, indent=1, default=C._jsonable))
    render(res, d)


if __name__ == "__main__":
    main()
