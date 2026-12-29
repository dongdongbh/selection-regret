"""C13 — Qwen2.5-VL-72B at the three inclusion thresholds (review 5).

    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c13_72b_thresholds.py --threshold ge600
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c13_72b_thresholds.py --threshold ge300
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c13_72b_thresholds.py --threshold all
    uv run python scripts/review5/c13_72b_thresholds.py --render

c12's procedure (c7's functions via c12) for the 72B video arm: scores =
`appendix72b-2026-08-15` (5,106 campaign episodes) plus `thresh72b-2026-09-24`
(the 1,462 episodes of the 731 sessions the campaign skipped; scored on a
2xH200 node with the same revision, prompt, video settings and greedy
decoding as the original arm).  ge600 must reproduce the 72B session
own-cohort numbers of `runs/review3-2026-09-22/c1/c1.json`; asserted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review5"))

import c12_llmv_thresholds as C12                        # noqa: E402
from c12_llmv_thresholds import C, C7, K, aggmod, rjio   # noqa: E402

OUT = REPO / "runs/review5-2026-09-24/c13"
C1 = REPO / "runs/review3-2026-09-22/c1/c1.json"
JUDGE, ARM = "qwen25vl_72b", "video"
LABEL = f"{JUDGE}/{ARM}"
ORIG_TAG, THRESH_TAG = "appendix72b-2026-08-15", "thresh72b-2026-09-24"


def scores(need_thresh: bool = True):
    s, st = C.arm_scores(ORIG_TAG, JUDGE, ARM)
    t, tt = C.arm_scores(THRESH_TAG, JUDGE, ARM) if need_thresh else ({}, {})
    assert not set(s) & set(t), "campaign and thresh episodes overlap"
    assert st["rows"] == 5106 and (tt.get("rows") == 1462 or not need_thresh), (st, tt)
    return {**s, **t}, {"campaign": st, "thresh": tt}


def run(threshold: str, n_draws: int) -> dict:
    t0 = time.time()
    cols, counts, sets = C7.policy_sets()
    pols = sets[threshold]
    rows = C7.session_rows(cols, pols)
    human = aggmod.human_preferences_from_sessions(rows)
    sc, sstats = scores(need_thresh=threshold != "ge600")
    spec = C.ArmSpec(LABEL, aggmod.induce_preferences(sc, [r[:3] for r in rows]), {})
    g = C7.group_bootstrap(human, [spec], pols, n_draws=n_draws)
    a = C7.arm_stats(g, LABEL, pols)
    a["tie_rate"] = spec.induced.n_ties / max(len(spec.induced.session_ids), 1)
    a["sessions_dropped"] = spec.induced.n_dropped_unscored
    a["frozen"] = C12.frozen(g.human_draws, int(np.argmax(g.arm_point[LABEL])), pols)
    ge600_pick = "pi0_fast_droid"      # asserted below at ge600
    a["frozen_ge600_pick"] = C12.frozen(g.human_draws, pols.index(ge600_pick), pols)
    a["judge_theta"] = dict(zip(pols, g.arm_point[LABEL].tolist()))
    checks = {}
    if threshold == "ge600":
        o = json.loads(C1.read_text())["schemes"]["session"]["own"]["arms"][LABEL]
        assert a["n_sessions"] == o["n_sessions"], (a["n_sessions"], o["n_sessions"])
        assert a["judge_top1"] == ge600_pick == o["point_top1"]
        keys = (["tau", "tau_ci", "p_agree", "p_keep", "regret_mean", "regret_ci"]
                if n_draws == C.N_BOOTSTRAP else ["tau"])
        for k in keys:
            assert np.allclose(a[k], o[k], atol=1e-12), (k, a[k], o[k])
        checks["c1_72b_reproduced"] = {"keys": keys, "n_draws": n_draws,
                                       "tau": a["tau"], "p_agree": a["p_agree"]}
    print(f"[c13:{threshold}] {len(pols)} policies, n={a['n_sessions']} tau {a['tau']:+.3f} "
          f"agree {a['p_agree']:.3f} pick {a['judge_top1']} {time.time() - t0:.0f}s", flush=True)
    return {"threshold": threshold, "min_episodes": C7.THRESHOLDS[threshold],
            "policies": pols, "n_sessions_threshold": len(rows), "n_draws": n_draws,
            "arm": a, "score_stats": sstats, "checks": checks,
            "seconds": time.time() - t0}


def render(sub: str) -> None:
    d = OUT / sub if sub else OUT
    res = {t: json.loads((d / f"c13_{t}.json").read_text()) for t in C7.THRESHOLDS
           if (d / f"c13_{t}.json").is_file()}
    f3 = lambda x: C.fmt(x, sign=False)   # noqa: E731
    rows, frows = [], []
    for t, r in res.items():
        a = r["arm"]
        rows.append([t, len(r["policies"]), f"{a['n_sessions']}/{r['n_sessions_threshold']}",
                     f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}", a["judge_top1"],
                     a["paired_human_top1"], f3(a["p_agree"]), f3(a["p_keep"]),
                     f"{f3(a['regret_mean'])} {K.rate_ci(*a['regret_ci'])}", f3(a["tie_rate"])])
        for name, fz in (("own-threshold pick", a["frozen"]),
                         ("ge600 pick carried", a["frozen_ge600_pick"])):
            frows.append([t, name, fz["pick"], f3(fz["p_ref_winner_is_pick"]),
                          f"{f3(fz['regret_mean'])} {K.rate_ci(*fz['regret_ci'])}"])
    lines = ["# C13 — Qwen2.5-VL-72B at three inclusion thresholds", "",
             f"Scores: `{ORIG_TAG}` + `{THRESH_TAG}`; c7's procedure, "
             f"{next(iter(res.values()))['n_draws']} draws, seed {C.SEED}.", "",
             C.md_table(["T", "policies", "paired sessions / all", "tau [95%]", "pick",
                         "paired human top-1", "winner agreement", "P(own winner kept)",
                         "mean regret [95%]", "tie rate"], rows), "",
             "## Frozen pick and frozen regret", "",
             C.md_table(["T", "which pick", "frozen pick P", "P(human winner = P)",
                         "frozen regret [95%]"], frows), ""]
    lines += [f"- score stats {t}: `{json.dumps(r['score_stats'])}`" for t, r in res.items()]
    lines += [f"- checks {t}: `{json.dumps(r['checks'])}`" for t, r in res.items() if r["checks"]]
    (d / "c13.md").write_text("\n".join(lines) + "\n")
    inputs = [d / f"c13_{t}.json" for t in res] + [C.SESSIONS_PARQUET, C1]
    rjio.write_manifest(d, inputs=[rjio.file_input(p) for p in inputs],
                        config={"analysis": "c13", "seed": C.SEED, "ridge": C.RIDGE,
                                "thresholds": C7.THRESHOLDS, "tags": [ORIG_TAG, THRESH_TAG],
                                "judge": LABEL},
                        row_counts={t: r["arm"]["n_sessions"] for t, r in res.items()})
    print((d / "c13.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", choices=list(C7.THRESHOLDS))
    ap.add_argument("--draws", type=int, default=C.N_BOOTSTRAP)
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    sub = "" if a.draws == C.N_BOOTSTRAP else "_smoke"
    if a.render:
        render(sub)
        return
    d = OUT / sub if sub else OUT
    d.mkdir(parents=True, exist_ok=True)
    res = run(a.threshold, a.draws)
    (d / f"c13_{a.threshold}.json").write_text(json.dumps(res, indent=1, default=C._jsonable))


if __name__ == "__main__":
    main()
