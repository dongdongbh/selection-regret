"""C12 — LLM-as-a-Verifier at the three inclusion thresholds (review 5).

    # one worker per threshold (3 processes), then render
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c12_llmv_thresholds.py --threshold ge600
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c12_llmv_thresholds.py --threshold ge300
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review5/c12_llmv_thresholds.py --threshold all
    uv run python scripts/review5/c12_llmv_thresholds.py --render

Exactly c7's procedure (its functions are imported, not copied) for one more
judge: LLMv scores = the original run `llmv-2026-09-04` (5,106 campaign episodes)
plus `llmv-thresh-2026-09-24` (the 1,462 episodes of the 731 sessions the
campaign skipped).  Own cohort: sessions where both episodes have a score.

ge600 must reproduce the original run's own-cohort session numbers in
`runs/review4-2026-09-24/c10/c10.json` (tau +0.810, winner agreement 0.827);
asserted exactly when run with 10,000 draws.

Frozen pick (c9's definition): argmax of the judge's point BT fit on its whole
cohort at that threshold; frozen regret = h_d[H_d] - h_d[P] per draw.  Also the
regret of the ge600 pick carried unchanged into the larger policy sets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review3"))

import c7_thresholds as C7                              # noqa: E402
from c7_thresholds import C, K, aggmod, rjio             # noqa: E402

OUT = REPO / "runs/review5-2026-09-24/c12"
C7_OUT = REPO / "runs/review3-2026-09-22/c7"
C10 = REPO / "runs/review4-2026-09-24/c10/c10.json"
JUDGE, ARM = "llmv_qwen35_9b", "video"
LABEL = f"{JUDGE}/{ARM}"
ORIG_TAG, THRESH_TAG = "llmv-2026-09-04", "llmv-thresh-2026-09-24"


def llmv_scores(need_thresh: bool = True):
    s, st = C.arm_scores(ORIG_TAG, JUDGE, ARM)
    t, tt = C.arm_scores(THRESH_TAG, JUDGE, ARM)
    assert not set(s) & set(t), "campaign and thresh episodes overlap"
    assert st["rows"] == 5106 and (tt.get("rows") == 1462 or not need_thresh), (st, tt)
    return {**s, **t}, {"campaign": st, "thresh": tt}


def frozen(hd: np.ndarray, pick: int, pols: list[str]) -> dict:
    H = C.top1_rows(hd)
    reg = hd[np.arange(hd.shape[0]), H] - hd[np.arange(hd.shape[0]), pick]
    return {"pick": pols[pick], "p_ref_winner_is_pick": float((H == pick).mean()),
            "regret_mean": float(reg.mean()), "regret_ci": list(C.percentile_ci(reg))}


def run(threshold: str, n_draws: int) -> dict:
    t0 = time.time()
    cols, counts, sets = C7.policy_sets()
    pols = sets[threshold]
    rows = C7.session_rows(cols, pols)
    human = aggmod.human_preferences_from_sessions(rows)
    sc, sstats = llmv_scores(need_thresh=threshold != "ge600")
    spec = C.ArmSpec(LABEL, aggmod.induce_preferences(sc, [r[:3] for r in rows]), {})
    g = C7.group_bootstrap(human, [spec], pols, n_draws=n_draws)
    a = C7.arm_stats(g, LABEL, pols)
    a["tie_rate"] = spec.induced.n_ties / max(len(spec.induced.session_ids), 1)
    a["sessions_dropped"] = spec.induced.n_dropped_unscored
    a["frozen"] = frozen(g.human_draws, int(np.argmax(g.arm_point[LABEL])), pols)
    ge600_pick = "pi0_fast_droid"      # asserted below at ge600
    a["frozen_ge600_pick"] = frozen(g.human_draws, pols.index(ge600_pick), pols)
    a["judge_theta"] = dict(zip(pols, g.arm_point[LABEL].tolist()))
    checks = {}
    if threshold == "ge600":
        o = json.loads(C10.read_text())["runs"]["original"]["session"]["arm"]
        assert a["n_sessions"] == o["n_sessions"], (a["n_sessions"], o["n_sessions"])
        assert a["judge_top1"] == ge600_pick
        keys = (["tau", "tau_ci", "p_agree", "p_keep", "regret_mean", "regret_ci"]
                if n_draws == C.N_BOOTSTRAP else ["tau"])
        for k in keys:
            assert np.allclose(a[k], o[k], atol=1e-12), (k, a[k], o[k])
        checks["c10_original_reproduced"] = {"keys": keys, "n_draws": n_draws,
                                             "tau": a["tau"], "p_agree": a["p_agree"]}
    print(f"[c12:{threshold}] {len(pols)} policies, n={a['n_sessions']} tau {a['tau']:+.3f} "
          f"agree {a['p_agree']:.3f} pick {a['judge_top1']} {time.time() - t0:.0f}s", flush=True)
    return {"threshold": threshold, "min_episodes": C7.THRESHOLDS[threshold],
            "policies": pols, "n_sessions_threshold": len(rows), "n_draws": n_draws,
            "arm": a, "score_stats": sstats, "checks": checks,
            "seconds": time.time() - t0}


def render(sub: str) -> None:
    d = OUT / sub if sub else OUT
    res = {t: json.loads((d / f"c12_{t}.json").read_text()) for t in C7.THRESHOLDS
           if (d / f"c12_{t}.json").is_file()}
    f3 = lambda x: C.fmt(x, sign=False)   # noqa: E731
    first = next(iter(res.values()))
    ss = next(r["score_stats"] for r in reversed(list(res.values()))
              if r["score_stats"]["thresh"].get("rows"))   # ge600 does not need thresh rows
    lines = ["# C12 — LLM-as-a-Verifier at three inclusion thresholds", "",
             f"Scores: `{ORIG_TAG}` ({ss['campaign']['rows'] - ss['campaign']['parse_failed']}"
             f"/{ss['campaign']['rows']} scored) + `{THRESH_TAG}` "
             f"({ss['thresh']['rows'] - ss['thresh']['parse_failed']}/{ss['thresh']['rows']} "
             f"scored). c7's procedure: paired session bootstrap, {first['n_draws']} draws, "
             f"seed {C.SEED}; human BT refit on LLMv's own paired sessions per draw.", ""]
    rows = []
    for t, r in res.items():
        a = r["arm"]
        rows.append([t, len(r["policies"]), f"{a['n_sessions']}/{r['n_sessions_threshold']}",
                     f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}", a["judge_top1"],
                     a["paired_human_top1"], "yes" if a["winner_agrees_point"] else "no",
                     f3(a["p_agree"]), f3(a["p_keep"]),
                     f"{f3(a['regret_mean'])} {K.rate_ci(*a['regret_ci'])}", f3(a["tie_rate"])])
    lines += ["## LLMv (own cohort)", "", C.md_table(
        ["T", "policies", "paired sessions / all", "tau [95%]", "pick", "paired human top-1",
         "winner agrees (point)", "winner agreement", "P(own winner kept)",
         "mean regret [95%]", "tie rate"], rows), ""]
    frows = []
    for t, r in res.items():
        for name, fz in (("own-threshold pick", r["arm"]["frozen"]),
                         ("ge600 pick carried", r["arm"]["frozen_ge600_pick"])):
            frows.append([t, name, fz["pick"], f3(fz["p_ref_winner_is_pick"]),
                          f"{f3(fz['regret_mean'])} {K.rate_ci(*fz['regret_ci'])}"])
    lines += ["## Frozen pick and frozen regret", "", C.md_table(
        ["T", "which pick", "frozen pick P", "P(human winner = P)", "frozen regret [95%]"],
        frows), "",
        "- frozen pick: argmax of LLMv's point BT fit on its whole cohort at T (c9's "
        "definition); frozen regret: h_d[H_d] - h_d[P] per draw, h_d = human BT in draw d.",
        "- ge600 pick carried: the 7-policy pick held fixed and scored against the larger "
        "set's human draws.", ""]
    crow = []
    for t in res:
        f = C7_OUT / f"c7_{t}.json"
        if not f.is_file():
            continue
        c7 = json.loads(f.read_text())
        for l, a in c7["arms"].items():
            crow.append([t, l.split("/")[0], a["n_sessions"],
                         f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}", a["judge_top1"],
                         f3(a["p_agree"]), f"{f3(a['regret_mean'])} {K.rate_ci(*a['regret_ci'])}"])
    lines += ["## Context: the six registered judges (copied from c7, not recomputed)", "",
              C.md_table(["T", "judge", "paired sessions", "tau [95%]", "pick",
                          "winner agreement", "mean regret [95%]"], crow), ""]
    for t, r in res.items():
        if r["checks"]:
            lines.append(f"- checks {t}: `{json.dumps(r['checks'])}`")
    (d / "c12.md").write_text("\n".join(lines) + "\n")
    inputs = [d / f"c12_{t}.json" for t in res] + [C.SESSIONS_PARQUET, C10]
    rjio.write_manifest(d, inputs=[rjio.file_input(p) for p in inputs],
                        config={"analysis": "c12", "seed": C.SEED, "ridge": C.RIDGE,
                                "thresholds": C7.THRESHOLDS, "tags": [ORIG_TAG, THRESH_TAG],
                                "judge": LABEL},
                        row_counts={t: r["arm"]["n_sessions"] for t, r in res.items()})
    print((d / "c12.md").read_text())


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
    (d / f"c12_{a.threshold}.json").write_text(json.dumps(res, indent=1, default=C._jsonable))


if __name__ == "__main__":
    main()
