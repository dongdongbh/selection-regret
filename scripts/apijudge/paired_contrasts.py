"""Paired contrasts of Claude Opus 5.5 against the paper's strongest evaluators.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python scripts/apijudge/paired_contrasts.py \\
        --out <dir> [--smoke]

New caller, paper code unchanged.  Claude's scores join c1's arm table (the
loader is wrapped, the arm is appended to c1's matched list), so every cohort is
"sessions every evaluator scored, Claude included": 2,496 sessions.

(a) winner-agreement difference, Claude - LLM-as-a-Verifier and Claude -
    Qwen2.5-VL-72B: c11's `double_boot` (200 outer x 500 inner, c9's streams)
    plus c11's `single_boot` (c1's stream, 10,000 draws) for the single-level value;
(b) paired delta-tau, Claude - LLMv and Claude - HUMAN partial_success: c1's
    `group_bootstrap` (10,000 session draws) and c9's `paired_delta`;
(c) paired held-out regret differences on the six competitive policies at m = 200
    and the whole selection half: c19's `cohorts`, `point`, `outer` and
    `summarize` (B = 200, R = 100, 2,000 point splits).  c19's own c16
    reproduction check does not apply, because the cohort is 2,496 sessions.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for sub in ("scripts", "scripts/review3", "scripts/review4", "scripts/review5"):
    sys.path.insert(0, str(REPO / sub))

import report_card as RC                 # noqa: E402
import c1_selection as C1                # noqa: E402
import c9_decision as C9                 # noqa: E402
import c11_uncertainty as C11            # noqa: E402
import c16_heldout_selection as C16      # noqa: E402
import c19_heldout_uncertainty as C19    # noqa: E402
from c1_selection import A3, C           # noqa: E402

CLAUDE = "claude_opus55/video"
CLAUDE_DIR = REPO / "runs/apijudge-2026-11/full/claude_opus55/video"
LLMV, Q72, HPROG = "llmv_qwen35_9b/video", "qwen25vl_72b/video", "HUMAN partial_success"
N_COMMON = 2496

_load = C1.load_scores


def load_scores() -> dict:
    s = _load()
    s[CLAUDE] = RC.read_scores(CLAUDE_DIR)
    return s


C1.load_scores = load_scores             # c11, c16, c19 all call C1.load_scores()
C1.MATCHED_ARMS.append(CLAUDE)           # c1's matched cohort now needs Claude too


def winner_agreement(n_outer, n_inner, n_single) -> dict:
    st, scores = C.load_sessions(), C1.load_scores()
    C11.MATCHED_ARMS = [CLAUDE, LLMV, Q72]
    groups = C11.cohort_groups(st, scores, "matched")
    assert len(groups) == 1 and groups[0]["n"] == N_COMMON, [g["n"] for g in groups]
    g = groups[0]
    h, arms = g["half"]["h"], g["half"]["arms"]
    d = C11.double_boot(h, arms, n_outer, n_inner, log="paired-a")
    hp, hd, ad = C11.single_boot(h, arms, n_single)
    H = hd.argmax(1)
    single = {l: float((a.argmax(1) == H).mean()) for l, (_, a) in ad.items()}
    out = {"n_sessions": d["n"], "n_outer": n_outer, "n_inner": n_inner,
           "n_single": n_single, "single_level_p_agree": single,
           "outer_mean_p_agree": {l: float(d["agree"][:, i].mean())
                                  for i, l in enumerate(d["labels"])},
           "differences": []}
    for b in (LLMV, Q72):
        ia, ib = d["labels"].index(CLAUDE), d["labels"].index(b)
        diff = d["agree"][:, ia] - d["agree"][:, ib]
        lo, hi = C.percentile_ci(diff)
        out["differences"].append({
            "a": CLAUDE, "b": b, "single_level_delta": single[CLAUDE] - single[b],
            "outer_mean_delta": float(diff.mean()), "ci": [lo, hi],
            "excludes_zero": bool(lo > 0 or hi < 0),
            "share_outer_delta_le_0": float((diff <= 0).mean())})
    return out, set(g["ids"])


def delta_tau(ids, n_draws) -> dict:
    st, scores = C.load_sessions(), C1.load_scores()
    tab = A3.subset(st, ids)
    human = tab.human()
    specs = [C.ArmSpec(l, C.arm_preferences(scores[l], tab), {}) for l in (CLAUDE, LLMV, HPROG)]
    assert len({C.group_key(human, s.induced) for s in specs}) == 1
    p = C9.pack(C.group_bootstrap(human, specs, n_draws=n_draws))
    assert p["n"] == N_COMMON, p["n"]
    out = [C9.paired_delta(p, CLAUDE, b) for b in (LLMV, HPROG)]
    for o in out:
        lo, hi = o["delta_tau_ci"]
        o["excludes_zero"] = bool(lo > 0 or hi < 0)
    return {"n_draws": n_draws, "pairs": out}


def heldout(B, R, R_point, procs) -> dict:
    C16.VIDEO.append(CLAUDE)             # the same list object c19 imported
    C19.SELECTORS = C16.VIDEO + [C16.HUMAN_PREF, C16.HUMAN_PROG, C16.RANDOM, C16.BASELINE]
    C19.DATA.update(C19.cohorts())
    info = {"matched": C19.matched_check(), "fit_check_six": C19.check_six(C19.DATA["six"])}
    names = C19.SELECTORS + [C16.RANDOM + " (expected)"]
    out = {"B": B, "R": R, "R_point": R_point, "checks": info, "cohorts": {}}
    with mp.get_context("fork").Pool(procs) as pool:
        for c in ("six", "seven"):
            pt = C19.point(c, R_point)
            res = list(pool.imap(C19.outer, [(c, b, R) for b in range(B)]))
            reg = np.stack([r[0] for r in res])
            summ = C19.summarize(c, pt, reg, np.stack([r[1] for r in res]))
            ms = pt["m_sizes"]
            diffs = []
            for j in (ms.index(200), len(ms) - 1):
                for b in (LLMV, Q72):
                    ia, ib = names.index(CLAUDE), names.index(b)
                    lo, hi = C.percentile_ci(reg[:, ia, j] - reg[:, ib, j])
                    diffs.append({"a": CLAUDE, "b": b, "m": ms[j],
                                  "point": float(pt["mean"][ia, j] - pt["mean"][ib, j]),
                                  "lo_hi": [lo, hi], "excludes_zero": bool(lo > 0 or hi < 0)})
            summ["claude_paired_differences"] = diffs
            out["cohorts"][c] = summ
            print(f"[paired-c] {c} done", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    sizes = dict(o=3, i=20, s=200, t=200, B=4, R=10, Rp=200) if a.smoke else \
        dict(o=200, i=500, s=C.N_BOOTSTRAP, t=C.N_BOOTSTRAP, B=200, R=100, Rp=2000)
    C.check_tau_matches_scipy()
    res = {"meta": {"sizes": sizes, "seed": C.SEED, "smoke": a.smoke,
                    "claude_scores": str(CLAUDE_DIR), "claude_scores_sha256": RC.sha256(CLAUDE_DIR)}}
    res["a_winner_agreement"], ids = winner_agreement(sizes["o"], sizes["i"], sizes["s"])
    print(f"[paired] (a) done {time.time() - t0:.0f}s", flush=True)
    res["b_delta_tau"] = delta_tau(ids, sizes["t"])
    print(f"[paired] (b) done {time.time() - t0:.0f}s", flush=True)
    res["c_heldout"] = heldout(sizes["B"], sizes["R"], sizes["Rp"], 4)
    res["meta"]["seconds"] = time.time() - t0
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "readout_paired.json").write_text(json.dumps(res, indent=1, default=C._jsonable) + "\n")
    print(f"[paired] wrote {a.out / 'readout_paired.json'} {res['meta']['seconds']:.0f}s")


if __name__ == "__main__":
    main()
