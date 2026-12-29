"""C8 — discrete (campaign) vs expected-value readout, same judge (review 3, part 3).

    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review3/c8_ev_readout.py --unit session
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review3/c8_ev_readout.py --unit rater
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review3/c8_ev_readout.py --unit site
    uv run python scripts/review3/c8_ev_readout.py --render

For each judge with an EV arm (`runs/judge/ev-2026-09-22/<judge>/video_ev`),
both readouts are put in ONE `core.group_bootstrap` call, so they are refit on
the same resample in every draw together with the human reference.  The
paired Delta tau and Delta regret therefore come from one stream.  Both arms
are restricted to episodes scored by both readouts, so they share sessions.

Winner agreement is a probability over draws (P that the arm's top-1 equals
the human top-1 in the same draw); it has no per-draw spread of its own.  Its
paired change is reported as the difference in P plus the discordant split:
draws where only EV agrees and draws where only discrete agrees.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review2"))
sys.path.insert(0, str(REPO / "scripts" / "review3"))

import _common as K                      # noqa: E402
from _common import C                    # noqa: E402
import c1_selection as C1                # noqa: E402  (arm_stats)
from robojudge import io as rjio                 # noqa: E402
from robojudge.judge import aggregate as aggmod  # noqa: E402

OUT = REPO / "runs/review3-2026-09-22/c8"
EV_TAG, EV_ARM = "ev-2026-09-22", "video_ev"
JUDGES = ["roboreward_4b", "roboreward_8b", "qwen25vl_7b", "internvl3_8b",
          "cosmos_reason2_8b"]
UNITS = {"session": None, "rater": "rater", "site": "site"}


def available() -> list[str]:
    return [j for j in JUDGES
            if (REPO / "runs/judge" / EV_TAG / j / EV_ARM).is_dir()]


def run(unit: str, n_draws: int) -> dict:
    t0 = time.time()
    st = C.load_sessions()
    human = st.human()
    cl = None if UNITS[unit] is None else K.unit_maps(st)[UNITS[unit]]
    out = {"unit": unit, "n_draws": n_draws, "judges": {}}
    for j in available():
        disc, dstat = C.arm_scores("full-2026-08", j, "video")
        ev, estat = C.arm_scores(EV_TAG, j, EV_ARM)
        both = ({e for e, v in disc.items() if v is not None}
                & {e for e, v in ev.items() if v is not None})
        d_ind = C.arm_preferences(aggmod.restrict_scores(disc, both), st)
        e_ind = C.arm_preferences(aggmod.restrict_scores(ev, both), st)
        ld, le = f"{j}/discrete", f"{j}/ev"
        g = C.group_bootstrap(human, [C.ArmSpec(ld, d_ind, {}), C.ArmSpec(le, e_ind, {})],
                              clusters=cl, n_draws=n_draws)
        sd, se = C1.arm_stats(g, ld), C1.arm_stats(g, le)
        hd = g.human_draws
        H = hd.argmax(axis=1)
        Ed, Ee = g.arm_draws[ld].argmax(axis=1), g.arm_draws[le].argmax(axis=1)
        r = np.arange(hd.shape[0])
        dtau = C.tau_rows(hd, g.arm_draws[le]) - C.tau_rows(hd, g.arm_draws[ld])
        dreg = (hd[r, H] - hd[r, Ee]) - (hd[r, H] - hd[r, Ed])
        ag_d, ag_e = Ed == H, Ee == H
        pref_d = dict(zip(d_ind.session_ids, d_ind.preference))
        pref_e = dict(zip(e_ind.session_ids, e_ind.preference))
        tie_d = {s for s, p in pref_d.items() if p == "TIE"}
        tie_e = {s for s, p in pref_e.items() if p == "TIE"}
        # EV-induced direction on the sessions discrete called a tie
        hum = dict(zip(human.session_ids, human.preference))
        broken = sorted(tie_d - tie_e)
        out["judges"][j] = {
            "episodes_both": len(both),
            "ev_rows": estat.get("rows"), "ev_failed": estat.get("parse_failed"),
            "n_sessions": g.n_sessions,
            "discrete": {k: sd[k] for k in ("tau", "tau_ci", "p_agree", "p_keep",
                                            "regret_mean", "regret_ci", "point_top1",
                                            "point_human_top1")},
            "ev": {k: se[k] for k in ("tau", "tau_ci", "p_agree", "p_keep",
                                      "regret_mean", "regret_ci", "point_top1",
                                      "point_human_top1")},
            "tie_rate": {"discrete": len(tie_d) / len(pref_d), "ev": len(tie_e) / len(pref_e)},
            "ties_discrete_not_ev": len(broken),
            "ties_ev_not_discrete": len(tie_e - tie_d),
            "broken_ties_ev_matches_human_nontie": (
                sum(1 for s in broken if hum[s] == pref_e[s]),
                sum(1 for s in broken if hum[s] != "TIE")),
            "delta_tau_point": se["tau"] - sd["tau"],
            "delta_tau_ci": list(C.percentile_ci(dtau)),
            "delta_p_agree": float(ag_e.mean() - ag_d.mean()),
            "draws_only_ev_agrees": int((ag_e & ~ag_d).sum()),
            "draws_only_discrete_agrees": int((ag_d & ~ag_e).sum()),
            "delta_regret_mean": float(dreg.mean()),
            "delta_regret_ci": list(C.percentile_ci(dreg)),
        }
        print(f"[c8:{unit}] {j} n={g.n_sessions} tau {sd['tau']:.3f}->{se['tau']:.3f} "
              f"{time.time() - t0:.0f}s", flush=True)
    return out


def render(sub: str) -> None:
    d = OUT / sub if sub else OUT
    res = {u: json.loads((d / f"c8_{u}.json").read_text()) for u in UNITS
           if (d / f"c8_{u}.json").is_file()}
    f3 = lambda x: C.fmt(x, sign=False)   # noqa: E731
    lines = ["# C8 — discrete vs expected-value readout", "",
             "Same model, prompt, frames and greedy decode; EV = sum k*p_k over the "
             "next-token distribution restricted to 1..5 at the score digit. "
             f"{next(iter(res.values()))['n_draws']} draws, seed {C.SEED}; both readouts "
             "and the human reference refit on one resample per draw.", ""]
    for u, r in res.items():
        rows = []
        for j, x in r["judges"].items():
            for name in ("discrete", "ev"):
                a = x[name]
                rows.append([j, name, x["n_sessions"],
                             f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}",
                             f3(a["p_agree"]), f3(a["p_keep"]),
                             f3(x["tie_rate"][name]),
                             f"{f3(a['regret_mean'])} {K.rate_ci(*a['regret_ci'])}",
                             a["point_top1"]])
        lines += [f"## Unit: {u}", "", C.md_table(
            ["judge", "readout", "sessions", "tau [95%]", "P(winner agrees)",
             "P(own winner kept)", "tie rate", "mean regret [95%]", "top-1"], rows), ""]
        drows = [[j, f"{C.fmt(x['delta_tau_point'])} {K.ci_str(*x['delta_tau_ci'])}",
                  C.fmt(x["delta_p_agree"]),
                  f"{x['draws_only_ev_agrees']} / {x['draws_only_discrete_agrees']}",
                  f"{C.fmt(x['delta_regret_mean'])} {K.ci_str(*x['delta_regret_ci'])}",
                  x["ties_discrete_not_ev"],
                  "{} / {}".format(*x["broken_ties_ev_matches_human_nontie"])]
                 for j, x in r["judges"].items()]
        lines += [C.md_table(
            ["judge", "Δtau EV−discrete [95%]", "ΔP(winner agrees)",
             "draws only EV agrees / only discrete agrees", "Δ mean regret [95%]",
             "sessions tied under discrete, not EV",
             "of those, EV matches a non-tie human call / human non-tie"], drows), ""]
    (d / "c8.md").write_text("\n".join(lines) + "\n")
    rjio.write_manifest(d, inputs=[rjio.file_input(d / f"c8_{u}.json") for u in res],
                        config={"analysis": "c8", "seed": C.SEED, "ev_tag": EV_TAG,
                                "units": list(res)},
                        row_counts={u: {j: x["n_sessions"] for j, x in r["judges"].items()}
                                    for u, r in res.items()})
    print((d / "c8.md").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", choices=list(UNITS))
    ap.add_argument("--draws", type=int, default=C.N_BOOTSTRAP)
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    sub = "" if a.draws == C.N_BOOTSTRAP else "_smoke"
    if a.render:
        render(sub)
        return
    d = OUT / sub if sub else OUT
    d.mkdir(parents=True, exist_ok=True)
    (d / f"c8_{a.unit}.json").write_text(
        json.dumps(run(a.unit, a.draws), indent=1, default=C._jsonable))


if __name__ == "__main__":
    main()
