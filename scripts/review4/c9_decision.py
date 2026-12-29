"""C9 — frozen-choice regret, fixed-selector targets, paired delta-tau, usable-score counts.

    # one worker per c1 scheme (at most 6 at once), then render
    OMP_NUM_THREADS=1 nice -n 10 uv run python scripts/review4/c9_decision.py --scheme session
    ...
    uv run python scripts/review4/c9_decision.py --render

Add `--draws N` to both steps for a smoke run (outputs go under `c9/_smoke/`).

Workers rerun c1's bootstraps unchanged (same arms, cohorts, grouping, seed) and keep
the per-draw log-strengths, which c1 did not store.  Session own-cohort p_agree must
equal c1's for every arm (asserted at render), so the streams are c1's streams.

Fixed-selector variants (reference reweighted, evaluator unweighted):
  * site-equal-ref / rater-equal-ref: reference draws from c1's `site-equal` /
    `rater-equal` run, evaluator draws from c1's `site` / `rater` run.  Both draw
    clusters with the same seed over the same paired sessions, so draw d uses the
    same resample in both (asserted: same paired ids; c1 already asserted the
    weighted fit with all-ones weights equals the unweighted one draw by draw).
  * drop-dominant-ref: session resample of the evaluator's full cohort (c1's session
    stream); the reference refits on the same resample with the dominant rater's
    sessions given zero weight, i.e. dropped.  Evaluator draws are the session ones.
"""

from __future__ import annotations

import collections
import hashlib
import json
import pickle
import sys
import time
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "review3"))

import c1_selection as C1               # noqa: E402  (arms, cohorts, weighted BT)
from c1_selection import A3, C, K, rankmod  # noqa: E402

ROOT = REPO / "runs/review4-2026-09-24"
C.REVIEW_ROOT = ROOT
C1_PARTS = REPO / "runs/review3-2026-09-22/c1/_parts"

SCHEMES = C1.SCHEMES
FIXED = {"site-equal-ref": ("site-equal", "site"),
         "rater-equal-ref": ("rater-equal", "rater"),
         "drop-dominant-ref": ("session", "session")}   # (reference from, evaluator from)
DELTAS = [0.05, 0.10, 0.20, 0.30, 0.50]
LLMV, RR4, RR8 = "llmv_qwen35_9b/video", "roboreward_4b/video", "roboreward_8b/video"


def ids_hash(ids) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


# ---------------------------------------------------------------------------
# reference-only refit on the group_bootstrap stream (drop-dominant-ref)
# ---------------------------------------------------------------------------


def ref_only_draws(human, induced, w: np.ndarray, n_draws: int,
                   seed: int = C.SEED, ridge: float = C.RIDGE):
    """Human BT refits with session weights w on core.group_bootstrap's session stream."""
    idx, _ = C._aligned(human, induced)
    h = C1._weighted(rankmod.build_comparisons(
        [human.policy_a[i] for i in idx], [human.policy_b[i] for i in idx],
        [human.preference[i] for i in idx], C.POLICIES), w)
    hp = rankmod.bt_log_strengths(rankmod.win_matrix(h), ridge=ridge)
    rng = np.random.default_rng(seed)
    n = h.n_sessions
    out = np.full((n_draws, C.N_POLICIES), np.nan)
    for d in range(n_draws):
        sel = rng.integers(0, n, size=n)
        out[d] = rankmod.bt_log_strengths(rankmod.win_matrix(h, sel), ridge=ridge, init=hp)
    return hp, out


# ---------------------------------------------------------------------------
# worker: one c1 scheme, both cohorts, per-draw arrays kept
# ---------------------------------------------------------------------------


def pack(g) -> dict:
    return {"labels": list(g.labels), "ids_hash": ids_hash(g.session_ids),
            "n": g.n_sessions, "hp": g.human_point, "hd": g.human_draws,
            "ap": dict(g.arm_point), "ad": dict(g.arm_draws)}


CLEAN_ARMS = ["roboreward_4b/video", "roboreward_8b/video", "cosmos_reason2_8b/video",
              "qwen25vl_7b/video", "internvl3_8b/video", "siglip2_b16/video",
              "qwen25vl_72b/video", LLMV, "HUMAN partial_success"]
STRICT = "cosmos_reason2_8b/video#strict"
CLEAN_SCHEMES = ["session", "rater", "site"]


def clean_sessions(st) -> set[str]:
    """Sessions whose two episodes are both on the contamination-clean list."""
    clean = C.read_clean_ids()
    return {s for s in st.session_ids if f"{s}:A" in clean and f"{s}:B" in clean}


def run_scheme(scheme: str, n_draws: int, mode: str = "main") -> dict:
    """mode main: c1's arms, own + matched.  clean: CLEAN_ARMS on the clean sessions
    (reference refit there too).  strict: Cosmos under the locked regex, own cohort."""
    t0 = time.time()
    st = C.load_sessions()
    scores = C1.load_scores()
    units = K.unit_maps(st)
    rater_of = units["rater"]
    dom_rater, _ = collections.Counter(rater_of.values()).most_common(1)[0]
    matched, _ = C1.matched_sessions(st, scores)
    base = st
    if mode == "clean":
        base = A3.subset(st, clean_sessions(st))
    if mode == "strict":
        scores[STRICT], _ = C.arm_scores("full-2026-08", "cosmos_reason2_8b", "video",
                                         locked_regex=True)

    table = base
    if scheme == "drop-dominant":
        table = A3.subset(base, {s for s in base.session_ids if rater_of[s] != dom_rater})
    unit = {"rater": "rater", "site": "site", "site-equal": "site",
            "rater-equal": "rater"}.get(scheme)
    weighted = scheme.endswith("-equal")
    checks = {}

    def run_cohort(tab, labels):
        human = tab.human()
        cl = None if unit is None else {s: units[unit][s] for s, *_ in tab.rows}
        specs = {l: C.ArmSpec(l, C.arm_preferences(scores[l], tab), {}) for l in labels}
        groups: dict = {}
        for l in labels:
            groups.setdefault(C.group_key(human, specs[l].induced), []).append(specs[l])
        out = []
        for arms in sorted(groups.values(), key=lambda a: -len(a)):
            t = time.time()
            if weighted:
                g = C1.weighted_group_bootstrap(human, arms, weight_unit=cl, clusters=cl,
                                                n_draws=n_draws)
            else:
                g = C.group_bootstrap(human, arms, clusters=cl, n_draws=n_draws)
            p = pack(g)
            if scheme == "session" and mode == "main":
                w = np.array([0.0 if rater_of[s] == dom_rater else 1.0 for s in g.session_ids])
                if "ref_only_ones_check" not in checks:   # the stream really is c1's
                    _, ones = ref_only_draws(human, arms[0].induced, np.ones_like(w), 20)
                    diff = float(np.abs(ones - g.human_draws[:20]).max())
                    assert diff <= 1e-9, diff
                    checks["ref_only_ones_check"] = {"max_abs_diff_20_draws": diff,
                                                     "tol": 1e-9, "passed": True}
                p["drop_hp"], p["drop_hd"] = ref_only_draws(human, arms[0].induced, w, n_draws)
                p["drop_n_ref_sessions"] = int(w.sum())
            out.append(p)
            print(f"[c9:{mode}:{scheme}] n={g.n_sessions} {[a.label for a in arms]} "
                  f"{time.time() - t:.0f}s", flush=True)
        return out

    res = {"scheme": scheme, "mode": mode, "n_draws": n_draws, "dominant_rater_sessions":
           sum(1 for v in rater_of.values() if v == dom_rater),
           "n_sessions_available": len(table.rows)}
    if mode == "main":
        res["own"] = run_cohort(table, list(C1.ARMS))
        res["matched"] = run_cohort(A3.subset(table, matched & set(table.session_ids)),
                                    C1.MATCHED_ARMS)
    else:
        res["own"] = run_cohort(table, CLEAN_ARMS if mode == "clean" else [STRICT])
    if scheme == "session" and mode == "main":
        a_sc, b_sc = scores[LLMV], scores[RR4]
        common = ({e for e, v in a_sc.items() if v is not None}
                  & {e for e, v in b_sc.items() if v is not None})
        sp = [C.ArmSpec(LLMV, C.arm_preferences(C1.aggmod.restrict_scores(a_sc, common), st), {}),
              C.ArmSpec(RR4, C.arm_preferences(C1.aggmod.restrict_scores(b_sc, common), st), {})]
        res["llmv_rr4b_common"] = pack(C.group_bootstrap(st.human(), sp, n_draws=n_draws))
    res["checks"] = checks
    res["seconds"] = time.time() - t0
    return res


# ---------------------------------------------------------------------------
# (6) double bootstrap for differences in winner agreement
# ---------------------------------------------------------------------------

N_OUTER, N_INNER = 200, 500


def bt_top1(cmp, point):
    return lambda sel: int(np.argmax(rankmod.bt_log_strengths(
        rankmod.win_matrix(cmp, sel), ridge=C.RIDGE, init=point)))


def double_boot(h, readouts: dict, n_outer: int, n_inner: int, seed: int = C.SEED) -> dict:
    """Outer session resample of the cohort; on each, n_inner paired session draws
    refit the reference and every readout.  Returns winner agreement per outer draw.

    Outer draws come from default_rng(seed); inner draws of outer o from
    default_rng([seed, o]), so any outer draw can be replayed on its own."""
    n = h.n_sessions
    hp = rankmod.bt_log_strengths(rankmod.win_matrix(h), ridge=C.RIDGE)
    rng_o = np.random.default_rng(seed)
    agree = {k: np.empty(n_outer) for k in readouts}
    for o in range(n_outer):
        s0 = rng_o.integers(0, n, size=n)
        rng_i = np.random.default_rng([seed, o])
        H = np.empty(n_inner, dtype=np.int64)
        tops = {k: np.empty(n_inner, dtype=np.int64) for k in readouts}
        for i in range(n_inner):
            sel = s0[rng_i.integers(0, n, size=n)]
            H[i] = np.argmax(rankmod.bt_log_strengths(rankmod.win_matrix(h, sel),
                                                      ridge=C.RIDGE, init=hp))
            for k, f in readouts.items():
                tops[k][i] = f(sel)
        for k in readouts:
            agree[k][o] = float((tops[k] == H).mean())
        if o % 20 == 0:
            print(f"  outer {o}/{n_outer}", flush=True)
    return agree


def _cmp(ind, idx):
    return rankmod.build_comparisons([ind.policy_a[i] for i in idx],
                                     [ind.policy_b[i] for i in idx],
                                     [ind.preference[i] for i in idx], C.POLICIES)


def _setup(human, inds: dict):
    """Comparisons for the reference and each induced arm on one shared paired index."""
    keys = {k: C.group_key(human, v) for k, v in inds.items()}
    assert len(set(keys.values())) == 1, "readouts do not share sessions"
    idx, _ = C._aligned(human, next(iter(inds.values())))
    h = _cmp(human, idx)
    out = {}
    for k, v in inds.items():
        _, j_idx = C._aligned(human, v)
        c = _cmp(v, j_idx)
        out[k] = bt_top1(c, rankmod.bt_log_strengths(rankmod.win_matrix(c), ridge=C.RIDGE))
    return h, out, [human.session_ids[i] for i in idx]


def run_double(name: str, n_outer: int, n_inner: int) -> dict:
    """name: pairs | ev-<judge> | mean-<arm label with / replaced by _>."""
    t0 = time.time()
    st = C.load_sessions()
    human_all = st.human()
    if name == "pairs":
        scores = C1.load_scores()
        matched, _ = C1.matched_sessions(st, scores)
        tab = A3.subset(st, matched)
        human = tab.human()
        h, ro, ids = _setup(human, {l: C.arm_preferences(scores[l], tab)
                                    for l in (LLMV, RR8, RR4)})
        diffs = [(LLMV, RR8), (LLMV, RR4)]
    elif name.startswith("ev-"):
        import c8_ev_readout as C8
        j = name[3:]
        disc, _ = C.arm_scores("full-2026-08", j, "video")
        ev, _ = C.arm_scores(C8.EV_TAG, j, C8.EV_ARM)
        both = ({e for e, v in disc.items() if v is not None}
                & {e for e, v in ev.items() if v is not None})
        ld, le = f"{j}/discrete", f"{j}/ev"
        h, ro, ids = _setup(human_all, {
            ld: C.arm_preferences(C1.aggmod.restrict_scores(disc, both), st),
            le: C.arm_preferences(C1.aggmod.restrict_scores(ev, both), st)})
        diffs = [(le, ld)]
    elif name.startswith("mean-"):
        import c6_meanscore as C6
        label = {"mean-qwen25vl_72b": "qwen25vl_72b/video",
                 "mean-llmv_qwen35_9b": LLMV}[name]
        sc = C6.load_scores()[label]
        h, ro, ids = _setup(human_all, {f"{label}/bt": C.arm_preferences(sc, st)})
        pol_of = {s: (a, b) for s, a, b, _ in st.rows}
        ms = C6.MeanScore(ids, pol_of, sc)
        ro[f"{label}/mean"] = lambda sel: int(C6.top1_rows_nan(ms(ms.counts(sel))[None])[0])
        diffs = [(f"{label}/mean", f"{label}/bt")]
    else:
        raise SystemExit(name)
    print(f"[c9:double:{name}] n={h.n_sessions} readouts={list(ro)}", flush=True)
    agree = double_boot(h, ro, n_outer, n_inner)
    return {"name": name, "n_sessions": h.n_sessions, "n_outer": n_outer, "n_inner": n_inner,
            "agree": agree, "diffs": diffs, "seconds": time.time() - t0}


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------


def frozen_stats(hd: np.ndarray, pick: int) -> dict:
    H = C.top1_rows(hd)
    r = np.arange(hd.shape[0])
    reg = hd[r, H] - hd[r, pick]
    return {"pick": C.POLICIES[pick], "p_ref_winner_is_pick": float((H == pick).mean()),
            "regret_mean": float(reg.mean()), "regret_ci": list(C.percentile_ci(reg)),
            "winprob_mean": float((1 / (1 + np.exp(-reg))).mean()),
            "winprob_ci": list(C.percentile_ci(1 / (1 + np.exp(-reg)))),
            "p_regret_le": {f"{d:.2f}": float((reg <= d).mean()) for d in DELTAS}}


def resampled_stats(hd, hp, ad, ap, n) -> dict:
    g = types.SimpleNamespace(human_draws=hd, human_point=hp, arm_draws={"x": ad},
                              arm_point={"x": ap}, n_sessions=n)
    a = C1.arm_stats(g, "x")
    return {k: a[k] for k in ("n_sessions", "p_agree", "p_keep", "regret_mean", "regret_ci",
                              "tau", "tau_ci", "winprob_mean", "winprob_ci", "point_top1",
                              "point_human_rank_of_pick", "point_human_top1")}


def by_arm(groups) -> dict:
    return {l: (g, l) for g in groups for l in g["labels"]}


def scheme_table(parts, scheme, cohort) -> dict:
    out = {}
    for l, (g, _) in by_arm(parts[scheme][cohort]).items():
        ap = g["ap"][l]
        out[l] = {**resampled_stats(g["hd"], g["hp"], g["ad"][l], ap, g["n"]),
                  "frozen": frozen_stats(g["hd"], int(np.argmax(ap)))}
    return out


def fixed_table(parts, variant, cohort) -> dict:
    ref_s, ev_s = FIXED[variant]
    ref, ev = by_arm(parts[ref_s][cohort]), by_arm(parts[ev_s][cohort])
    out = {}
    for l, (ge, _) in ev.items():
        gr, _ = ref[l]
        assert gr["ids_hash"] == ge["ids_hash"], (variant, cohort, l)
        if variant == "drop-dominant-ref":
            hd, hp, n_ref = ge["drop_hd"], ge["drop_hp"], ge["drop_n_ref_sessions"]
        else:
            hd, hp, n_ref = gr["hd"], gr["hp"], gr["n"]
        ap = ge["ap"][l]
        st = resampled_stats(hd, hp, ge["ad"][l], ap, ge["n"])
        out[l] = {**st, "n_ref_sessions": n_ref,
                  "frozen": frozen_stats(hd, int(np.argmax(ap)))}
    return out


def paired_delta(g, a: str, b: str) -> dict:
    hd, hp = g["hd"], g["hp"]
    ta, tb = C.tau_rows(hd, g["ad"][a]), C.tau_rows(hd, g["ad"][b])
    dt = ta - tb
    H = C.top1_rows(hd)
    ea, eb = C.top1_rows(g["ad"][a]) == H, C.top1_rows(g["ad"][b]) == H
    pa, pb = float(C.tau_rows(hp, g["ap"][a])[0]), float(C.tau_rows(hp, g["ap"][b])[0])
    return {"a": a, "b": b, "n_sessions": g["n"],
            "tau_a": pa, "tau_a_ci": list(C.percentile_ci(ta)),
            "tau_b": pb, "tau_b_ci": list(C.percentile_ci(tb)),
            "delta_tau": pa - pb, "delta_tau_ci": list(C.percentile_ci(dt)),
            "p_delta_tau_le_0": float(np.nanmean(dt <= 0)),
            "n_undefined_delta_draws": int(np.isnan(dt).sum()),
            "p_agree_a": float(ea.mean()), "p_agree_b": float(eb.mean()),
            "delta_p_agree": float(ea.mean() - eb.mean()),
            "share_only_a_agrees": float((ea & ~eb).mean()),
            "share_only_b_agrees": float((~ea & eb).mean()),
            "share_both_agree": float((ea & eb).mean()),
            "share_neither_agrees": float((~ea & ~eb).mean())}


def usable_counts(st, scores) -> dict:
    eps = [f"{s}:{slot}" for s in st.session_ids for slot in ("A", "B")]
    out = {}
    for l, sc in scores.items():
        ind = C.arm_preferences(sc, st)
        out[l] = {"audit_episodes": len(eps),
                  "episodes_with_row": sum(e in sc for e in eps),
                  "episodes_usable_score": sum(sc.get(e) is not None for e in eps),
                  "audit_sessions": len(st.session_ids),
                  "sessions_both_scored": len(ind.session_ids),
                  "sessions_dropped": len(st.session_ids) - len(ind.session_ids)}
    return out


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def f3(x):
    return f"{x:.3f}"


def rc(ci):
    return K.rate_ci(*ci)


# paper Table 2 (experiments.tex, tab:headline), Cosmos row, for item 5
PAPER_COSMOS = {"tau": 0.619, "tau_ci": (0.238, 0.905), "pick_rank": 2,
                "p_agree": {"session": 0.233, "rater": 0.110, "site": 0.112,
                            "site-equal": 0.096, "rater-equal": 0.246, "drop-dominant": 0.109},
                "regret_mean_session": 0.133}
C6_JSON = REPO / "runs/review3-2026-09-22/c6/c6.json"
C8_JSON = REPO / "runs/review3-2026-09-22/c8/c8_session.json"


def extra_sections(n_draws, parts, tabs, deltas):
    """Items 4-6; each is rendered only when its worker outputs exist."""
    partdir = ROOT / "c9" / "_parts" / f"d{n_draws}"
    md, payload, inputs = [], {}, []

    def arm_row(l, a, extra=()):
        return ([l, a["n_sessions"], f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}",
                 f"{a['point_top1']} (ref rank {a['point_human_rank_of_pick']})",
                 f3(a["p_agree"]), f"{a['regret_mean']:.3f} {rc(a['regret_ci'])}",
                 f"{a['winprob_mean']:.3f} {rc(a['winprob_ci'])}"] + list(extra))

    ah = ["arm", "n", "tau [95%]", "pick (reference rank)", "winner agreement",
          "mean regret [95%]", "win-prob over pick [95%]"]

    # (4) clean cohort
    cf = {sc: partdir / f"clean-{sc}.pkl" for sc in CLEAN_SCHEMES}
    if not all(p.is_file() for p in cf.values()):
        print("[c9] WARNING: section 4 (clean cohort) skipped: run --clean --scheme session|rater|site first", flush=True)
    if all(p.is_file() for p in cf.values()):
        clean = {}
        c1p = {sc: json.loads((C1_PARTS / f"d{n_draws}" / f"{sc}.json").read_text())
               for sc in CLEAN_SCHEMES}
        chk = []
        for sc, p in cf.items():
            pk = pickle.loads(p.read_bytes())
            inputs.append(p)
            clean[sc] = {"n_sessions_available": pk["n_sessions_available"], "arms": {}}
            for l, (g, _) in by_arm(pk["own"]).items():
                clean[sc]["arms"][l] = resampled_stats(g["hd"], g["hp"], g["ad"][l],
                                                       g["ap"][l], g["n"])
            for l in ("roboreward_4b/video", "roboreward_8b/video"):   # = c1's #clean twin
                a, ref = clean[sc]["arms"][l], c1p[sc]["own"]["arms"][l + "#clean"]
                same = (a["p_agree"] == ref["p_agree"] and a["tau_ci"] == ref["tau_ci"]
                        and a["n_sessions"] == ref["n_sessions"])
                chk.append({"scheme": sc, "arm": l, "exact": bool(same),
                            "p_agree": [a["p_agree"], ref["p_agree"]]})
        assert all(c["exact"] for c in chk), chk
        payload["clean_cohort"] = {"schemes": clean, "check_vs_c1_clean_twins": chk}
        md += ["## 4. Contamination-clean cohort, every arm", "",
               f"Sessions with both episodes on the clean list: "
               f"{clean['session']['n_sessions_available']:,}. The reference is refit on the "
               "same sessions as each arm. An arm missing scores on some clean sessions "
               "(Cosmos, LLMv) runs on the intersection, with its own n. Check: RR-4B and RR-8B "
               "here equal c1's `#clean` twins exactly (n, p_agree, tau CI; asserted).", ""]
        for sc in CLEAN_SCHEMES:
            rows = [arm_row(l, clean[sc]["arms"][l]) for l in CLEAN_ARMS]
            md += [f"### unit `{sc}`", "", C.md_table(ah, rows), ""]

    # (5) strict Cosmos
    sf = {sc: partdir / f"strict-{sc}.pkl" for sc in SCHEMES}
    if not all(p.is_file() for p in sf.values()):
        print("[c9] WARNING: section 5 (strict Cosmos parse) skipped: run --strict first", flush=True)
    if all(p.is_file() for p in sf.values()):
        strict = {}
        for sc, p in sf.items():
            pk = pickle.loads(p.read_bytes())
            inputs.append(p)
            (g,) = pk["own"]
            a = resampled_stats(g["hd"], g["hp"], g["ad"][STRICT], g["ap"][STRICT], g["n"])
            strict[sc] = {**a, "frozen": frozen_stats(g["hd"], int(np.argmax(g["ap"][STRICT])))}
        d1 = {sc: tabs[sc]["own"]["cosmos_reason2_8b/video"] for sc in SCHEMES}
        s0 = strict["session"]
        changes = []
        if round(s0["tau"], 3) != PAPER_COSMOS["tau"]:
            changes.append(f"tau {PAPER_COSMOS['tau']:+.3f} → {s0['tau']:+.3f}")
        ci = tuple(round(x, 3) for x in s0["tau_ci"])
        if ci != PAPER_COSMOS["tau_ci"]:
            changes.append(f"tau CI {list(PAPER_COSMOS['tau_ci'])} → {list(ci)}")
        if s0["point_human_rank_of_pick"] != PAPER_COSMOS["pick_rank"]:
            changes.append(f"pick rank {PAPER_COSMOS['pick_rank']} → "
                           f"{s0['point_human_rank_of_pick']}")
        for sc, v in PAPER_COSMOS["p_agree"].items():
            if round(strict[sc]["p_agree"], 3) != v:
                changes.append(f"winner agreement ({sc}) {v:.3f} → {strict[sc]['p_agree']:.3f}")
        if round(s0["regret_mean"], 3) != PAPER_COSMOS["regret_mean_session"]:
            changes.append(f"mean regret {PAPER_COSMOS['regret_mean_session']:.3f} → "
                           f"{s0['regret_mean']:.3f}")
        payload["strict_cosmos"] = {"schemes": strict, "table2_changes": changes,
                                    "paper_table2_row": PAPER_COSMOS}
        rows = []
        for sc in SCHEMES:
            for name, a in ((f"{STRICT}", strict[sc]), ("cosmos (D1, Table 2)", d1[sc])):
                rows.append([sc] + arm_row(name, a))
        md += ["## 5. Cosmos under the strict locked parse rule", "",
               "Scores re-derived with `core.arm_scores(locked_regex=True)`: an episode "
               "rescued only by the widened D1 tag rule counts as unparsed (as in a6). Own "
               "cohort; the reference is refit on the same sessions. D1 rows are the c1/c9 "
               "own-cohort Cosmos rows.", "",
               C.md_table(["scheme"] + ah, rows), "",
               "Table 2 Cosmos numbers that change (compared at 3 decimals): "
               + ("; ".join(changes) if changes else "none") + ".", ""]

    # (6) double bootstrap
    dd = ROOT / "c9" / "_parts" / "double"
    files = sorted(dd.glob("*.pkl")) if dd.is_dir() else []
    if n_draws == C.N_BOOTSTRAP:   # full render: only full-size double bootstraps
        files = [p for p in files if f"-o{N_OUTER}-" in p.name]
    if files:
        c8 = json.loads(C8_JSON.read_text())["judges"]
        c6 = json.loads(C6_JSON.read_text())["parts"]["session"]["arms"]
        pd = {(d["a"], d["b"]): d for d in deltas["matched"]}
        rows, out = [], []
        for p in files:
            r = pickle.loads(p.read_bytes())
            inputs.append(p)
            for a, b in r["diffs"]:
                diff = r["agree"][a] - r["agree"][b]
                if r["name"] == "pairs":
                    single = pd[(a, b)]["delta_p_agree"]
                elif r["name"].startswith("ev-"):
                    single = c8[r["name"][3:]]["delta_p_agree"]
                else:
                    lab = a.rsplit("/", 1)[0]
                    single = c6[lab]["mean"]["p_top1_agree"] - c6[lab]["bt"]["p_top1_agree"]
                o = {"name": r["name"], "a": a, "b": b, "n_sessions": r["n_sessions"],
                     "n_outer": r["n_outer"], "n_inner": r["n_inner"],
                     "single_level_delta": single,
                     "outer_mean_agree_a": float(r["agree"][a].mean()),
                     "outer_mean_agree_b": float(r["agree"][b].mean()),
                     "outer_mean_delta": float(diff.mean()),
                     "delta_ci": list(C.percentile_ci(diff)),
                     "share_outer_delta_le_0": float((diff <= 0).mean())}
                out.append(o)
                rows.append([f"{a} − {b}", o["n_sessions"], f"{o['n_outer']}×{o['n_inner']}",
                             C.fmt(single), f3(o["outer_mean_agree_a"]),
                             f3(o["outer_mean_agree_b"]), C.fmt(o["outer_mean_delta"]),
                             K.ci_str(*o["delta_ci"]), f3(o["share_outer_delta_le_0"])])
        payload["double_bootstrap"] = out
        md += ["## 6. Intervals for differences in winner agreement (double bootstrap)", "",
               "Outer: session resamples of the cohort (default_rng(20260802)). Inner: paired "
               "session draws on each outer resample (default_rng([20260802, o])), refitting the "
               "reference and both readouts; winner agreement = share of inner draws where the "
               "readout's top-1 equals the reference top-1. Interval: 2.5/97.5 percentiles of "
               "the per-outer difference. `single-level Δ` is the 10,000-draw figure already "
               "reported (c9 §3, c8, c6).", "",
               C.md_table(["difference (a − b)", "n", "outer×inner", "single-level Δ",
                           "outer-mean agree a", "outer-mean agree b", "outer-mean Δ",
                           "95% interval of Δ", "share of outer Δ ≤ 0"], rows), ""]
    return md, payload, inputs


def render(n_draws: int, smoke: bool) -> None:
    partdir = ROOT / "c9" / "_parts" / f"d{n_draws}"
    parts = {s: pickle.loads((partdir / f"{s}.pkl").read_bytes()) for s in SCHEMES}
    st = C.load_sessions()
    scores = C1.load_scores()
    # reproduction: c1 session own p_agree, every arm, exact
    c1_part = json.loads((C1_PARTS / f"d{n_draws}" / "session.json").read_text())
    tabs = {s: {co: scheme_table(parts, s, co) for co in ("own", "matched")} for s in SCHEMES}
    rep = []
    for l, a in c1_part["own"]["arms"].items():
        mine = tabs["session"]["own"][l]["p_agree"]
        rep.append({"arm": l, "c9": mine, "c1": a["p_agree"], "exact": mine == a["p_agree"]})
    assert all(r["exact"] for r in rep), rep
    # c1 matched p_agree for every scheme too (a stronger check, same assert)
    rep_all = all(tabs[s][co][l]["p_agree"] ==
                  json.loads((C1_PARTS / f"d{n_draws}" / f"{s}.json").read_text())[co]["arms"][l]["p_agree"]
                  for s in SCHEMES for co in ("own", "matched") for l in tabs[s][co])
    assert rep_all

    fixed = {v: {co: fixed_table(parts, v, co) for co in ("own", "matched")} for v in FIXED}
    s_own = {g["ids_hash"]: g for g in parts["session"]["matched"]}
    (gm,) = s_own.values()   # all matched arms share one paired-session index
    deltas = {"matched": [paired_delta(gm, LLMV, RR8), paired_delta(gm, LLMV, RR4)],
              "llmv_rr4b_common": [paired_delta(parts["session"]["llmv_rr4b_common"], LLMV, RR4)]}
    usable = usable_counts(st, scores)
    if smoke:
        C.REVIEW_ROOT = ROOT / "c9" / "_smoke"

    arms_order = [l for s_ in ("registered", "exploratory", "human-ceiling")
                  for l, v in C1.ARMS.items() if v[0] == s_]

    def frozen_rows(tab):
        rows = []
        for l in arms_order:
            if l not in tab:
                continue
            a, fz = tab[l], tab[l]["frozen"]
            rows.append([l, a["n_sessions"], fz["pick"], f3(fz["p_ref_winner_is_pick"]),
                         f"{fz['regret_mean']:.3f} {rc(fz['regret_ci'])}"]
                        + [f3(fz["p_regret_le"][f"{d:.2f}"]) for d in DELTAS]
                        + [f"{fz['winprob_mean']:.3f} {rc(fz['winprob_ci'])}",
                           f3(a["p_agree"]), f"{a['regret_mean']:.3f} {rc(a['regret_ci'])}",
                           f"{a['winprob_mean']:.3f} {rc(a['winprob_ci'])}"])
        return rows

    fh = (["arm", "n", "frozen pick P", "P(H_d = P)", "frozen regret mean [95%]"]
          + [f"P(frozen regret≤{d:.2f})" for d in DELTAS]
          + ["win-prob over frozen pick [95%]",
             "c1 p_agree (resampled pick)", "c1 regret mean [95%] (resampled pick)",
             "win-prob over resampled pick [95%]"])

    def fixed_rows(tab):
        rows = []
        for l in arms_order:
            if l not in tab:
                continue
            a, fz = tab[l], tab[l]["frozen"]
            rows.append([l, a["n_sessions"], a["n_ref_sessions"], f3(a["p_agree"]),
                         f"{a['regret_mean']:.3f} {rc(a['regret_ci'])}", fz["pick"],
                         f3(fz["p_ref_winner_is_pick"]),
                         f"{fz['regret_mean']:.3f} {rc(fz['regret_ci'])}"]
                        + [f3(fz["p_regret_le"][f"{d:.2f}"]) for d in DELTAS]
                        + [f"{a['winprob_mean']:.3f} {rc(a['winprob_ci'])}",
                           f"{fz['winprob_mean']:.3f} {rc(fz['winprob_ci'])}"])
        return rows

    xh = (["arm", "n (evaluator)", "n (reference)", "winner agreement", "mean regret [95%]",
           "frozen pick P", "P(H_d = P)", "frozen regret mean [95%]"]
          + [f"P(frozen≤{d:.2f})" for d in DELTAS]
          + ["win-prob over resampled pick [95%]", "win-prob over frozen pick [95%]"])

    def summary(get, cohort):
        rows = []
        for l in arms_order:
            if l not in tabs["session"][cohort]:
                continue
            rows.append([l] + [f3(get(tabs[s][cohort][l])) for s in SCHEMES]
                        + [f3(get(fixed[v][cohort][l])) for v in FIXED])
        return C.md_table(["arm"] + SCHEMES + list(FIXED), rows)

    def delta_rows(ds):
        return [[f"{d['a']} − {d['b']}", d["n_sessions"],
                 f"{C.fmt(d['tau_a'])} {K.ci_str(*d['tau_a_ci'])}",
                 f"{C.fmt(d['tau_b'])} {K.ci_str(*d['tau_b_ci'])}",
                 f"{C.fmt(d['delta_tau'])} {K.ci_str(*d['delta_tau_ci'])}",
                 f3(d["p_delta_tau_le_0"]), d["n_undefined_delta_draws"],
                 f3(d["p_agree_a"]), f3(d["p_agree_b"]), C.fmt(d["delta_p_agree"]),
                 f3(d["share_only_a_agrees"]), f3(d["share_only_b_agrees"]),
                 f3(d["share_both_agree"]), f3(d["share_neither_agrees"])] for d in ds]

    dh = ["pair (a − b)", "n", "tau a [95%]", "tau b [95%]", "Δtau [95%]", "P(Δtau≤0)",
          "undefined draws", "p_agree a", "p_agree b", "Δp_agree",
          "only a agrees", "only b agrees", "both agree", "neither agrees"]

    md = ["# C9 — frozen-choice regret, fixed-selector targets, paired Δτ", "",
          f"{n_draws:,} draws per scheme, seed {C.SEED}; c1's arms, cohorts, schemes and "
          "resample streams.", "",
          "## Reproduction check", "",
          f"- c1 `session` own-cohort p_agree, all {len(rep)} arms: **exact** (asserted); "
          f"c1 p_agree for every scheme × cohort × arm: **exact** (asserted), against "
          f"`{(C1_PARTS / f'd{n_draws}').relative_to(REPO)}`.",
          f"- reference-only refit with all-ones weights equals `group_bootstrap` human draws "
          f"(20 session draws): max |diff| "
          f"{parts['session']['checks']['ref_only_ones_check']['max_abs_diff_20_draws']:.1e}.", "",
          "## Definitions", "",
          "- **frozen pick P**: argmax of the arm's point BT fit on the whole cohort "
          "(no resampling), under the same fit c1 uses for that scheme (weighted for the "
          "`-equal` schemes, dominant rater removed for `drop-dominant`). In the fixed-selector "
          "variants P is the unweighted full-cohort pick.",
          "- **frozen regret**: h_d[H_d] − h_d[P] in draw d, where h_d is the reference "
          "log-strength and H_d the reference winner in that draw. It is 0 when H_d = P.",
          "- **resampled-pick regret** (c1): h_d[H_d] − h_d[E_d], with E_d the arm's pick "
          "refit in draw d.",
          "- **fixed-selector variants**: only the reference is reweighted (or loses the "
          "dominant rater's sessions); the arm is fit unweighted on all its sessions. "
          "`site-equal-ref` / `rater-equal-ref` resample sites / raters as clusters; "
          "`drop-dominant-ref` resamples sessions.", "",
          "## Summary: frozen-choice mean regret", "", "### own cohort", "",
          summary(lambda a: a["frozen"]["regret_mean"], "own"), "", "### matched cohort", "",
          summary(lambda a: a["frozen"]["regret_mean"], "matched"), "",
          "## Summary: P(reference winner = frozen pick)", "", "### own cohort", "",
          summary(lambda a: a["frozen"]["p_ref_winner_is_pick"], "own"), "",
          "### matched cohort", "",
          summary(lambda a: a["frozen"]["p_ref_winner_is_pick"], "matched"), "",
          "## Summary: winner agreement (resampled pick)", "", "### own cohort", "",
          summary(lambda a: a["p_agree"], "own"), "", "### matched cohort", "",
          summary(lambda a: a["p_agree"], "matched"), "",
          "## 3. Paired Δτ, session bootstrap", "",
          "Same resample for both arms in every draw. `only a agrees` is the share of draws "
          "where a's top-1 equals the reference top-1 and b's does not; Δp_agree = "
          "only a − only b.", "",
          "### matched cohort", "", C.md_table(dh, delta_rows(deltas["matched"])), "",
          "### sessions where both LLMv and RR-4B scored both episodes", "",
          C.md_table(dh, delta_rows(deltas["llmv_rr4b_common"])), "",
          "## Usable-score counts", "",
          C.md_table(["arm", "audit episodes", "episodes with a row", "episodes with a usable score",
                      "sessions with both episodes scored (of audit)"],
                     [[l, u["audit_episodes"], u["episodes_with_row"],
                       u["episodes_usable_score"],
                       f"{u['sessions_both_scored']} (of {u['audit_sessions']})"]
                      for l, u in usable.items()]),
          "", "`#clean` arms are restricted to the contamination-clean episode list, so "
          "their counts are lower by design.", "",
          "`win-prob` = sigmoid(regret): the reference-model probability that the reference "
          "winner beats the pick in that draw (0.5 when they agree); mean and 95% interval "
          "over draws.", ""]
    x_md, x_payload, x_inputs = extra_sections(n_draws, parts, tabs, deltas)
    md += x_md
    for s in SCHEMES:
        md += [f"## 1. Frozen-choice regret — scheme `{s}`", ""]
        for co in ("own", "matched"):
            md += [f"### {co} cohort", "", C.md_table(fh, frozen_rows(tabs[s][co])), ""]
    for v, (rs, es) in FIXED.items():
        md += [f"## 2. Fixed selector — `{v}` (reference from `{rs}` fit, evaluator from "
               f"`{es}` fit)", ""]
        for co in ("own", "matched"):
            md += [f"### {co} cohort", "", C.md_table(xh, fixed_rows(fixed[v][co])), ""]

    payload = {"meta": {"n_draws": n_draws, "seed": C.SEED, "schemes": SCHEMES,
                        "fixed_variants": {k: list(v) for k, v in FIXED.items()},
                        "deltas": DELTAS,
                        "dominant_rater_sessions": parts["session"]["dominant_rater_sessions"],
                        "worker_seconds": {s: parts[s]["seconds"] for s in SCHEMES}},
               "reproduction": {"session_own_p_agree": rep, "all_schemes_p_agree_exact": rep_all,
                                **parts["session"]["checks"]},
               "frozen_choice": tabs, "fixed_selector": fixed, "paired_delta": deltas,
               "usable_counts": usable, **x_payload}
    d = C.write_outputs("c9", markdown="\n".join(md), payload=payload,
                        inputs=[C.SESSIONS_PARQUET, C.CLEAN_IDS, K.EPISODE_INDEX,
                                Path(C1.__file__)]
                        + [partdir / f"{s}.pkl" for s in SCHEMES]
                        + [C1_PARTS / f"d{n_draws}" / f"{s}.json" for s in SCHEMES]
                        + x_inputs,
                        config={"n_bootstrap": n_draws, "schemes": SCHEMES,
                                "fixed_variants": list(FIXED), "deltas": DELTAS,
                                "arms": list(C1.ARMS)},
                        row_counts={"arms": len(C1.ARMS), "schemes": len(SCHEMES),
                                    "fixed_variants": len(FIXED),
                                    "matched_sessions": gm["n"]})
    print(f"[c9] wrote {d}")


def arg(flag, default=None, cast=str):
    return cast(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def main() -> None:
    n_draws = arg("--draws", C.N_BOOTSTRAP, int)
    partdir = ROOT / "c9" / "_parts" / f"d{n_draws}"
    partdir.mkdir(parents=True, exist_ok=True)
    if "--render" in sys.argv:
        render(n_draws, smoke=n_draws != C.N_BOOTSTRAP)
        return
    if "--double" in sys.argv:
        o, i = arg("--outer", N_OUTER, int), arg("--inner", N_INNER, int)
        out = run_double(arg("--double"), o, i)
        p = ROOT / "c9" / "_parts" / "double" / f"{out['name']}-o{o}-i{i}.pkl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(pickle.dumps(out))
        print(f"[c9:double] done in {out['seconds']:.0f}s -> {p}", flush=True)
        return
    if "--strict" in sys.argv:          # cheap: one arm, all six schemes in one process
        for sc in SCHEMES:
            out = run_scheme(sc, n_draws, mode="strict")
            (partdir / f"strict-{sc}.pkl").write_bytes(pickle.dumps(out))
        print(f"[c9:strict] done -> {partdir}", flush=True)
        return
    scheme = arg("--scheme")
    mode = "clean" if "--clean" in sys.argv else "main"
    assert scheme in (CLEAN_SCHEMES if mode == "clean" else SCHEMES), scheme
    out = run_scheme(scheme, n_draws, mode=mode)
    p = partdir / (f"clean-{scheme}.pkl" if mode == "clean" else f"{scheme}.pkl")
    p.write_bytes(pickle.dumps(out))
    print(f"[c9:{mode}:{scheme}] done in {out['seconds']:.0f}s -> {p}", flush=True)


if __name__ == "__main__":
    main()
