"""ArmnetBench replication of the decision-level audit (prereg.md).

Reads the frozen index (episodes.jsonl, labels.jsonl), each evaluator's finished
shards, and the clip durations, and writes readout_armnet.json.  Every number in
result_armnet.md comes from that file.

Run (CPU only):
    uv run python scripts/armnet/analyze_armnet.py --index <index dir> \
        --runs <runs root> --tag armnet-v01 --durations <durations.json> --out <dir>

Definitions (fixed in prereg.md):
  reference  strict success rate per policy (sensitivity: success plus suboptimal)
  ranking    mean episode score per policy; pick = highest mean (ties: every tied
             policy counts with equal weight)
  regret     reference rate of the reference winner minus that of the pick, in
             success-rate points, recomputed on every bootstrap draw
  agreement  share of draws where the pick is a reference winner of that draw
  bootstrap  episodes resampled with replacement within (task, policy) cells,
             10,000 draws, seed 20260802, evaluator and reference on the same draw
  adjusted   the score minus its within-task OLS fit on log clip duration
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr

from robojudge.judge import episodes as epmod
from robojudge.judge import runner as runmod

SEED = 20260802
N_BOOT = 10_000
CHUNK = 500
PARSE_MIN = 0.95
AGREE_MIN = 0.80
VIEW = "top"
ROSTER_SHA = "01afededf4a9d9345a5d8708041f6f36f69f219b21ce9c6e99edc72df2b0c0ba"
CONFOUND_ROSTER_SHA = "81dda20bea792cf75111c53bd0a883295c7bed175c52b4b2c74a472e81279033"
LLMV = "llmv_qwen35_9b"

#: the eight evaluators, in the prereg's priority order
EVALUATORS = ("roboreward_8b", "qwen25vl_7b", LLMV, "roboreward_4b",
              "internvl3_8b", "cosmos_reason2_8b", "siglip2_b16", "qwen25vl_72b")
#: frame confound arms, as in the paper's Table tab:a3
CONFOUNDS = (("internvl3_8b", "shuffled"), ("internvl3_8b", "first_frame"),
             ("siglip2_b16", "shuffled"), ("siglip2_b16", "first_frame"))
POLICIES = ("pi0.5", "pi0", "grootn1.7", "diffusion", "act", "molmoact2", "smolvla")
NO_MOLMO = tuple(i for i, p in enumerate(POLICIES) if p != "molmoact2")


def load_index(index_dir: Path):
    episodes, shards = epmod.read_index(index_dir)
    labels = {}
    with open(index_dir / "labels.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            labels[r["episode_id"]] = r
    # column order: policy, then task, so each policy's columns are contiguous
    order = sorted(range(len(episodes)), key=lambda i: (
        POLICIES.index(episodes[i].policy), labels[episodes[i].episode_id]["task"],
        episodes[i].episode_id))
    ids = [episodes[i].episode_id for i in order]
    lab = [labels[e] for e in ids]
    return ids, lab, shards


class Design:
    """Episode table plus the stratified resampling scheme."""

    def __init__(self, ids, lab):
        self.ids = ids
        self.pos = {e: i for i, e in enumerate(ids)}
        self.policy = np.array([POLICIES.index(r["policy"]) for r in lab])
        self.tasks = sorted({r["task"] for r in lab})
        self.task = np.array([self.tasks.index(r["task"]) for r in lab])
        self.ref = {"strict": np.array([r["strict"] for r in lab], float),
                    "lenient": np.array([r["lenient"] for r in lab], float)}
        cells = defaultdict(list)
        for i in range(len(ids)):
            cells[(self.policy[i], self.task[i])].append(i)
        self.cells = [np.array(v) for _, v in sorted(cells.items())]
        self.groups = [np.flatnonzero(self.policy == p) for p in range(len(POLICIES))]

    def draws(self, n_boot: int, seed: int):
        """Yield (B, N) index chunks; the same stream for every evaluator."""
        rng = np.random.default_rng(seed)
        done = 0
        while done < n_boot:
            b = min(CHUNK, n_boot - done)
            cols = [c[rng.integers(0, len(c), size=(b, len(c)))] for c in self.cells]
            yield np.concatenate(cols, axis=1).astype(np.int32)
            done += b

    def policy_means(self, x: np.ndarray) -> np.ndarray:
        """x: (B, N) values in column order, NaN = missing -> (B, 7) means."""
        out = np.empty((x.shape[0], len(POLICIES)))
        for p, g in enumerate(self.groups):
            out[:, p] = np.nanmean(x[:, g], axis=1)
        return out


def pick_stats(ev: np.ndarray, ref: np.ndarray):
    """ev, ref: (B, k).  Returns regret in points, agreement, pick-set mask."""
    ev = np.where(np.isnan(ev), -np.inf, ev)
    picks = np.isclose(ev, ev.max(axis=1, keepdims=True), rtol=0.0, atol=1e-12)
    rmax = ref.max(axis=1, keepdims=True)
    winners = np.isclose(ref, rmax, rtol=0.0, atol=1e-12)
    k = picks.sum(axis=1)
    regret = 100.0 * (rmax[:, 0] - (ref * picks).sum(axis=1) / k)
    agree = (picks & winners).sum(axis=1) / k
    return regret, agree, picks


def taus(ev: np.ndarray, ref: np.ndarray):
    kt = np.array([kendalltau(a, b).statistic for a, b in zip(ev, ref)])
    sp = np.array([spearmanr(a, b).statistic for a, b in zip(ev, ref)])
    return kt, sp


def auroc(score: np.ndarray, y: np.ndarray) -> float | None:
    m = ~np.isnan(score)
    s, t = score[m], y[m]
    n1, n0 = int(t.sum()), int((1 - t).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return float((r[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ci(x):
    x = x[~np.isnan(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]


def one_or_list(xs):
    return xs[0] if len(xs) == 1 else xs


def classify(row: dict, n_shards: int) -> str:
    st = row["run_stats"]
    if st["shards_complete"] < n_shards:
        return f"incomplete ({st['shards_complete']} of {n_shards} shards)"
    if row["parse_rate"] < PARSE_MIN:
        return "failed parse control"
    s = row["strict"]
    if s["pick"] == s["reference_winner"]:
        return "picks the winner" if s["winner_agreement"] >= AGREE_MIN \
            else "picks the winner, unstable"
    return "costly miss" if s["regret_ci95"][0] > 0 else "miss, cost not established"


def duration_adjusted(D: Design, score: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """Residual of the score after a within-task OLS fit on log duration."""
    out = np.full_like(score, np.nan)
    logd = np.log(durations)
    for t in range(len(D.tasks)):
        m = (D.task == t) & ~np.isnan(score) & ~np.isnan(logd)
        if m.sum() < 3 or np.ptp(logd[m]) == 0:
            continue
        b, a = np.polyfit(logd[m], score[m], 1)
        out[m] = score[m] - (a + b * logd[m])
    return out


def duration_rho(D: Design, score: np.ndarray, durations: np.ndarray, by_label: bool):
    """Mean Spearman(score, duration) over tasks, or over (task, strict label)
    strata.  Within a label, trimming cannot explain a length effect."""
    rhos = []
    labels = (0.0, 1.0) if by_label else (None,)
    for t in range(len(D.tasks)):
        for y in labels:
            m = (D.task == t) & ~np.isnan(score) & ~np.isnan(durations)
            if y is not None:
                m &= D.ref["strict"] == y
            if m.sum() > 2 and np.ptp(score[m]) > 0 and np.ptp(durations[m]) > 0:
                rhos.append(float(spearmanr(score[m], durations[m]).statistic))
    return {"mean": float(np.mean(rhos)) if rhos else None, "n_strata": len(rhos)}


def decision_measures(D: Design, score: np.ndarray, n_boot: int, seed: int,
                      keep=None, refs=("strict", "lenient")) -> dict:
    """Measures 1-4 (pick, regret, agreement, tau) for each reference."""
    keep = list(range(len(POLICIES))) if keep is None else list(keep)
    pols = [POLICIES[i] for i in keep]
    full_idx = np.arange(len(D.ids))[None, :]
    ev_full = D.policy_means(score[full_idx])[:, keep]
    acc = {k: defaultdict(list) for k in refs}
    for idx in D.draws(n_boot, seed):
        ev = D.policy_means(score[idx])[:, keep]
        for k in refs:
            ref = D.policy_means(D.ref[k][idx])[:, keep]
            regret, agree, _ = pick_stats(ev, ref)
            kt, sp = taus(ev, ref)
            a = acc[k]
            a["regret"].append(regret); a["agree"].append(agree)
            a["kt"].append(kt); a["sp"].append(sp)
    out = {}
    for k in refs:
        ref_full = D.policy_means(D.ref[k][full_idx])[:, keep]
        regret, _, picks = pick_stats(ev_full, ref_full)
        rank = rankdata(-ref_full[0], method="min")
        a = {n: np.concatenate(v) for n, v in acc[k].items()}
        pick = [pols[i] for i in np.flatnonzero(picks[0])]
        winner = [pols[i] for i in np.flatnonzero(
            np.isclose(ref_full[0], ref_full[0].max(), rtol=0.0, atol=1e-12))]
        kt_full, sp_full = taus(ev_full, ref_full)
        out[k] = {
            "policies": pols,
            "pick": one_or_list(pick),
            "pick_reference_rank": [int(rank[pols.index(p)]) for p in pick],
            "reference_winner": one_or_list(winner),
            "regret_points": float(regret[0]),
            "regret_ci95": ci(a["regret"]),
            "regret_median": float(np.median(a["regret"])),
            "winner_agreement": float(a["agree"].mean()),
            "share_regret_le5": float((a["regret"] <= 5 + 1e-9).mean()),
            "share_regret_le10": float((a["regret"] <= 10 + 1e-9).mean()),
            "kendall_tau": float(kt_full[0]), "kendall_tau_ci95": ci(a["kt"]),
            "spearman_rho": float(sp_full[0]), "spearman_rho_ci95": ci(a["sp"]),
        }
    return out


def per_task(D: Design, score: np.ndarray) -> dict:
    """Measure 5: pick and regret per task (descriptive)."""
    tasks = {}
    for t, name in enumerate(D.tasks):
        cols = np.flatnonzero(D.task == t)
        ev, ref = [], []
        for p in range(len(POLICIES)):
            c = cols[D.policy[cols] == p]
            ev.append(np.nanmean(score[c]) if np.any(~np.isnan(score[c])) else np.nan)
            ref.append(D.ref["strict"][c].mean())
        regret, agree, picks = pick_stats(np.array([ev]), np.array([ref]))
        tasks[name] = {"pick": [POLICIES[i] for i in np.flatnonzero(picks[0])],
                       "regret_points": float(regret[0]),
                       "pick_is_a_task_winner": float(agree[0]),
                       # a task where every policy has the same rate cannot be missed
                       "informative": bool(np.ptp(ref) > 0)}
    info = [v for v in tasks.values() if v["informative"]]
    return {"tasks": tasks, "n_informative_tasks": len(info),
            "informative_tasks_where_pick_is_a_task_winner":
                float(sum(v["pick_is_a_task_winner"] for v in info))}


def evaluate(D: Design, score: np.ndarray, n_boot: int, seed: int,
             durations: np.ndarray | None) -> dict:
    """All measures for one score vector (column order, NaN = no score)."""
    full_idx = np.arange(len(D.ids))[None, :]
    out: dict = {"n_episodes": len(D.ids), "n_scored": int((~np.isnan(score)).sum())}
    out["parse_rate"] = out["n_scored"] / len(D.ids)
    out["policy_mean_score"] = dict(zip(POLICIES, map(float, D.policy_means(score[full_idx])[0])))
    out["auroc_strict"] = auroc(score, D.ref["strict"])
    out |= decision_measures(D, score, n_boot, seed)
    out["per_task_strict"] = per_task(D, score)
    out["without_molmoact2_strict"] = decision_measures(D, score, n_boot, seed,
                                                        keep=NO_MOLMO, refs=("strict",))["strict"]
    if durations is not None:
        out["score_duration_spearman_within_task"] = duration_rho(D, score, durations, False)
        out["score_duration_spearman_within_task_and_label"] = duration_rho(D, score, durations, True)
        adj = duration_adjusted(D, score, durations)
        out["duration_adjusted_strict"] = decision_measures(D, adj, n_boot, seed,
                                                            refs=("strict",))["strict"]
    return out


def reference_block(D: Design, n_boot: int, seed: int) -> dict:
    full_idx = np.arange(len(D.ids))[None, :]
    out = {}
    for k, y in D.ref.items():
        ref_full = D.policy_means(y[full_idx])[0]
        wins = np.zeros(len(POLICIES))
        n = 0
        for idx in D.draws(n_boot, seed):
            ref = D.policy_means(y[idx])
            w = np.isclose(ref, ref.max(axis=1, keepdims=True), atol=1e-12)
            wins += (w / w.sum(axis=1, keepdims=True)).sum(axis=0)
            n += ref.shape[0]
        order = np.argsort(-ref_full)
        out[k] = {"rate_pct": {POLICIES[p]: 100.0 * float(ref_full[p]) for p in order},
                  "winner": POLICIES[order[0]],
                  "gap_top2_points": 100.0 * float(ref_full[order[0]] - ref_full[order[1]]),
                  "winner_share_of_draws": {POLICIES[p]: float(wins[p] / n) for p in order}}
    return out


def check_manifests(runs: Path, tag: str, judge: str, arm: str, revision: str | None):
    """Every finished shard must come from the locked recipe and the locked index."""
    bad = []
    for m in sorted((runs / "judge" / tag / judge / arm).glob("shard-*/manifest.json")):
        c = json.loads(m.read_text()).get("config", {})
        if judge == LLMV:
            ok = (c.get("verifier_model") == "Qwen/Qwen3.5-9B" and c.get("n_frames") == 8
                  and c.get("n_evaluations") == 4)
        else:
            want = ROSTER_SHA if arm == "video" else CONFOUND_ROSTER_SHA
            ok = c.get("roster_sha256") == want and c.get("revision") == revision \
                and c.get("arm") == arm
        if not ok:
            bad.append(str(m))
    return bad


def collect(runs: Path, tag: str, judge: str, arm: str, D: Design, revision: str | None):
    scores, stats = runmod.collect_scores(runs, tag, judge, arm)
    vec = np.full(len(D.ids), np.nan)
    for eid, s in scores.items():
        assert eid in D.pos, f"{judge}/{arm}: row {eid} is not in the locked index"
        if s is not None:
            vec[D.pos[eid]] = float(s)
    bad_view = 0
    for f in sorted((runs / "judge" / tag / judge / arm).glob("shard-*/scores.jsonl")):
        if (f.parent / "manifest.json").is_file():
            with open(f, encoding="utf-8") as fh:
                bad_view += sum(1 for line in fh if line.strip()
                                and json.loads(line).get("view", VIEW) != VIEW)
    assert bad_view == 0, f"{judge}/{arm}: {bad_view} rows scored a view other than {VIEW}"
    bad = check_manifests(runs, tag, judge, arm, revision)
    assert not bad, f"{judge}/{arm}: manifests off the locked recipe: {bad[:3]}"
    return vec, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--tag", default="armnet-v01")
    ap.add_argument("--durations", type=Path, default=None)
    ap.add_argument("--roster", type=Path, default=None,
                    help="judges.yaml, for the revision check (default: the frozen roster)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    from robojudge.judge import spec as specmod
    roster = specmod.load_roster(args.roster) if args.roster else specmod.load_roster()
    revision = {j.id: j.revision for j in roster.judges}

    ids, lab, shards = load_index(args.index)
    D = Design(ids, lab)
    assert len(ids) == 2518 and len(D.tasks) == 12, (len(ids), len(D.tasks))
    durations = None
    if args.durations is not None:
        dur = json.loads(args.durations.read_text())
        durations = np.array([dur[e] for e in ids], float)

    readout = {"index_digest": shards["index_digest"], "n_boot": args.n_boot,
               "seed": args.seed, "tag": args.tag, "policies": list(POLICIES),
               "reference": reference_block(D, args.n_boot, args.seed),
               "evaluators": {}, "confounds": {}, "baselines": {}}

    n_shards = shards["n_shards"]
    if durations is not None:
        # successful and suboptimal clips are trimmed at completion (dataset card),
        # so shorter is the informative direction; both signs are reported
        for name, vec in (("duration_shorter_preferred", -durations),
                          ("duration_longer_preferred", durations)):
            row = decision_measures(D, vec, args.n_boot, args.seed)
            row["auroc_strict"] = auroc(vec, D.ref["strict"])
            row["result_class"] = classify({"run_stats": {"shards_complete": n_shards},
                                            "parse_rate": 1.0, **row}, n_shards)
            readout["baselines"][name] = row
    length_alone_wins = durations is not None and \
        readout["baselines"]["duration_shorter_preferred"]["result_class"].startswith("picks the winner")

    for judge in EVALUATORS:
        vec, stats = collect(args.runs, args.tag, judge, "video", D, revision.get(judge))
        stats["status"] = ("not run" if stats["shards_found"] == 0 else
                           "complete" if stats["shards_complete"] == shards["n_shards"]
                           else f"incomplete ({stats['shards_complete']} of {shards['n_shards']} shards)")
        row = {"run_stats": stats}
        if stats["shards_complete"]:
            row |= evaluate(D, vec, args.n_boot, args.seed, durations)
            row["result_class"] = classify(row, n_shards)
            # prereg reading rule: when clip length alone picks the winner, a
            # "picks the winner" class counts as independent of length only if
            # the duration-adjusted pick is also the winner, alone
            if row["result_class"].startswith("picks the winner") and length_alone_wins:
                adj = row["duration_adjusted_strict"]
                row["independent_of_clip_length"] = adj["pick"] == adj["reference_winner"]
        readout["evaluators"][judge] = row

    for judge, arm in CONFOUNDS:
        vec, stats = collect(args.runs, args.tag, judge, arm, D, revision.get(judge))
        base, _ = collect(args.runs, args.tag, judge, "video", D, revision.get(judge))
        row = {"run_stats": stats}
        if stats["shards_complete"]:
            row["parse_rate"] = float((~np.isnan(vec)).mean())
            row |= decision_measures(D, vec, args.n_boot, args.seed)
            both = ~np.isnan(vec) & ~np.isnan(base)
            row["share_scores_changed_vs_video"] = float((vec[both] != base[both]).mean()) \
                if both.any() else None
        readout["confounds"][f"{judge}/{arm}"] = row

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "readout_armnet.json").write_text(json.dumps(readout, indent=2) + "\n")
    print(f"wrote {args.out / 'readout_armnet.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
