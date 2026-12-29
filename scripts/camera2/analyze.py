"""camera2 readout: every evaluator under V1 / V2 / V3 against its comparator.

    cd robojudge && OMP_NUM_THREADS=4 uv run python <this file> [--judges ...] [--draws 10000]
    ... --standin   pipeline check only: fake views from stored reruns, writes _dryrun/

Rules (prereg sections 3a, 5, 6):
- Comparator = V0r (tag c2-v0, the paper's view re-scored on the new hardware) for every
  evaluator.  LLM-as-a-Verifier: V0r if all its c2-v0 shards are complete, else V0
  (its stored campaign scores), flagged.
- A run counts only when every shard of its index has a manifest.  Otherwise its status
  is "partial" or "not run": its numbers are reported over the finished shards, and it
  gets no class.  "Unscored" (episode not in a finished shard) is kept apart from
  "unparsed" (row present, score None).
- Compliance: parse rate >= 95% over scored rows, for the comparator, V1 and V2.
- Every c2 row is checked: its view and video path must equal the index entry.
- V1 = comparator scores with the c2-v1 scores laid over the 1,826 episodes that have
  both exteriors.  V3 = per-episode mean of comparator, V1 (only where the episode has
  both exteriors) and V2; any unparsed input -> no V3 score.
- Headline cells: V1 on both_exteriors, V2 and V3 on matched.  Holm over the headline
  session-agreement tests.  The pick class is "uninformative" where the simulated
  signal-loss pick-change rate at p = 0.15 is above 0.20 (sim_parts/).
Statistics: camera2_core.compare (the paper's bootstrap and measures).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import camera2_core as K
from camera2_core import C, C1, RC, RJ

HERE = RJ / "runs/rebuttal-2026-11/camera2"  # outputs
C2RUNS = RJ / "runs/camera2-2026-11"
CAMPAIGN = {"qwen25vl_72b": "appendix72b-2026-08-15", "llmv_qwen35_9b": "llmv-2026-09-04"}
JUDGES = ["roboreward_4b", "roboreward_8b", "cosmos_reason2_8b", "qwen25vl_7b",
          "internvl3_8b", "siglip2_b16", "qwen25vl_72b", "llmv_qwen35_9b"]
HUMAN = "HUMAN partial_success"
INDEX = {"c2-v0": C.INDEX_DIR, "c2-v1": C2RUNS / "index/v1-other-exterior",
         "c2-v2": C2RUNS / "index/v2-wrist"}
HEADLINE = {"V1": "both_exteriors", "V2": "matched", "V3": "matched"}
PICK_NOISE_MAX = 0.20
DET_SEED, DET_N = 20261107, 300          # random determinism sample
STANDIN = {   # pipeline check only: a stored rerun plays every new run
    "internvl3_8b": RJ / "runs/review/20260901/rerun_internvl3_8b_attention",
    "llmv_qwen35_9b": RJ / "runs/judge/llmv-rerun1-2026-09-24/llmv_qwen35_9b/video",
}


def read_index(tag):
    from robojudge.judge import episodes as epmod
    return epmod.read_index(str(INDEX[tag]))


def run_scores(tag: str, j: str) -> tuple[dict, dict]:
    """Scores of one c2 run, its shard status, and the view/path check of every row."""
    eps, shards = read_index(tag)
    by_id = {e.episode_id: e for e in eps}
    base = C2RUNS / "judge" / tag / j / "video"
    done = [k for k in range(shards["n_shards"])
            if (base / f"shard-{k:05d}" / "manifest.json").is_file()]
    scores, bad, checked = {}, 0, 0
    for k in done:
        for line in (base / f"shard-{k:05d}" / "scores.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            e = by_id[r["episode_id"]]
            if r.get("media"):
                checked += 1
                bad += (r["view"] != e.view or not r["media"]["video"].endswith(e.video))
            scores[r["episode_id"]] = r.get("score")
    assert bad == 0, f"{tag}/{j}: {bad} rows scored a video other than the index's"
    n = shards["n_shards"]
    status = "complete" if len(done) == n else ("not run" if not done else "partial")
    return scores, {"status": status, "shards_done": len(done), "n_shards": n,
                    "rows_view_checked": checked, "rows_wrong_view": bad}


def rates(sc: dict, ids: set[str]) -> dict:
    present = [e for e in ids if e in sc]
    ok = sum(sc[e] is not None for e in present)
    return {"n_episodes": len(ids), "n_scored_rows": len(present), "n_parsed": ok,
            "n_unscored": len(ids) - len(present), "n_unparsed": len(present) - ok,
            "parse_rate": ok / len(present) if present else None}


def changed_share(a: dict, b: dict, ids) -> dict:
    both = [e for e in ids if a.get(e) is not None and b.get(e) is not None]
    n = sum(a[e] != b[e] for e in both)
    return {"n_both_scored": len(both), "n_changed": n,
            "share_changed": n / len(both) if both else None}


def load(j: str, standin: bool) -> tuple[dict, dict]:
    v0, _ = C.arm_scores(CAMPAIGN.get(j, "full-2026-08"), j, "video")
    allep = set(v0)
    swap = {e.episode_id for e in read_index("c2-v1")[0]}
    if standin:
        fake = RC.read_scores(STANDIN[j])
        st_ok = {"status": "complete", "standin": True}
        runs = {"c2-v0": (fake, st_ok), "c2-v1": (fake, st_ok), "c2-v2": (fake, st_ok)}
    else:
        runs = {t: run_scores(t, j) for t in ("c2-v0", "c2-v1", "c2-v2")}
    v0r, v1raw, v2 = (runs[t][0] for t in ("c2-v0", "c2-v1", "c2-v2"))
    if j == "llmv_qwen35_9b" and runs["c2-v0"][1]["status"] != "complete":
        comp_name, comp = "V0", v0
    else:
        comp_name, comp = "V0r", v0r
    v1 = {e: (v1raw.get(e) if e in swap else comp.get(e)) for e in allep}
    v3 = {}
    for e in allep:
        xs = [comp.get(e), v2.get(e)] + ([v1raw.get(e)] if e in swap else [])
        v3[e] = None if any(x is None for x in xs) else sum(xs) / len(xs)
    det = set(np.random.default_rng(DET_SEED).choice(sorted(allep), DET_N, replace=False))
    info = {"comparator": comp_name,
            "runs": {t: r[1] for t, r in runs.items()},
            "rates": {"V0": rates(v0, allep), "comparator": rates(comp, allep),
                      "V1_rescored": rates(v1raw, swap), "V2": rates(v2, allep),
                      "V3": rates(v3, allep)},
            "episode_scores_changed": {
                "V1_vs_comparator_on_1826_rescored": changed_share(comp, v1raw, swap),
                "V2_vs_comparator": changed_share(comp, v2, allep),
                "V0r_vs_V0_all": changed_share(v0, v0r, allep),
                "V0r_vs_V0_random300": changed_share(v0, v0r, det)}}
    comp_ok = (info["rates"]["comparator"]["parse_rate"] or 0) >= 0.95
    status = {"V1": runs["c2-v1"][1]["status"], "V2": runs["c2-v2"][1]["status"]}
    status["V3"] = "complete" if status["V1"] == status["V2"] == "complete" else "partial"
    comp_complete = comp_name == "V0" or runs["c2-v0"][1]["status"] == "complete"
    info["classifiable"] = {}
    for v, key in (("V1", "V1_rescored"), ("V2", "V2"), ("V3", "V3")):
        pr = info["rates"][key]["parse_rate"] or 0
        info["classifiable"][v] = bool(comp_ok and comp_complete and pr >= 0.95
                                       and status[v] == "complete")
    info["variant_status"] = status
    return {"comparator": comp, "V1": v1, "V2": v2, "V3": v3, "V0": v0}, info


def pick_noise(j: str) -> dict:
    f = HERE / "sim_parts" / f"{j}.json"
    if not f.is_file():
        return {}
    d = json.loads(f.read_text())["cohorts"]
    return {c: d[c][f"{j}/video"]["null_0.15"]["p_view_changes_pick"] for c in d}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="*", default=JUDGES)
    ap.add_argument("--draws", type=int, default=C.N_BOOTSTRAP)
    ap.add_argument("--standin", action="store_true")
    a = ap.parse_args()
    out_dir = HERE / "_dryrun" if a.standin else HERE
    out_dir.mkdir(exist_ok=True)
    t0 = time.time()
    st, scores = C.load_sessions(), C1.load_scores()
    matched, _ = C1.matched_sessions(st, scores)
    cohorts = {"matched": matched, "both_exteriors": matched & K.both_ext_sessions()}
    human = {HUMAN: scores[HUMAN]}
    cc_path = C2RUNS / "control_check.json"
    cc = json.loads(cc_path.read_text()) if cc_path.is_file() else {}
    read = {"draws": a.draws, "standin": a.standin, "cohort_sizes":
            {c: len(v) for c, v in cohorts.items()}, "headline_cells": HEADLINE,
            "pick_noise_max": PICK_NOISE_MAX, "judges": {}}
    for j in a.judges:
        if a.standin and j not in STANDIN:
            continue
        if cc.get(j, {}).get("pipeline_stop") and not a.standin:
            read["judges"][j] = {"status": "pipeline stop (rule 3a)", "control": cc[j]}
            continue
        var, info = load(j, a.standin)
        if all(r.get("status") == "not run" for r in info["runs"].values()):
            read["judges"][j] = {"status": "not run", "info": info}
            print(j, "not run", flush=True)
            continue
        info["control"] = cc.get(j)
        noise = pick_noise(j)
        res = {"status": "read", "info": info, "pick_noise_p015": noise, "cohorts": {}}
        main_vars = {k: var[k] for k in ("comparator", "V1", "V2", "V3")}
        for c, ids in cohorts.items():
            r = K.compare(st, main_vars, "comparator", ids, n_draws=a.draws, human_arms=human)
            for v, p in r["paired_vs_base"].items():
                p["headline"] = HEADLINE[v] == c
                p["classifiable"] = info["classifiable"][v]
                p["pick_class_uninformative"] = noise.get(c, 1.0) > PICK_NOISE_MAX
            if info["comparator"] == "V0r":     # hardware noise floor: V0r against V0
                r["hardware_floor"] = K.compare(
                    st, {"V0": var["V0"], "V0r": var["comparator"]}, "V0", ids,
                    n_draws=a.draws)["paired_vs_base"]["V0r"]
            res["cohorts"][c] = r
            print(j, c, r["n_sessions"], f"{time.time() - t0:.0f}s", flush=True)
        read["judges"][j] = res
    ps = {f"{j}|{v}": r["cohorts"][HEADLINE[v]]["paired_vs_base"][v]["dagreement_p_boot"]
          for j, r in read["judges"].items() if r.get("status") == "read"
          for v in HEADLINE if r["info"]["classifiable"][v]}
    read["holm_headline_agreement"] = {"raw_p": ps, "holm_p": K.holm(ps) if ps else {}}
    read["seconds"] = time.time() - t0
    (out_dir / "readout_camera2.json").write_text(json.dumps(read, indent=1) + "\n")
    print("wrote", out_dir / "readout_camera2.json")


if __name__ == "__main__":
    main()
