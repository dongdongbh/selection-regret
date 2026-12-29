"""The paper's audit on the API judges' per-episode scores.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python scripts/apijudge/aggregate_apijudge.py \\
        --judge gpt6_astra=runs/apijudge-2026-11/full/gpt6_astra/video \\
        --repeat gpt6_astra=runs/apijudge-2026-11/repeat/gpt6_astra/video \\
        [--judge ... --repeat ...] [--draws 10000] --out <dir>

Nothing statistical is new.  Per judge and cohort (own = sessions it scored,
matched = the paper's 2,498 sessions every evaluator scored, from
`c1_selection.matched_sessions`):
  * `report_card.cohort_card`: tau with its paired session interval, pick, winner
    agreement, resampled regret, tie rate, pairwise accuracy, under c1's six targets;
  * `c9_decision.frozen_stats` on the session target: the pick fixed from all the
    data, its regret against the reference's winner in each of the same draws.
Plus the parse rate, the repeat-run noise floor (share of changed scores on the
64 episodes of shard 1, the paper's convention), input-identity checks against
the InternVL3-8B campaign (prompt hash, frame indices, pixel hash) and spend.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "review4"))

import report_card as RC               # noqa: E402  (puts review3 / review2 on the path)
import c9_decision as C9               # noqa: E402
from report_card import C, C1, K       # noqa: E402
from robojudge.judge import aggregate as aggmod   # noqa: E402
from robojudge.judge import prompts as promptmod  # noqa: E402
from robojudge.judge.episodes import read_index   # noqa: E402
from robojudge.judge.spec import load_prompt, load_roster  # noqa: E402

INTERNVL = REPO / "runs/judge/full-2026-08/internvl3_8b/video"
INDEX = REPO / "runs/judge/2026-08-08/index"
N_EPISODES, N_MATCHED, N_SHARDS = 5106, 2498, 80


def rows_by_episode(d: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(d.glob("shard-*/scores.jsonl")):
        if not (p.parent / "manifest.json").is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["episode_id"]] = r          # last row wins, as in the campaign
    return out


def frozen(scores, tab, n_draws) -> dict:
    """c9's frozen-choice regret on the session target of one cohort."""
    spec = C.ArmSpec("x", C.arm_preferences(scores, tab), {})
    g = C.group_bootstrap(tab.human(), [spec], n_draws=n_draws)
    out = C9.frozen_stats(g.human_draws, int(np.argmax(g.arm_point["x"])))
    out["n_sessions"] = g.n_sessions
    return out


def identity_checks(rows: dict[str, dict]) -> dict:
    ref = rows_by_episode(INTERNVL)
    _, generic_sha = load_prompt("generic_progress_v1")
    common = [e for e in rows if e in ref and rows[e].get("media")]
    same_px = sum(rows[e]["media"]["pixels_sha256"] == ref[e]["media"]["pixels_sha256"]
                  for e in common)
    same_idx = sum(rows[e]["media"]["sampled_indices"] == ref[e]["media"]["sampled_indices"]
                   for e in common)
    prompts = collections.Counter(str(r["extra"].get("prompt_sha256")) for r in rows.values()
                                  if r.get("extra"))
    # the rendered text itself: rebuilt from the roster spec, compared by hash
    spec = load_roster().get("internvl3_8b")
    eps = {e.episode_id: e for e in read_index(INDEX)[0]}
    text_rows = [e for e in rows if (rows[e].get("extra") or {}).get("user_text_sha256")]
    same_text = sum(hashlib.sha256(promptmod.build(
        spec, eps[e], "video", frames=[None] * spec.n_frames).user_text.encode()).hexdigest()
        == rows[e]["extra"]["user_text_sha256"] for e in text_rows)
    return {"episodes_compared_with_internvl3": len(common),
            "pixels_sha256_identical": same_px, "frame_indices_identical": same_idx,
            "prompt_sha256_counts": dict(prompts),
            "rows_with_user_text_sha256": len(text_rows),
            "user_text_sha256_identical_to_rebuilt": same_text,
            "prompt_sha256_expected_generic_progress_v1": generic_sha}


def noise_floor(full: dict[str, dict], rep: dict[str, dict]) -> dict:
    ids = sorted(rep)
    both = [e for e in ids if e in full and full[e].get("score") is not None
            and rep[e].get("score") is not None]
    changed = [e for e in ids if e in full and full[e].get("score") != rep[e].get("score")]
    trans = collections.Counter(f"{full[e].get('score')}->{rep[e].get('score')}"
                                for e in changed)
    return {"n_repeat_episodes": len(ids), "n_both_scored": len(both),
            "n_changed": len(changed),
            "share_changed": len(changed) / len(ids) if ids else None,
            "n_identical": len(ids) - len(changed), "transitions": dict(trans)}


def parse_block(rows: dict[str, dict]) -> dict:
    st = collections.Counter(r.get("parse_status") for r in rows.values())
    scored = sum(r.get("score") is not None for r in rows.values())
    ex = [r.get("extra") or {} for r in rows.values()]
    return {"n_rows": len(rows), "n_scored": scored, "parse_status_counts": dict(st),
            "finish_counts": dict(collections.Counter(str(x.get("finish")) for x in ex)),
            "block_counts": dict(collections.Counter(str(x.get("block")) for x in ex)),
            "parse_rate_of_5106": scored / N_EPISODES,
            "score_counts": dict(collections.Counter(
                str(r.get("score")) for r in rows.values()))}


def spend(d: Path) -> dict:
    """Billed USD of this judge in every tag under runs/apijudge-2026-11."""
    judge, root = d.parent.name, d.parents[2]
    per_tag = {}
    for p in sorted(root.glob(f"*/{judge}/video/shard-*/scores.jsonl")):
        tag = p.parents[3].name
        c = sum(json.loads(l).get("extra", {}).get("cost_usd", 0.0)
                for l in p.read_text().splitlines() if l.strip())
        per_tag[tag] = per_tag.get(tag, 0.0) + c
    return {"usd_by_tag": {k: round(v, 4) for k, v in per_tag.items()},
            "usd_total": round(sum(per_tag.values()), 4)}


def summary(card: dict, fz: dict) -> dict:
    s = card["schemes"]["session"]
    return {"n_sessions": card["n_sessions"], "tau": s["tau"], "tau_ci": s["tau_ci"],
            "tau_perm_p_one_sided": card["tau_perm_p_one_sided"],
            "pick": s["point_top1"], "pick_reference_rank": s["point_human_rank_of_pick"],
            "pick_is_reference_winner": s["point_human_rank_of_pick"] == 1,
            "winner_agreement": {sc: a["p_agree"] for sc, a in card["schemes"].items()},
            "resampled_regret_mean": s["regret_mean"], "resampled_regret_ci": s["regret_ci"],
            "frozen_regret_mean": fz["regret_mean"], "frozen_regret_ci": fz["regret_ci"],
            "frozen_p_ref_winner_is_pick": fz["p_ref_winner_is_pick"],
            "tie_rate": card["tie_rate"], "accuracy_ties_half": card["accuracy_ties_half"],
            "accuracy_ci": card["accuracy_ci"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--judge", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--repeat", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--draws", type=int, default=C.N_BOOTSTRAP)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    C.check_tau_matches_scipy()
    t0 = time.time()

    st = C.load_sessions()
    units = K.unit_maps(st)
    dom_rater, _ = collections.Counter(units["rater"].values()).most_common(1)[0]
    matched, _ = C1.matched_sessions(st, C1.load_scores())
    assert len(matched) == N_MATCHED, len(matched)
    matched_ids = {f"{s}:{x}" for s in matched for x in "AB"}
    th0 = RC.frozen_theta()
    repeats = dict(a.split("=", 1) for a in args.repeat)

    out = {"meta": {"n_draws": args.draws, "seed": C.SEED, "n_matched_sessions": len(matched),
                    "schemes": RC.SCHEMES, "inputs": {}}, "judges": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in args.judge:
        name, d = spec.split("=", 1)
        d = Path(d)
        shards = sorted(d.glob("shard-*"))
        complete = [s for s in shards if (s / "manifest.json").is_file()]
        rows = rows_by_episode(d)
        scores = RC.read_scores(d)
        out["meta"]["inputs"][name] = {"scores": str(d), "scores_sha256": RC.sha256(d),
                                       "shards_found": len(shards),
                                       "shards_complete": len(complete)}
        card = {"meta": {"name": name, "n_draws": args.draws, "seed": C.SEED,
                         "schemes": RC.SCHEMES, "mean_score_schemes": RC.MEAN_SCHEMES,
                         "deltas": C1.DELTAS}}
        for cohort, sc in (("own", scores),
                           ("clean", aggmod.restrict_scores(scores, matched_ids))):
            c = RC.cohort_card(sc, st, units, dom_rater, args.draws)
            g = C.group_bootstrap(st.human(), [C.ArmSpec("x", aggmod.induce_preferences(
                sc, st.triples), {})], n_draws=0)
            c["tau_vs_frozen_point"] = float(C.tau_rows(th0, g.arm_point["x"])[0])
            card[cohort] = c
        tab_own = C1.A3.subset(st, set(C.arm_preferences(scores, st).session_ids))
        tab_m = C1.A3.subset(st, matched & set(tab_own.session_ids))
        fz = {"own": frozen(scores, tab_own, args.draws),
              "matched": frozen(scores, tab_m, args.draws)}
        # the card's "clean" slot holds the matched cohort; say so in the rendered card
        md = RC.render(name, card).replace("Clean cohort (`--clean-ids` episodes only)",
                                           "Matched cohort (the paper's 2,498 sessions)")
        (args.out / f"card_{name}.md").write_text(md + "\n")
        (args.out / f"card_{name}.json").write_text(
            json.dumps(card, indent=1, default=C._jsonable) + "\n")
        j = {"parse": parse_block(rows), "shards_complete": len(complete),
             "own": summary(card["own"], fz["own"]),
             "matched": summary(card["clean"], fz["matched"]),
             "frozen_full": fz, "identity": identity_checks(rows), "spend": spend(d),
             "model_versions_returned": dict(collections.Counter(
                 str((r.get("extra") or {}).get("model_version")) for r in rows.values()))}
        n_m = j["matched"]["n_sessions"]
        if n_m < N_MATCHED:
            # the judge left matched sessions unscored: InternVL3-8B on the same sessions
            ivl = RC.read_scores(INTERNVL)
            keep = {f"{s}:{x}" for s in tab_m.session_ids for x in "AB"}
            ivl_m = aggmod.restrict_scores(ivl, keep)
            j["internvl3_8b_on_same_matched_sessions"] = summary(
                RC.cohort_card(ivl_m, st, units, dom_rater, args.draws),
                frozen(ivl_m, tab_m, args.draws))
        if name in repeats:
            j["noise_floor_repeat"] = noise_floor(rows, rows_by_episode(Path(repeats[name])))
            out["meta"]["inputs"][name]["repeat"] = repeats[name]
        out["judges"][name] = j
        print(f"[apijudge-agg] {name} done {time.time() - t0:.0f}s", flush=True)
    out["meta"]["seconds"] = time.time() - t0
    (args.out / "readout_apijudge.json").write_text(
        json.dumps(out, indent=1, default=C._jsonable) + "\n")
    print(f"[apijudge-agg] wrote {args.out / 'readout_apijudge.json'}")


if __name__ == "__main__":
    main()
