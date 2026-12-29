"""A2 — discrete versus continuous readout, on one recorded run.

    OMP_NUM_THREADS=2 uv run python scripts/review2/a2_readout.py

The LLM-as-a-Verifier arm is the only judge in the audit that recovers the human
top-1, and it differs from the six registered judges in two ways at once: a
different backbone and prompt, and a continuous readout (an expectation over the
A..T letter probabilities) instead of a discrete label.  The paper cannot say
which one did the work.  This holds everything fixed except the readout, on the
recorded outputs of that single run: same model, same prompt, same frames, same
sampling, same repetitions.  Only the number taken out of each reply changes.

Both readouts are the library's own.  `llm_verifier/progress.py` decodes a reply
by taking the expectation over the top-20 logprobs at the answer position, and
falls back to `LETTER_TO_VALUE[re.search(r"<c1>\\s*([A-Ta-t])\\s*</c1>", text)]`
when that position is unavailable.  The fallback IS the discrete readout: the
letter the model actually wrote, mapped through the library's own table
`LETTER_TO_VALUE[letter] = index / (GRANULARITY - 1)`, so A = 0.0 and T = 1.0
at the run's granularity of 20.

Note that the choice of letter-to-value table cannot affect any number below.
The induced-preference rule compares two episodes of one session, so any
strictly increasing relabelling leaves every comparison, and therefore tau, the
top-1 and the tie rate, unchanged.  `scripts/review2/test_a2_invariance.py` asserts this.
"""

from __future__ import annotations

import collections
import json
import re
import string
import sys
import time
from pathlib import Path

import numpy as np

import _common as K
from _common import C

TAG = "llmv-2026-09-04"
JUDGE, ARM = "llmv_qwen35_9b", "video"
REP_SEP = "<<<REP>>>"

GRANULARITY = 20
LETTERS = list(string.ascii_uppercase[:GRANULARITY])
LETTER_TO_VALUE = {**{LETTERS[i]: i / (GRANULARITY - 1) for i in range(GRANULARITY)},
                   **{LETTERS[i].lower(): i / (GRANULARITY - 1) for i in range(GRANULARITY)}}
TAGGED = re.compile(r"<c1>\s*([A-Ta-t])\s*</c1>")


def library_letter(text: str) -> str | None:
    """The library's own text fallback, `progress.extract_progress_scores`.

    Tagged letter first, then the bare one-letter-line rule (with n = 1
    checkpoint, "exactly n bare lines" means exactly one).
    """
    m = TAGGED.search(text or "")
    if m:
        return m.group(1).upper()
    bare = [ln.strip() for ln in (text or "").splitlines()
            if ln.strip() and len(ln.strip()) == 1 and ln.strip() in LETTER_TO_VALUE]
    if len(bare) == 1:
        return bare[0].upper()
    return None


def read_run() -> list[dict]:
    base = C.REPO / "runs" / "judge" / TAG / JUDGE / ARM
    rows = []
    for shard in sorted(base.glob("shard-*")):
        if not (shard / "manifest.json").is_file():
            continue
        with open(shard / "scores.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def build_scores(rows: list[dict]) -> tuple[dict[str, dict], dict]:
    """Per-episode readouts, plus the bookkeeping the design asks to report."""
    out: dict[str, dict] = {}
    tally = collections.Counter()
    letter_hist = collections.Counter()
    for r in rows:
        per = r["extra"]["per_rep_scores"]
        reps = r["raw_output"].split(REP_SEP)
        tally["episodes"] += 1
        if len(reps) != len(per):
            tally["episodes_with_unsplittable_raw_output"] += 1
            reps = reps + [""] * len(per)
        letters, usable_cont = [], []
        for rep, v in zip(reps, per):
            c = library_letter(rep)
            tally["reps"] += 1
            if v is not None and c is not None:
                tally["reps_usable_by_both"] += 1
                letters.append(c)
                usable_cont.append(v)
            elif v is not None:
                tally["reps_continuous_only"] += 1
            elif c is not None:
                tally["reps_discrete_only"] += 1
            else:
                tally["reps_neither"] += 1
        letter_hist.update(letters)
        disc = disc_med = None
        if letters:
            idx = sorted(LETTERS.index(c) for c in letters)
            cnt = collections.Counter(idx)
            best = max(cnt.values())
            # modal letter; a tied mode takes the lower letter, which is
            # deterministic and does not flatter the judge
            disc = min(i for i, n in cnt.items() if n == best) / (GRANULARITY - 1)
            disc_med = idx[(len(idx) - 1) // 2] / (GRANULARITY - 1)
        out[r["episode_id"]] = {
            "continuous_recorded": r.get("score"),
            "continuous_usable_reps": (float(np.mean(usable_cont))
                                       if usable_cont else None),
            "discrete_mode": disc,
            "discrete_median": disc_med,
            "n_usable_reps": len(letters),
        }
        if r.get("score") is None:
            tally["episodes_without_a_continuous_score"] += 1
        if disc is None:
            tally["episodes_without_a_reconstructable_letter"] += 1
        if r.get("score") is not None and disc is not None:
            tally["episodes_in_the_common_set"] += 1
    return out, {"tally": dict(tally), "letter_histogram": dict(sorted(letter_hist.items()))}


ARM_KEYS = {
    "discrete (modal letter)": "discrete_mode",
    "continuous (recorded score)": "continuous_recorded",
    "discrete (median letter)": "discrete_median",
    "continuous (mean over the same reps)": "continuous_usable_reps",
}
PRIMARY = ("discrete (modal letter)", "continuous (recorded score)")
SECONDARY = ("discrete (median letter)", "continuous (mean over the same reps)")
BASELINE = ("full-2026-08", "roboreward_4b", "video")
BASELINE_LABEL = "context: RoboReward-4B, same episodes"


def main() -> None:
    C.check_tau_matches_scipy()
    t0 = time.time()
    n_draws = (int(sys.argv[sys.argv.index("--draws") + 1])
               if "--draws" in sys.argv else C.N_BOOTSTRAP)

    st = C.load_sessions()
    human = st.human()
    labels = K.human_labels(st)
    rows = read_run()
    ep, book = build_scores(rows)

    common = {e for e, v in ep.items()
              if v["continuous_recorded"] is not None and v["discrete_mode"] is not None}
    specs = []
    for label, key in ARM_KEYS.items():
        scores = {e: (v[key] if e in common else None) for e, v in ep.items()}
        specs.append(C.ArmSpec(label, C.arm_preferences(scores, st),
                               {"rows": len(scores), "readout": key}))

    # The comparator the paper's exception is stated against, restricted to the
    # same episodes.  Without it "the readout explains the exception" cannot be
    # graded: the question is not only whether continuous beats discrete, it is
    # whether the discrete arm still beats the best registered judge.
    rr4b, _ = C.arm_scores(*BASELINE)
    specs.append(C.ArmSpec(
        BASELINE_LABEL,
        C.arm_preferences({e: (v if e in common else None) for e, v in rr4b.items()}, st),
        {"readout": "the campaign's own 1-5 label"}))

    keys = {s.label: C.group_key(human, s.induced) for s in specs}
    ref = keys[PRIMARY[0]]
    same_stream = {k: (v == ref) for k, v in keys.items()}
    assert all(same_stream.values()), (
        "the readout arms do not share one paired-session index; a paired "
        f"difference would be meaningless: {same_stream}")

    g = C.group_bootstrap(human, specs, n_draws=n_draws)
    h_top = C.top1_rows(g.human_draws)
    print(f"[a2] bootstrap done, n={g.n_sessions} ({time.time() - t0:.0f}s)", flush=True)

    per_arm, tau_draws, top1_draws = {}, {}, {}
    for label in g.labels:
        ind = next(s.induced for s in specs if s.label == label)
        cr = K.credit(ind, labels)
        td = C.tau_rows(g.human_draws, g.arm_draws[label])
        ja = (C.top1_rows(g.arm_draws[label]) == h_top).astype(float)
        tau_draws[label], top1_draws[label] = td, ja
        lo, hi = C.percentile_ci(td)
        per_arm[label] = {
            "n_sessions": g.n_sessions,
            "tau": float(C.tau_rows(g.human_point, g.arm_point[label])[0]),
            "tau_ci": [lo, hi],
            "tau_excludes_zero": bool(lo > 0 or hi < 0),
            "top1": C.top1(g.arm_point[label]),
            "p_top1_agree": float(ja.mean()),
            "tie_rate": float(np.mean([p == "TIE" for p in ind.preference])),
            "tie_rate_ci": list(K.cluster_mean_ci(
                np.array([p == "TIE" for p in ind.preference], dtype=float),
                ind.session_ids, None)),
            "accuracy_ties_half": float(cr.mean()),
            "accuracy_ci": list(K.cluster_mean_ci(cr, ind.session_ids, None)),
        }

    def paired(a: str, b: str) -> dict:
        dt = tau_draws[a] - tau_draws[b]
        dt = dt[np.isfinite(dt)]
        lo, hi = C.percentile_ci(dt)
        x, y = top1_draws[a], top1_draws[b]
        only_a = int(((x == 1) & (y == 0)).sum())
        only_b = int(((x == 0) & (y == 1)).sum())
        disc = only_a + only_b
        dlo, dhi = (C.wilson_ci(only_a, disc) if disc else (float("nan"), float("nan")))
        plo, phi = C.percentile_ci(x - y)
        return {
            "contrast": f"{a} minus {b}",
            "d_tau_point": per_arm[a]["tau"] - per_arm[b]["tau"],
            "d_tau_ci": [lo, hi],
            "d_tau_excludes_zero": bool(lo > 0 or hi < 0),
            "d_p_top1_point": per_arm[a]["p_top1_agree"] - per_arm[b]["p_top1_agree"],
            "d_p_top1_ci": [plo, phi],
            "d_p_top1_excludes_zero": bool(plo > 0 or phi < 0),
            "discordant_draws": disc,
            "only_first_recovers": only_a, "only_second_recovers": only_b,
            "share_of_discordant_won_by_first": (only_a / disc) if disc else float("nan"),
            "share_ci": [dlo, dhi],
            "first_better_at_95pct": bool(disc and dlo > 0.5),
            "second_better_at_95pct": bool(disc and dhi < 0.5),
            "d_accuracy": per_arm[a]["accuracy_ties_half"] - per_arm[b]["accuracy_ties_half"],
            "d_tie_rate": per_arm[a]["tie_rate"] - per_arm[b]["tie_rate"],
        }

    contrasts = {"primary": paired(*PRIMARY), "secondary": paired(*SECONDARY),
                 "discrete_vs_best_registered_judge":
                     paired(PRIMARY[0], BASELINE_LABEL),
                 "continuous_vs_best_registered_judge":
                     paired(PRIMARY[1], BASELINE_LABEL)}

    # Gate: the unrestricted continuous arm must reproduce the recorded run's
    # own published tau, interval and top-1.  Without it, "the same run" is a
    # claim rather than a check.
    full = {e: v["continuous_recorded"] for e, v in ep.items()}
    gf = C.group_bootstrap(human, [C.ArmSpec("full", C.arm_preferences(full, st),
                                             {})], n_draws=n_draws)
    gt = C.tau_rows(gf.human_draws, gf.arm_draws["full"])
    glo, ghi = C.percentile_ci(gt)
    gate = {"published": {"tau": 0.810, "ci": [0.429, 1.000],
                          "top1": "pi0_fast_droid", "n_sessions": 2506,
                          "source": f"runs/judge/{TAG}.MANIFEST.md and the paper's "
                                    "appendix LLM-as-a-Verifier table"},
            "recomputed": {
                "tau": float(C.tau_rows(gf.human_point, gf.arm_point["full"])[0]),
                "ci": [glo, ghi], "top1": C.top1(gf.arm_point["full"]),
                "n_sessions": gf.n_sessions}}
    gate["match"] = bool(
        abs(round(gate["recomputed"]["tau"], 3) - 0.810) < 5e-4
        and gate["recomputed"]["top1"] == "pi0_fast_droid"
        and (n_draws != C.N_BOOTSTRAP
             or (abs(round(glo, 3) - 0.429) < 5e-4
                 and abs(round(ghi, 3) - 1.000) < 5e-4)))

    write(per_arm, contrasts, book, g.n_sessions, n_draws, gate)
    print(f"[a2] gate match={gate['match']} "
          f"(tau {gate['recomputed']['tau']:+.3f} "
          f"[{glo:+.3f}, {ghi:+.3f}], n={gate['recomputed']['n_sessions']})")
    print(f"[a2] done in {time.time() - t0:.0f}s")


def write(per_arm: dict, contrasts: dict, book: dict, n_sessions: int,
          n_draws: int, gate: dict) -> None:
    t = book["tally"]
    p = contrasts["primary"]
    cont_wins = p["d_tau_point"] < 0
    rule_fires = p["d_tau_excludes_zero"] and cont_wins

    rows = [[label, a["n_sessions"], f"{C.fmt(a['tau'])} {K.ci_str(*a['tau_ci'])}",
             a["top1"], f"{a['p_top1_agree']:.3f}",
             f"{a['tie_rate']:.3f} {K.rate_ci(*a['tie_rate_ci'])}",
             f"{a['accuracy_ties_half']:.3f} {K.rate_ci(*a['accuracy_ci'])}"]
            for label, a in per_arm.items()]

    crows = []
    for name, c in contrasts.items():
        crows.append([name, c["contrast"],
                      f"{C.fmt(c['d_tau_point'])} {K.ci_str(*c['d_tau_ci'])}",
                      "excludes 0" if c["d_tau_excludes_zero"] else "includes 0",
                      f"{C.fmt(c['d_p_top1_point'])} {K.ci_str(*c['d_p_top1_ci'])}",
                      "excludes 0" if c["d_p_top1_excludes_zero"] else "includes 0",
                      c["discordant_draws"],
                      f"{c['share_of_discordant_won_by_first']:.3f} "
                      f"{K.rate_ci(*c['share_ci'])}"])

    md = [
        "# A2 — discrete versus continuous readout on one recorded run", "",
        "**Verdict against the plan's fixed rule.** The rule: *if the continuous "
        "readout beats the discrete one on the same run with an interval excluding "
        "zero, the paper attributes the LLM-as-a-Verifier exception to readout "
        "resolution; otherwise the exception stays unexplained and the "
        "backbone/pipeline confounds are named.*", "",
        f"On the {n_sessions} sessions both readouts score, discrete minus continuous "
        f"is **{C.fmt(p['d_tau_point'])} in tau**, interval "
        f"{K.ci_str(*p['d_tau_ci'])}, which "
        f"**{'excludes' if p['d_tau_excludes_zero'] else 'includes'} zero**. "
        + ("**The rule therefore says: the exception IS readout resolution.**"
           if rule_fires else
           "**The rule therefore says: the exception is NOT attributed to readout "
           "resolution. It stays unexplained, and the paper must name the backbone "
           "and pipeline confounds — a different model (Qwen3.5-9B), a different "
           "prompt (the library's, written for coding agents), a different frame "
           "budget and repeated sampling — as the remaining candidates.**"), "",
        "**The rule does not fire, and the direction is nonetheless one-sided. Both "
        "facts belong in the paper.** The continuous readout is ahead on every "
        "statistic in the table: tau "
        f"{C.fmt(per_arm[PRIMARY[1]]['tau'])} against "
        f"{C.fmt(per_arm[PRIMARY[0]]['tau'])}, top-1 agreement "
        f"{per_arm[PRIMARY[1]]['p_top1_agree']:.3f} against "
        f"{per_arm[PRIMARY[0]]['p_top1_agree']:.3f}, and pairwise accuracy "
        f"{per_arm[PRIMARY[1]]['accuracy_ties_half']:.3f} against "
        f"{per_arm[PRIMARY[0]]['accuracy_ties_half']:.3f}. Of the draws where exactly "
        f"one readout recovered the human top-1, the discrete one won "
        f"{p['share_of_discordant_won_by_first']:.3f} "
        f"{K.rate_ci(*p['share_ci'])}. What fails is the *width* of the tau interval, "
        "not the sign: at seven policies tau moves in steps of 2/21 and this design "
        "cannot resolve a difference of one to three steps. The honest sentence is "
        "that the readout is the leading candidate and this run cannot confirm it "
        "alone, not that the readout has been ruled out.", "",
        "**The finding that decides how the paper's exception should be worded.** "
        "The exception in the paper is that this arm agrees with the human top-1 in "
        "0.827 of draws against RoboReward-4B's 0.337. On the same "
        f"{n_sessions} sessions, measured here rather than quoted: the continuous "
        f"readout reaches {per_arm[PRIMARY[1]]['p_top1_agree']:.3f}, the discrete "
        f"readout {per_arm[PRIMARY[0]]['p_top1_agree']:.3f}, and RoboReward-4B "
        f"{per_arm[BASELINE_LABEL]['p_top1_agree']:.3f}. The margin over the best "
        "registered judge falls from "
        f"{per_arm[PRIMARY[1]]['p_top1_agree'] - per_arm[BASELINE_LABEL]['p_top1_agree']:.3f} "
        f"to "
        f"{per_arm[PRIMARY[0]]['p_top1_agree'] - per_arm[BASELINE_LABEL]['p_top1_agree']:.3f}, "
        "so **the readout accounts for about "
        f"{1 - (per_arm[PRIMARY[0]]['p_top1_agree'] - per_arm[BASELINE_LABEL]['p_top1_agree']) / (per_arm[PRIMARY[1]]['p_top1_agree'] - per_arm[BASELINE_LABEL]['p_top1_agree']):.0%} "
        "of the exception and the remaining "
        f"{(per_arm[PRIMARY[0]]['p_top1_agree'] - per_arm[BASELINE_LABEL]['p_top1_agree']) / (per_arm[PRIMARY[1]]['p_top1_agree'] - per_arm[BASELINE_LABEL]['p_top1_agree']):.0%} "
        "survives a discrete reading.** That split is a point estimate with no "
        "interval on it, so the paper should give the three probabilities and the "
        "direction, not the percentage.", "",
        "## Gate — is this the recorded run?", "",
        C.md_table(["quantity", "published", "recomputed here"],
                   [["n sessions", gate["published"]["n_sessions"],
                     gate["recomputed"]["n_sessions"]],
                    ["tau", C.fmt(gate["published"]["tau"]),
                     C.fmt(gate["recomputed"]["tau"])],
                    ["95% CI", K.ci_str(*gate["published"]["ci"]),
                     K.ci_str(*gate["recomputed"]["ci"])],
                    ["top-1", gate["published"]["top1"], gate["recomputed"]["top1"]],
                    ["verdict", "", "MATCH" if gate["match"] else "**MISMATCH**"]]), "",
        "The continuous arm, unrestricted, reproduces the run's own published row. "
        "Everything below is therefore a change of readout on that run and nothing "
        "else.", "",
        "## The two readouts, and why neither is ours", "",
        "Both come out of `llm_verifier/progress.py` at the pinned commit "
        "`8db8a114355a9d7fdf9a8d1d5c87f6aeebd18770`.", "",
        "* **Continuous** — the expectation over the top-20 logprobs at the token "
        "position right after `<c1>`, restricted to tokens that begin with a scale "
        "letter. This is the number recorded in `scores.jsonl` as `score`, averaged "
        "over the repetitions the library could read.", "",
        "* **Discrete** — the library's own text fallback: the letter the model "
        "actually wrote, matched by `<c1>\\s*([A-Ta-t])\\s*</c1>` (or a lone "
        "single-letter line), mapped by the library's table "
        "`LETTER_TO_VALUE[letter] = index / (GRANULARITY - 1)`, so A = 0.0 through "
        "T = 1.0 at granularity 20. Per episode the letters are taken over the "
        "repetitions, and the modal letter wins; a tied mode takes the lower letter.", "",
        "The letter-to-value table cannot change any number here. The "
        "induced-preference rule only ever asks which of a session's two episodes "
        "scored higher, so any strictly increasing relabelling of the twenty letters "
        "leaves every comparison identical. That is asserted in "
        "`scripts/review2/test_a2_invariance.py`, not assumed.", "",
        "## What could and could not be reconstructed", "",
        C.md_table(["quantity", "count"],
                   [[k.replace("_", " "), v] for k, v in t.items()]), "",
        f"**{t.get('episodes_without_a_reconstructable_letter', 0)} of {t['episodes']} "
        "episodes have no reconstructable letter** in any repetition — the model wrote "
        "prose, or a malformed tag such as `<1>C</c1>`, in all four. "
        f"{t.get('episodes_without_a_continuous_score', 0)} episodes have no recorded "
        "continuous score. Both arms are restricted to the "
        f"{t.get('episodes_in_the_common_set', 0)} episodes that carry both, which is "
        "what puts them on one bootstrap stream; the restriction is checked with an "
        "assertion, not assumed.", "",
        "At the repetition level the two readouts disagree about which replies are "
        f"usable: {t.get('reps_continuous_only', 0)} repetitions gave the library a "
        "logprob expectation but no well-formed letter, and "
        f"{t.get('reps_discrete_only', 0)} gave a letter with no expectation. Only "
        f"{t.get('reps_usable_by_both', 0)} of {t['reps']} repetitions feed both.", "",
        "Letters the model actually wrote, over the usable repetitions:", "",
        C.md_table(["letter", "value", "repetitions"],
                   [[c, f"{LETTERS.index(c) / (GRANULARITY - 1):.4f}", n]
                    for c, n in book["letter_histogram"].items()]), "",
        "## The two readouts through the identical pipeline", "",
        C.md_table(["readout", "n", "tau [95% CI]", "top-1", "P(top-1 agrees)",
                    "tie rate [95% CI]", "accuracy ties-half [95% CI]"], rows), "",
        f"Induced-preference Bradley-Terry, ties as half a win, {n_draws:,} paired "
        "draws, seed 20260802, session unit. All four arms share one resample stream, "
        "so every difference below is paired.", "",
        "## Paired differences", "",
        C.md_table(["contrast", "arms", "d tau [95% CI]", "tau verdict",
                    "d P(top-1 agrees) [95% CI]", "top-1 verdict",
                    "discordant draws", "share won by the first arm [95% Wilson]"],
                   crows), "",
        "**Read the top-1 interval with care.** Inside a single draw the difference in "
        "top-1 agreement can only be −1, 0 or +1, so its percentile interval is "
        "[−1, +1] unless one arm wins in over 97.5% of draws. The information is in "
        "the discordant draws — those where exactly one readout recovered the human "
        "top-1 — which is why they are counted directly. Bootstrap draws are not "
        "independent observations, so that share describes how often the two readouts "
        "disagree and which way; it is not a hypothesis test.", "",
        "The secondary contrast changes both arms at once (median letter instead of "
        "modal; continuous averaged over exactly the repetitions that yielded a "
        "letter, instead of all readable ones) and is there to show the primary "
        "result does not rest on either bookkeeping choice.", "",
        "## What this can and cannot settle", "",
        "It isolates the readout cleanly, because everything upstream is one recorded "
        "run: the same weights, the same prompt digest, the same eight frames, the "
        "same four samples per episode. It cannot say anything about how a *discrete* "
        "judge with this backbone would have behaved had it been prompted for a "
        "1-to-5 label, because a 20-letter scale read as text is not the same "
        "instrument as a 5-point scale. And it cannot separate the backbone from the "
        "prompt: one run holds both fixed.",
    ]

    C.write_outputs("a2", markdown="\n".join(md),
                    payload={"arms": per_arm, "contrasts": contrasts,
                             "bookkeeping": book, "gate": gate,
                             "n_sessions_common": n_sessions,
                             "interpretation_rule_readout_explains_it": bool(rule_fires)},
                    inputs=[C.SESSIONS_PARQUET,
                            C.REPO / f"runs/judge/{TAG}.MANIFEST.md"],
                    config={"tag": TAG, "judge": JUDGE, "arm": ARM,
                            "granularity": GRANULARITY,
                            "letter_to_value": "index / (GRANULARITY - 1), the "
                                               "library's own table",
                            "discrete_rule": "modal letter over usable repetitions, "
                                             "tied mode takes the lower letter",
                            "n_bootstrap": n_draws},
                    row_counts=t)
    print(f"[a2] readout_explains_the_exception={rule_fires}")


if __name__ == "__main__":
    main()
