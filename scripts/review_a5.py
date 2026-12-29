"""A5 — decisiveness and ties, per evaluator arm.

    OMP_NUM_THREADS=4 uv run python scripts/review_a5.py

Three numbers per arm, all against the human's own session label (A / B / TIE),
which is the label the frozen ranking is built from:

* **non-tie rate** — how often the evaluator expresses any preference at all.
* **pairwise accuracy, ties as half** — credit 1 for the same call, 0.5 when
  exactly one side says TIE, 0 for the opposite call.  This is the pairwise
  reading of the same tie rule the Bradley-Terry layer uses.
* **accuracy conditional on a non-tie** — the same credit on the sessions the
  evaluator was willing to call.

An evaluator can look accurate by never committing, so the first two numbers
have to be read together.
"""

from __future__ import annotations

import numpy as np

from robojudge.review import core as C

ARMS = {
    "roboreward_4b/video":     ("full-2026-08", "roboreward_4b", "video"),
    "roboreward_8b/video":     ("full-2026-08", "roboreward_8b", "video"),
    "cosmos_reason2_8b/video": ("full-2026-08", "cosmos_reason2_8b", "video"),
    "qwen25vl_7b/video":       ("full-2026-08", "qwen25vl_7b", "video"),
    "internvl3_8b/video":      ("full-2026-08", "internvl3_8b", "video"),
    "siglip2_b16/video":       ("full-2026-08", "siglip2_b16", "video"),
    "qwen25vl_72b/video":      ("appendix72b-2026-08-15", "qwen25vl_72b", "video"),
    "internvl3_8b/shuffled":   ("a3-2026-08-09", "internvl3_8b", "shuffled"),
    "internvl3_8b/first_frame": ("a3-2026-08-09", "internvl3_8b", "first_frame"),
    "siglip2_b16/shuffled":    ("a3-2026-08-09", "siglip2_b16", "shuffled"),
    "siglip2_b16/first_frame": ("a3-2026-08-09", "siglip2_b16", "first_frame"),
}

W = {"A": 1.0, "TIE": 0.5, "B": 0.0}


def main() -> None:
    st = C.load_sessions()
    human = dict(zip(st.session_ids, [p for _, _, _, p in st.rows]))
    rng = np.random.default_rng(C.SEED)

    rows, payload = [], {}
    for label, (tag, judge, arm) in ARMS.items():
        scores, _ = C.arm_scores(tag, judge, arm)
        ind = C.arm_preferences(scores, st)
        hj = np.array([W[human[s]] for s in ind.session_ids])
        jj = np.array([W[p] for p in ind.preference])
        n = hj.size
        credit = 1.0 - np.abs(hj - jj)

        judge_nontie = jj != 0.5
        human_nontie = hj != 0.5
        both = judge_nontie & human_nontie

        nt_rate = float(judge_nontie.mean())
        nt_ci = C.wilson_ci(int(judge_nontie.sum()), n)
        acc = float(credit.mean())
        # a mean of values in {0, 0.5, 1} is not binomial, so its interval is a
        # session bootstrap rather than Wilson
        boot = np.array([credit[rng.integers(0, n, n)].mean() for _ in range(2000)])
        acc_ci = C.percentile_ci(boot)
        acc_nt = float(credit[judge_nontie].mean()) if judge_nontie.any() else float("nan")
        boot_nt = (np.array([credit[judge_nontie][rng.integers(0, int(judge_nontie.sum()),
                                                              int(judge_nontie.sum()))].mean()
                             for _ in range(2000)]) if judge_nontie.any() else np.array([np.nan]))
        acc_nt_ci = C.percentile_ci(boot_nt)
        strict = (float((hj[both] == jj[both]).mean()) if both.any() else float("nan"))
        strict_ci = (C.wilson_ci(int((hj[both] == jj[both]).sum()), int(both.sum()))
                     if both.any() else (float("nan"), float("nan")))

        rows.append([label, n, ind.n_ties,
                     f"{nt_rate:.3f} [{nt_ci[0]:.3f}, {nt_ci[1]:.3f}]",
                     f"{acc:.3f} [{acc_ci[0]:.3f}, {acc_ci[1]:.3f}]",
                     f"{acc_nt:.3f} [{acc_nt_ci[0]:.3f}, {acc_nt_ci[1]:.3f}]",
                     int(both.sum()),
                     f"{strict:.3f} [{strict_ci[0]:.3f}, {strict_ci[1]:.3f}]"])
        payload[label] = {
            "n_sessions": int(n), "n_judge_ties": int(ind.n_ties),
            "non_tie_rate": nt_rate, "non_tie_rate_wilson_ci": list(nt_ci),
            "accuracy_ties_half": acc, "accuracy_ties_half_bootstrap_ci": list(acc_ci),
            "accuracy_given_judge_non_tie": acc_nt,
            "accuracy_given_judge_non_tie_bootstrap_ci": list(acc_nt_ci),
            "n_both_non_tie": int(both.sum()),
            "accuracy_both_non_tie": strict,
            "accuracy_both_non_tie_wilson_ci": list(strict_ci),
        }

    human_nt = float(np.mean([human[s] != "TIE" for s in st.session_ids]))
    md = ["# A5 — decisiveness and ties", "",
          f"Human reference: {len(st.rows)} sessions, of which "
          f"{human_nt:.1%} carry a directional preference and "
          f"{1 - human_nt:.1%} are human ties.", "",
          C.md_table(["arm", "n", "judge ties", "non-tie rate [95% Wilson]",
                      "accuracy, ties as half [95% bootstrap]",
                      "accuracy given judge non-tie [95% bootstrap]",
                      "n both non-tie", "accuracy, both non-tie [95% Wilson]"], rows), "",
          "**Scoring rule.** Credit is `1 - |w_human - w_judge|` with "
          "`w = 1 / 0.5 / 0` for A / TIE / B. So a matching call scores 1, a call "
          "against a human tie (or a tie against a human call) scores 0.5, and the "
          "opposite call scores 0. This is the pairwise reading of the same tie rule "
          "the Bradley-Terry layer uses.", "",
          "**Which interval is which, and why.** The non-tie rate and the both-non-tie "
          "accuracy are counts out of a fixed denominator, so they get Wilson score "
          "intervals. The half-credit accuracies are means of a variable taking three "
          "values, not proportions, so a Wilson interval would be the wrong tool; they "
          "get a session bootstrap (2,000 draws, seed 20260802) instead.", "",
          "**Sessions are not independent.** These intervals treat them as if they were. "
          "A4 measures how much that assumption is worth.", "",
          "A high accuracy next to a low non-tie rate is not skill: an evaluator that "
          "never commits collects 0.5 on every human tie. Read the two columns together."]
    C.write_outputs("a5", markdown="\n".join(md), payload=payload,
                    inputs=[C.SESSIONS_PARQUET],
                    config={"credit_rule": "1 - |w_human - w_judge|, w = 1/0.5/0",
                            "interval": "Wilson for counts, session bootstrap for "
                                        "half-credit means", "n_bootstrap_a5": 2000},
                    row_counts={"arms": len(rows), "human_non_tie_rate": human_nt})
    print(f"[a5] {len(rows)} arms")


if __name__ == "__main__":
    main()
