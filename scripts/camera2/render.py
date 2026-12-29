"""camera2: tables for result_camera2.md, every number read from readout_camera2.json.

    python3 render.py  > ../tables_camera2.md
"""

from __future__ import annotations

import json
from pathlib import Path

R = json.loads((Path(__file__).resolve().parents[2] / "runs/rebuttal-2026-11/camera2"
                / "readout_camera2.json").read_text())
NAMES = {"roboreward_4b": "RoboReward-4B", "roboreward_8b": "RoboReward-8B",
         "cosmos_reason2_8b": "Cosmos-Reason2-8B", "qwen25vl_7b": "Qwen2.5-VL-7B",
         "internvl3_8b": "InternVL3-8B", "siglip2_b16": "SigLIP2-B/16",
         "qwen25vl_72b": "Qwen2.5-VL-72B", "llmv_qwen35_9b": "LLM-as-a-Verifier"}
HOLM = R["holm_headline_agreement"]["holm_p"]


def f(x, d=3):
    return f"{x:+.{d}f}"


def ci(c, d=3):
    return f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"


def cls(p, j, v):
    if not p["classifiable"]:
        return "no class (not classifiable)"
    out = []
    if p["class_view_changes_agreement"]:
        out.append("agreement " + ("up" if p["dagreement_point"] > 0 else "down"))
    if p["class_view_changes_regret"]:
        out.append("regret")
    if p["class_view_changes_tau"]:
        out.append("tau")
    if p["class_view_changes_pick"]:
        out.append("pick (uninformative)" if p["pick_class_uninformative"] else "pick")
    return ", ".join(out) if out else "no change"


def main() -> None:
    print("| evaluator | variant | cohort | n | comparator tau | variant tau | delta tau [95% CI] | "
          "picks (comparator -> variant) | delta frozen regret [95% CI] | delta winner agreement | "
          "delta session agreement [95% CI] | Holm p | session verdicts changed | class |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for j, r in R["judges"].items():
        if r.get("status") != "read":
            print(f"| {NAMES[j]} | all | | | | | | | | | | | | {r.get('status')} |")
            continue
        for v, c in R["headline_cells"].items():
            for cohort in (c, "both_exteriors" if c == "matched" else "matched"):
                g = r["cohorts"][cohort]
                p, base, var = g["paired_vs_base"][v], g["variants"]["comparator"], g["variants"][v]
                vb = p["verdicts"]
                tag = "**headline**" if p["headline"] else "secondary"
                hp = HOLM.get(f"{j}|{v}") if p["headline"] else None
                print(f"| {NAMES[j]} | {v} | {cohort} ({tag}) | {g['n_sessions']} | {f(base['tau'])} | "
                      f"{f(var['tau'])} | {f(p['dtau_point'])} {ci(p['dtau_ci'])} | "
                      f"{base['pick']} -> {var['pick']} | {f(p['dfrozen_regret_mean'], 4)} "
                      f"{ci(p['dfrozen_regret_ci'], 4)} | {f(p['dwinner_agreement'])} | "
                      f"{f(p['dagreement_point'], 4)} {ci(p['dagreement_ci'], 4)} | "
                      f"{'' if hp is None else f'{hp:.4f}'} | "
                      f"{vb['n_outcomes_changed']}/{vb['n_sessions_both']} "
                      f"(rev {vb['n_a_b_reversal']}) | {cls(p, j, v) if p['headline'] else ''} |")
    print()
    print("| evaluator | comparator | V0r vs V0 episodes changed (all) | random 300 | V1 re-scored changed | "
          "V2 changed | hardware floor delta tau (matched) | hardware floor delta agreement | "
          "hardware floor pick change | parse V1 / V2 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for j, r in R["judges"].items():
        if r.get("status") != "read":
            continue
        i, ch = r["info"], r["info"]["episode_scores_changed"]
        hw = r["cohorts"]["matched"].get("hardware_floor")
        hws = (f"{f(hw['dtau_point'])} {ci(hw['dtau_ci'])} | {f(hw['dagreement_point'], 4)} "
               f"{ci(hw['dagreement_ci'], 4)} | {hw['verdicts']['pick_first']} -> "
               f"{hw['verdicts']['pick_second']}") if hw else "n/a | n/a | n/a"
        sc = lambda k: f"{ch[k]['n_changed']}/{ch[k]['n_both_scored']} ({100 * ch[k]['share_changed']:.1f}%)"  # noqa: E731
        print(f"| {NAMES[j]} | {i['comparator']} | {sc('V0r_vs_V0_all')} | {sc('V0r_vs_V0_random300')} | "
              f"{sc('V1_vs_comparator_on_1826_rescored')} | {sc('V2_vs_comparator')} | {hws} | "
              f"{i['rates']['V1_rescored']['parse_rate']:.4f} / {i['rates']['V2']['parse_rate']:.4f} |")


if __name__ == "__main__":
    main()
