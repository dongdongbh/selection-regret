"""The headline agreement table, straight from agreement.json.

    python scripts/rj_results_table.py runs/judge/full-2026-08/agreement/agreement.json

One row per judge-arm: Kendall tau against the frozen human ranking with its
paired-bootstrap interval, the blind floor, the parse-failure rate under BOTH
parse rules, and the should-be-uncertain check.  Non-compliant arms are printed
but marked, because prereg lock item (7) keeps them out of the headline.
"""

import json
import sys


def fmt(x, n=3):
    return "n/a" if x is None else f"{x:+.{n}f}"


def main(path):
    d = json.load(open(path))
    human = d.pop("human")
    print(f"Frozen human ranking, top-1: {human['top1']}")
    print(f"Sessions: {human['n_sessions']}")
    print(f"Order: {' > '.join(human['ranking'])}\n")

    hdr = (f"{'judge / arm':<34}{'tau':>8}{'95% CI':>18}{'blind':>8}"
           f"{'parse-fail':>12}{'locked':>9}{'over-conf':>11}  top-1")
    print(hdr)
    print("-" * (len(hdr) + 24))
    for k, v in d.items():
        a = v["agreement"]["point"]
        ci = v["agreement"]["ci"]["kendall_tau"]
        c = v["compliance"]
        u = v.get("uncertainty_where_humans_are", {})
        bf = v.get("blind_floor_tau")
        oc = (f"{u['n_judge_over_confident']}/{u['n_human_uncertain_pairs']}"
              if u.get("available") else "n/a")
        mark = "" if c["compliant"] else "   [NON-COMPLIANT: out of headline]"
        print(f"{k:<34}{a['kendall_tau']:>+8.3f}"
              f"{'[' + fmt(ci['lo']) + ',' + fmt(ci['hi']) + ']':>18}"
              f"{fmt(bf) if bf is not None else 'n/a':>8}"
              f"{c['parse_failure_rate']:>11.1%}"
              f"{c['parse_failure_rate_locked_regex']:>9.1%}"
              f"{oc:>11}  {v['top1']}{mark}")

    print("\nColumns")
    print("  tau         Kendall tau of the judge's Bradley-Terry policy ranking")
    print("              against the frozen human one; 1.0 is a perfect match.")
    print("  95% CI      paired session bootstrap: one resample refits BOTH")
    print("              rankings, so the interval carries their correlation.")
    print("  blind       blind floor, tau(blind) / tau(video): how much of the")
    print("              agreement survives with no pixels at all.")
    print("  parse-fail  share of replies with no usable score, HEADLINE rule.")
    print("  locked      the same share under the locked regex alone; the gap")
    print("              is what the widened tag rule rescued (deviation D1).")
    print("  over-conf   pairs the judge orders confidently among the pairs the")
    print("              frozen human ranking cannot separate. Lower is better.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1
         else "runs/judge/full-2026-08/agreement/agreement.json")
