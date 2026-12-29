"""Top-1 stability of both arms on ONE shared resample stream.

`p_top1_agree` alone cannot say whether a judge disagrees with the human because
its own top-1 wanders or because it steadily names a different policy.  Both
arms are refit on the same draws, restricted to the episodes both scored, so the
two stabilities are directly comparable.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from robojudge.judge import aggregate as aggmod
from robojudge.review import core as C

s = C.load_sessions(); human = s.human()
a_sc, a_st = C.arm_scores("llmv-2026-09-04", "llmv_qwen35_9b", "video")
b_sc, b_st = C.arm_scores("full-2026-08", "roboreward_4b", "video")
common = {e for e, v in a_sc.items() if v is not None} & {e for e, v in b_sc.items() if v is not None}
ai = C.arm_preferences(aggmod.restrict_scores(a_sc, common), s)
bi = C.arm_preferences(aggmod.restrict_scores(b_sc, common), s)
g = C.group_bootstrap(human, [C.ArmSpec("llmv", ai, a_st), C.ArmSpec("rr4b", bi, b_st)], n_draws=2000)
ht = C.top1_rows(g.human_draws); hp = int(np.argmax(g.human_point))
print("n_sessions", g.n_sessions, "draws", 2000)
print("human keeps own top-1: %.4f  (point %s)" % ((ht == hp).mean(), C.POLICIES[hp]))
for lab in ("llmv", "rr4b"):
    jt = C.top1_rows(g.arm_draws[lab]); pick = C.POLICIES.index(C.top1(g.arm_point[lab]))
    print("%-5s point top-1 %-32s keeps own %.4f  agrees with human %.4f"
          % (lab, C.POLICIES[pick], (jt == pick).mean(), (jt == ht).mean()))
