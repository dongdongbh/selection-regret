"""Self-checks for the two rules A2 and A4 rest on.

    uv run python scripts/review2/test_a2_invariance.py     # or: uv run pytest this file

Two properties are asserted rather than assumed, because A2's write-up claims
both in prose:

1.  The letter-to-value table cannot change any A2 number.  The
    induced-preference rule only ever asks which of a session's two episodes
    scored higher, so any strictly increasing relabelling of the twenty letters
    leaves every induced preference, and therefore the Bradley-Terry fit and
    Kendall's tau, identical.  A *non*-monotone relabelling must be able to
    break it, or the test proves nothing.

2.  The discrete reader is the library's own, so it must behave like the
    library's own on the reply shapes this run actually produced -- including
    refusing the malformed tags, which is where the 135 unreadable episodes
    come from.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a2_readout as A2          # noqa: E402
import _common as K              # noqa: E402
from _common import C            # noqa: E402


def _induced(scores, triples):
    from robojudge.judge import aggregate as aggmod
    return aggmod.induce_preferences(scores, triples)


def test_monotone_relabelling_leaves_everything_unchanged():
    rng = np.random.default_rng(0)
    triples = [(f"s{i}", "pi0_droid", "pi0_fast_droid") for i in range(400)]
    letters = rng.integers(0, A2.GRANULARITY, size=(400, 2))
    base = {f"s{i}:{slot}": letters[i, j] / (A2.GRANULARITY - 1)
            for i in range(400) for j, slot in enumerate("AB")}

    ref = _induced(base, triples)
    for f in (lambda v: 3.0 * v + 7.0,          # affine
              lambda v: v ** 3,                 # convex
              lambda v: np.sqrt(v),             # concave
              lambda v: np.log1p(v)):           # slow
        alt = {k: float(f(v)) for k, v in base.items()}
        got = _induced(alt, triples)
        assert got.preference == ref.preference, f"{f} changed an induced preference"
        assert got.n_ties == ref.n_ties

    # a non-monotone map must be able to break it, or the test is vacuous
    broken = {k: float(-v) for k, v in base.items()}
    assert _induced(broken, triples).preference != ref.preference


def test_library_letter_matches_the_shapes_this_run_produced():
    ok = {
        "<c1>A</c1>": "A",
        "<c1> T </c1>": "T",
        "prose first.\n<c1>F</c1>\n": "F",
        "<c1>a</c1>": "A",
        "T\n": "T",                       # the bare one-letter-line fallback
    }
    for text, want in ok.items():
        assert A2.library_letter(text) == want, text
    bad = [
        "<1>C</c1>",                       # mismatched tags: the run's commonest failure
        "<c1>F",                           # no closing tag
        "<5>A</5>",
        "Based on the visual evidence, the robot never grasped the object.",
        "",
        "A\nB\n",                          # two bare letters, n=1 checkpoint: ambiguous
        "<c1>U</c1>",                      # outside the A..T scale at granularity 20
    ]
    for text in bad:
        assert A2.library_letter(text) is None, text


def test_letter_values_are_the_librarys_own():
    assert A2.LETTER_TO_VALUE["A"] == 0.0
    assert A2.LETTER_TO_VALUE["T"] == 1.0
    vals = [A2.LETTER_TO_VALUE[c] for c in A2.LETTERS]
    assert vals == sorted(vals) and len(set(vals)) == A2.GRANULARITY


def test_credit_rule_is_the_documented_three_by_three():
    want = {("A", "A"): 1.0, ("A", "TIE"): 0.5, ("A", "B"): 0.0,
            ("TIE", "A"): 0.5, ("TIE", "TIE"): 1.0, ("TIE", "B"): 0.5,
            ("B", "A"): 0.0, ("B", "TIE"): 0.5, ("B", "B"): 1.0}
    for (h, j), c in want.items():
        assert 1.0 - abs(K.W[h] - K.W[j]) == c, (h, j)


def test_subset_keeps_row_order_and_drops_only_what_is_asked():
    import a3_targets as A3
    st = C.SessionTable(rows=[(f"s{i}", "pi0_droid", "pi0_fast_droid", "A")
                              for i in range(10)], meta={})
    sub = A3.subset(st, {"s2", "s5", "s9"})
    assert [r[0] for r in sub.rows] == ["s2", "s5", "s9"]
    assert len(A3.subset(st, set()).rows) == 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all self-checks passed")
