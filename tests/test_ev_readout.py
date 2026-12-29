"""CPU checks for the EV readout path (no model, no GPU)."""

import math

import pytest

from robojudge.judge import ev_readout as ev
from robojudge.judge import spec as specmod


def _spec(jid):
    return specmod.load_roster().get(jid)


class _Tok:
    """Toy tokenizer: one char per token, 'Ġ' marks a leading space."""
    vocab = ["A", "N", "S", "W", "E", "R", ":", "Ġ", "1", "2", "3", "4", "5",
             "Ġ1", "Ġ2", "Ġ3", "Ġ4", "Ġ5", "<", ">", "a"]
    unk_token_id = None

    def convert_ids_to_tokens(self, i):
        return self.vocab[i]

    def convert_tokens_to_ids(self, t):
        return self.vocab.index(t)


def test_char_pos_matches_parse_rule():
    rr = _spec("roboreward_4b")
    assert ev.score_char_pos("ANSWER: 3", rr) == 8
    assert ev.score_char_pos("ANSWER: 2 ... ANSWER: 4", rr) == 22
    assert ev.score_char_pos("no score", rr) is None
    cos = _spec("cosmos_reason2_8b")
    t = "<think>ANSWER: 1</think><answer>4</answer>"
    assert t[ev.score_char_pos(t, cos)] == "4"
    t = "<think>x</think><answer>ANSWER: 2</answer>"
    assert t[ev.score_char_pos(t, cos)] == "2"


def test_locate_and_candidates_and_restricted():
    torch = pytest.importorskip("torch")
    tok = _Tok()
    text = "ANSWER: 3"
    ids = [tok.vocab.index(c if c != " " else "Ġ") for c in text]
    decode = lambda xs: "".join(tok.vocab[i].replace("Ġ", " ") for i in xs)
    i = ev.locate_step(decode, ids, 8)
    assert i == 8 and tok.vocab[ids[i]] == "3"
    cand, raw = ev.candidate_ids(tok, ids[i])
    assert raw == "3" and [tok.vocab[c] for c in cand] == list("12345")
    cand2, _ = ev.candidate_ids(tok, tok.vocab.index("Ġ4"))
    assert [tok.vocab[c] for c in cand2] == ["Ġ1", "Ġ2", "Ġ3", "Ġ4", "Ġ5"]
    with pytest.raises(ValueError):
        ev.candidate_ids(tok, tok.vocab.index("A"))
    logits = torch.full((len(tok.vocab),), -1e4)
    logits[cand] = torch.tensor([0.0, 0.0, math.log(2), 0.0, -1e4])
    r = ev.restricted(logits, cand)
    assert r["argmax"] == 3 and abs(r["ev"] - (1 + 2 + 6 + 4) / 5) < 1e-6
    assert abs(r["mass"] - 1.0) < 1e-6
