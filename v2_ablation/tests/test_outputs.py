"""Output tests: grammar (BLiMP), last-word (LAMBADA), hidden-fact recall, decode speed, samples."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arms  # noqa: E402
import outputs  # noqa: E402

from test_ablation import TINY  # noqa: E402

DECODABLE = [a for a, spec in arms.ARMS.items() if not spec.router]


def _logits(model, ids):
    return model(ids, return_logits=True)["logits"]


def _stepwise(model, ids):
    state = model.init_state(ids.size(0))
    out = []
    for t in range(ids.size(1)):
        logits, state = model.step(ids[:, t], state)
        out.append(logits)
    return torch.stack(out, dim=1)


# ---- word-by-word decoding ----------------------------------------------------------------
@pytest.mark.parametrize("name", DECODABLE)
def test_every_arm_decodes_word_by_word_exactly_like_the_full_pass(name):
    torch.manual_seed(0)
    model = arms.build(name, TINY).eval()
    ids = torch.randint(0, TINY.vocab, (2, 40))     # 40 > the 16-token window, so it must slide
    with torch.no_grad():
        full = _logits(model, ids)
    assert torch.allclose(_stepwise(model, ids), full, atol=1e-4), name


def test_window_attention_keeps_only_the_window_while_decoding():
    model = arms.build("lfm_style", TINY).eval()
    swa = model.blocks[2].mixer
    state = swa.init_state(1)
    for _ in range(50):
        _, state = swa.step(torch.randn(1, TINY.d_model), state)
    assert state["k"].size(2) == TINY.max_seq // 8 and state["t"] == 50


def test_more_positions_loads_trained_weights_and_keeps_the_window():
    torch.manual_seed(0)
    trained = arms.build("lfm_style", TINY).eval()
    longer = arms.build("lfm_style", TINY, max_positions=4 * TINY.max_seq).eval()
    longer.load_state_dict(trained.state_dict())          # strict: no missing or extra weights
    ids = torch.randint(0, TINY.vocab, (1, TINY.max_seq))
    with torch.no_grad():
        assert torch.allclose(_logits(longer, ids), _logits(trained, ids), atol=1e-5)
        _logits(longer, torch.randint(0, TINY.vocab, (1, 3 * TINY.max_seq)))   # no position error
    mask = longer.blocks[2].mixer.win_mask
    assert int(mask[200].sum()) == TINY.max_seq // 8       # still a 16-token window


# ---- scoring ------------------------------------------------------------------------------
def test_sequence_logprob_is_the_sum_of_each_next_token_logprob():
    torch.manual_seed(0)
    model = arms.build("v2", TINY).eval()
    seqs = [[5, 9, 3, 7], [1, 2, 3, 4, 5, 6]]
    got = outputs.sequence_logprobs(model, seqs, "cpu")
    for seq, lp in zip(seqs, got):
        with torch.no_grad():
            logp = _logits(model, torch.tensor([seq])).log_softmax(-1)[0]
        want = sum(logp[i, seq[i + 1]].item() for i in range(len(seq) - 1))
        assert lp == pytest.approx(want, abs=1e-4)


def test_blimp_counts_a_pair_right_when_the_good_sentence_is_likelier():
    torch.manual_seed(0)
    model = arms.build("v2", TINY).eval()
    a, b = [1, 5, 9, 3], [1, 7, 2, 8]
    # one of (a, b) and (b, a) is right, never both
    assert outputs.blimp_accuracy(model, [(a, b), (b, a)], "cpu") == 0.5


def test_lambada_target_is_the_last_word_with_its_leading_space():
    vocab: dict[str, int] = {}

    def encode(text):
        return [vocab.setdefault(w, len(vocab)) for w in text.replace(" ", " \x00").split("\x00") if w]

    ctx, target = outputs.lambada_split("he opened the door", encode)
    assert ctx == encode("he opened the") and target == encode(" door")


def test_recall_trials_bury_the_fact_at_the_distance_and_pick_unseen_distractors():
    vocab = {f" {n}": 50 + i for i, n in enumerate(range(100, 130))}
    vocab.update({" The": 10, " secret": 11, " number": 12, " of": 13, " is": 14, ".": 15,
                  " Ana": 16, " Ben": 17})

    def encode(text):
        out = []
        for w in text.replace(".", " .").split(" "):
            if w:
                out.append(vocab[w if w == "." else " " + w])
        return out

    filler = np.arange(20, 40, dtype=np.uint16).repeat(10)      # never uses number tokens
    numbers = [str(n) for n in range(100, 130)]
    trials = outputs.make_recall_trials(filler, encode, ["Ana", "Ben"], numbers, distance=37, n=6,
                                        rng=np.random.default_rng(0), n_candidates=10)
    assert len(trials) == 6
    for tr in trials:
        fact_end = tr.ids.index(15) + 1                        # the "." that ends the fact
        query = encode("The secret number of Ana is")
        assert len(tr.ids) - fact_end - len(query) == 37       # 37 filler tokens in between
        assert tr.candidates[0] == tr.answer and len(set(tr.candidates)) == 10
        assert tr.answer in tr.ids
        assert not set(tr.candidates[1:]) & set(tr.ids)        # distractors never shown


def test_recall_score_reports_accuracy_and_logprob_gain_over_distractors():
    torch.manual_seed(0)
    model = arms.build("v2", TINY).eval()
    tr = outputs.Trial(ids=[3, 4, 5, 6], answer=7, candidates=[7, 8, 9])
    acc, gain = outputs.recall_score(model, [tr], "cpu")
    with torch.no_grad():
        logp = _logits(model, torch.tensor([tr.ids])).log_softmax(-1)[0, -1]
    want_gain = logp[7].item() - (logp[8].item() + logp[9].item()) / 2
    assert gain == pytest.approx(want_gain, abs=1e-4)
    assert acc == float(logp[7] > max(logp[8], logp[9]))


# ---- speed and memory ---------------------------------------------------------------------
def test_attention_memory_grows_with_length_but_conv_and_ssm_memory_does_not():
    lengths = (8, 32)
    attn = outputs.decode_speed(arms.build("transformer", TINY).eval(), lengths, "cpu")
    rec = outputs.decode_speed(arms.build("no_attn", TINY).eval(), lengths, "cpu")
    assert attn["state_mb"]["32"] > attn["state_mb"]["8"]
    assert rec["state_mb"]["32"] == rec["state_mb"]["8"]
    assert set(attn["ms_per_token"]) == {"8", "32"}


def test_sampling_is_repeatable_with_a_seed():
    model = arms.build("v2", TINY).eval()
    a = outputs.generate(model, [1, 2, 3], 12, "cpu", seed=0)
    b = outputs.generate(model, [1, 2, 3], 12, "cpu", seed=0)
    assert a == b and len(a) == 12


# ---- one finished run, end to end ---------------------------------------------------------
def test_evaluate_run_writes_every_score_and_skips_runs_already_scored(tmp_path):
    torch.manual_seed(0)
    run = tmp_path / "runs" / "main" / "v2_s0"
    run.mkdir(parents=True)
    torch.save(arms.build("v2", TINY).state_dict(), run / "final.pt")
    bank = outputs.EvalData(
        blimp=[([1, 2, 3], [1, 3, 2])] * 4,
        lambada=[([1, 2, 3, 4], [5])] * 4,
        recall={16: [outputs.Trial([1, 2, 3], 4, [4, 5, 6])] * 2},
        prompts=[[1, 2]],
        decode=lambda ids: " ".join(str(i) for i in ids),
        long_val=torch.randint(0, TINY.vocab, (2, 3 * TINY.max_seq)),
    )
    out = tmp_path / "results"
    path = outputs.evaluate_run("main", "v2", 0, tmp_path / "runs", out, bank, "cpu", dims=TINY,
                                speed_lengths=(8, 16), sample_tokens=5)
    got = json.loads(path.read_text())
    assert set(got) >= {"blimp", "lambada_acc", "lambada_nll", "recall", "val_loss_at",
                        "decode", "samples"}
    assert set(got["recall"]) == {"16"} and len(got["samples"]) == 1
    assert set(got["val_loss_at"]) == {str(3 * TINY.max_seq)}   # 3x the trained positions
    before = path.stat().st_mtime_ns
    outputs.evaluate_run("main", "v2", 0, tmp_path / "runs", out, bank, "cpu", dims=TINY,
                         speed_lengths=(8, 16), sample_tokens=5)
    assert path.stat().st_mtime_ns == before                 # already scored: left alone
