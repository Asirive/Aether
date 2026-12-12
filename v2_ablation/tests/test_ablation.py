"""Tests for the ablation harness. CPU only, tiny models, no downloads."""
from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import arms  # noqa: E402
import data  # noqa: E402
import report  # noqa: E402
import runner  # noqa: E402
import train  # noqa: E402

TINY = arms.Dims(vocab=97, d_model=64, d_inner=192, n_layers=4, n_heads=2, d_k=32, max_seq=128,
                 ssm_head_dim=16, ssm_state_dim=16, chunk=16)
TINY_12 = dataclasses.replace(TINY, n_layers=12)


def tiny_cfg(**kw):
    base = dict(batch=2, seq=32, steps=6, lr=1e-3, warmup=2, eval_every=3, ckpt_every=2,
                eval_windows=4, device="cpu", dims=TINY)
    base.update(kw)
    return train.TrainConfig(**base)


@pytest.fixture
def corpus():
    rng = np.random.default_rng(0)
    return rng.integers(0, 97, 20_000, dtype=np.uint16), rng.integers(0, 97, 4_000, dtype=np.uint16)


# ---- arms -------------------------------------------------------------------------------
def test_every_arm_is_parameter_matched_at_experiment_size():
    base = arms.build("transformer").num_parameters()
    assert 50e6 <= base <= 150e6
    for name in arms.ARMS:
        if name in ("v2_loop2", "v2_6layer"):
            continue                     # half the layer weights on purpose; checked below
        n = arms.build(name).num_parameters()
        assert abs(n - base) / base < 0.01, (name, n, base)


@pytest.mark.parametrize("name", list(arms.ARMS))
def test_checkpointed_forward_matches_model_forward(name):
    torch.manual_seed(0)
    m = arms.build(name, TINY)
    ids = torch.randint(0, 97, (2, 40))
    ref = m(ids, return_logits=True)
    hidden, aux = train.forward_hidden(m, ids, checkpoint_blocks=True)
    torch.testing.assert_close(m._compute_logits(hidden), ref["logits"])
    torch.testing.assert_close(aux, m.config.mod_loss_weight * ref["aux_losses"]["mod"])


@pytest.mark.parametrize("name", list(arms.ARMS))
def test_every_arm_is_causal(name):
    torch.manual_seed(0)
    m = arms.build(name, TINY).eval()
    a = torch.randint(0, 97, (1, 64))
    b = a.clone()
    b[0, 40:] = torch.randint(0, 97, (24,))
    with torch.no_grad():
        la = m(a, return_logits=True)["logits"][:, :40]
        lb = m(b, return_logits=True)["logits"][:, :40]
    torch.testing.assert_close(la, lb)


def test_lfm_style_arm_has_windowed_attention_in_every_third_slot():
    torch.manual_seed(0)
    m = arms.build("lfm_style", TINY).eval()
    kinds = [type(b.mixer).__name__ for b in m.blocks]
    assert kinds == ["GatedShortConv", "GatedShortConv", "SlidingWindowAttention", "CausalSelfAttention"]
    swa = m.blocks[2].mixer
    x = torch.randn(1, 40, 64)
    y = x.clone()
    y[0, 5] += 1.0
    with torch.no_grad():
        changed = (swa(x) - swa(y)).abs().amax(dim=-1)[0] > 1e-6
    # window 16: position 5 is visible to positions 5..20 and to nothing else
    assert changed.nonzero().flatten().tolist() == list(range(5, 21))


def test_lfm_style_arm_runs_in_both_stages():
    for stage in ("screen", "main"):
        assert ("lfm_style", 0) in arms.STAGES[stage]["queue"]


def test_balanced_arm_has_one_ssm_layer_in_every_four_and_runs_right_after_the_deciding_arms():
    model = arms.build("balanced", TINY)
    kinds = [type(b.mixer).__name__ for b in model.blocks]
    ref = arms.build("v2", TINY)
    names = {k: type(b.mixer).__name__ for k, b in zip(arms.ARMS["v2"].block, ref.blocks)}
    assert kinds == [names["conv"], names["conv"], names["ssm"], names["attn"]] * (TINY.n_layers // 4)
    assert arms.STAGES["main"]["queue"][5] == ("balanced", 0)


def test_ssm_light_arm_has_exactly_one_ssm_in_twelve_layers_and_runs_after_balanced():
    dims = dataclasses.replace(TINY, n_layers=12)
    ref = arms.build("v2", TINY)
    name_of = dict(zip(arms.ARMS["v2"].block, (type(b.mixer).__name__ for b in ref.blocks)))
    kinds = [type(b.mixer).__name__ for b in arms.build("ssm_light", dims).blocks]
    assert kinds.count(name_of["ssm"]) == 1
    assert kinds.count(name_of["attn"]) == 3 and kinds.count(name_of["conv"]) == 8
    assert kinds[3::4] == [name_of["attn"]] * 3          # attention every fourth layer, like v2
    assert arms.STAGES["main"]["queue"][6] == ("ssm_light", 0)


def test_looped_arm_runs_six_shared_layers_twice_and_its_control_runs_them_once():
    loop, once = arms.build("v2_loop2", TINY_12), arms.build("v2_6layer", TINY_12)
    assert len(loop.blocks) == 12 and len(once.blocks) == 6
    assert all(loop.blocks[i] is loop.blocks[i + 6] for i in range(6))
    assert len({id(b) for b in loop.blocks}) == 6
    assert loop.num_parameters() == once.num_parameters()       # same weights, twice the work
    assert [type(b.mixer) for b in loop.blocks[:6]] == [type(b.mixer) for b in once.blocks]
    q = [a for a, _ in arms.STAGES["main"]["queue"]]
    assert q[7:9] == ["v2_loop2", "v2_6layer"]


def test_looped_arm_resumes_from_a_checkpoint_with_its_layers_still_shared(tmp_path, corpus):
    cfg = tiny_cfg(dims=TINY_12)
    assert train.run("v2_loop2", 0, cfg, corpus, tmp_path / "r", tmp_path / "res", max_steps_now=3) == "paused"
    assert train.run("v2_loop2", 0, cfg, corpus, tmp_path / "r", tmp_path / "res") == "done"
    w = torch.load(tmp_path / "r" / "final.pt", weights_only=True)
    shared = [k for k in w if k.startswith("blocks.0.")]
    assert shared
    for k in shared:
        assert torch.equal(w[k], w[k.replace("blocks.0.", "blocks.6.", 1)])


def test_model_size_settings_stay_the_same_so_saved_checkpoints_resume():
    # Checkpoints store these and refuse to resume if any key or value differs.
    assert dataclasses.asdict(arms.Dims()) == dict(
        vocab=50257, d_model=512, d_inner=1536, n_layers=12, n_heads=8, d_k=64, max_seq=1024,
        ssm_head_dim=32, ssm_state_dim=64, chunk=32)


def test_standard_init_for_all_arms_and_old_init_only_where_asked():
    torch.manual_seed(0)
    new = arms.build("transformer").blocks[0].mixer.w_q.weight.std().item()
    old = arms.build("transformer_oldinit").blocks[0].mixer.w_q.weight.std().item()
    assert new == pytest.approx(0.02, rel=0.05)
    assert old == pytest.approx(0.02 / math.sqrt(512), rel=0.05)


def test_stage_queues_only_name_known_arms_and_share_settings():
    for stage, spec in arms.STAGES.items():
        assert set(a for a, _ in spec["queue"]) <= set(arms.ARMS), stage
    # the arms that decide the design run first
    assert [a for a, _ in arms.STAGES["main"]["queue"][:5]] == [
        "transformer", "v2", "conv3_attn", "ssm3_attn", "lfm_style"]
    # the router saves no compute here and trains 4x slower: screen only
    assert "v2_router" not in [a for a, _ in arms.STAGES["main"]["queue"]]


# ---- data -------------------------------------------------------------------------------
def test_batches_depend_only_on_seed_and_step(corpus):
    tr, _ = corpus
    a = data.train_batch(tr, step=5, batch=3, seq=16, seed=1)
    b = data.train_batch(tr, step=5, batch=3, seq=16, seed=1)
    c = data.train_batch(tr, step=6, batch=3, seq=16, seed=1)
    assert a.shape == (3, 16) and torch.equal(a, b) and not torch.equal(a, c)


def test_training_batches_do_not_repeat_within_one_pass(corpus):
    tr, _ = corpus
    seq, batch = 16, 5
    steps = len(tr) // (seq * batch)
    seen = [tuple(r.tolist()) for s in range(steps)
            for r in data.train_batch(tr, step=s, batch=batch, seq=seq, seed=0)]
    assert len(seen) == len(set(seen))


# ---- training ---------------------------------------------------------------------------
def _weights(run_dir):
    return torch.load(run_dir / "final.pt", weights_only=True)


def test_interrupted_run_resumes_to_the_same_weights(tmp_path, corpus):
    full = train.run("v2", 0, tiny_cfg(), corpus, tmp_path / "full", tmp_path / "full_res")
    assert full == "done"
    first = train.run("v2", 0, tiny_cfg(), corpus, tmp_path / "cut", tmp_path / "cut_res", max_steps_now=3)
    assert first == "paused"
    assert (tmp_path / "cut" / "ckpt.pt").exists()
    second = train.run("v2", 0, tiny_cfg(), corpus, tmp_path / "cut", tmp_path / "cut_res")
    assert second == "done"
    a, b = _weights(tmp_path / "full"), _weights(tmp_path / "cut")
    for k in a:
        torch.testing.assert_close(a[k], b[k])


def test_past_deadline_pauses_without_training(tmp_path, corpus):
    status = train.run("transformer", 0, tiny_cfg(), corpus, tmp_path / "r", tmp_path / "res", deadline=0.0)
    assert status == "paused"
    assert not (tmp_path / "res" / "result.json").exists()


def test_finished_run_writes_result_and_drops_optimizer_checkpoint(tmp_path, corpus):
    train.run("transformer", 0, tiny_cfg(), corpus, tmp_path / "r", tmp_path / "res")
    r = json.loads((tmp_path / "res" / "result.json").read_text())
    for key in ("arm", "seed", "val_loss", "val_loss_long", "copy_gain", "params", "tokens", "tok_per_s"):
        assert key in r, key
    assert not (tmp_path / "r" / "ckpt.pt").exists()
    log = [json.loads(line) for line in (tmp_path / "res" / "log.jsonl").read_text().splitlines()]
    assert [row["step"] for row in log] == [3, 6]


def test_resume_does_not_duplicate_log_rows(tmp_path, corpus):
    # A crash after step 3 was logged, with the last checkpoint at step 2.
    train.run("transformer", 0, tiny_cfg(), corpus, tmp_path / "r", tmp_path / "res", max_steps_now=2)
    with open(tmp_path / "res" / "log.jsonl", "a") as f:
        f.write(json.dumps({"step": 3, "val_loss": 0.0}) + "\n")
    train.run("transformer", 0, tiny_cfg(), corpus, tmp_path / "r", tmp_path / "res")
    steps = [json.loads(line)["step"] for line in (tmp_path / "res" / "log.jsonl").read_text().splitlines()]
    assert steps == [3, 6]


def test_resume_refuses_a_checkpoint_made_with_other_settings(tmp_path, corpus):
    train.run("transformer", 0, tiny_cfg(), corpus, tmp_path / "r", tmp_path / "res", max_steps_now=2)
    with pytest.raises(RuntimeError, match="settings"):
        train.run("transformer", 0, tiny_cfg(lr=5e-4), corpus, tmp_path / "r", tmp_path / "res")


def test_saving_waits_out_a_file_briefly_locked_by_another_program(tmp_path, monkeypatch):
    # Windows: a virus scanner holding the checkpoint makes the rename fail for a moment.
    real, calls = train.os.replace, []

    def locked_twice(src, dst):
        calls.append(dst)
        if len(calls) <= 2:
            raise PermissionError(5, "Access is denied")
        real(src, dst)

    monkeypatch.setattr(train.os, "replace", locked_twice)
    monkeypatch.setattr(train.time, "sleep", lambda s: None)
    train._atomic_save({"a": torch.ones(1)}, tmp_path / "ckpt.pt")
    assert len(calls) == 3 and (tmp_path / "ckpt.pt").exists()


# ---- runner -----------------------------------------------------------------------------
def test_runner_skips_done_retries_failures_and_moves_on(tmp_path):
    (tmp_path / "results" / "screen" / "a_s0").mkdir(parents=True)
    (tmp_path / "results" / "screen" / "a_s0" / "result.json").write_text("{}")
    calls = []

    def launch(stage, arm, seed):
        calls.append(arm)
        return runner.EXIT_FAILED if arm == "b" else runner.EXIT_DONE

    runner.run_queue([("screen", "a", 0), ("screen", "b", 0), ("screen", "c", 0)],
                     tmp_path / "results", launch, deadline=float("inf"), retries=2, wait=0)
    assert calls == ["b", "b", "b", "c"]


def test_runner_stops_when_a_run_pauses_for_the_deadline(tmp_path):
    calls = []

    def launch(stage, arm, seed):
        calls.append(arm)
        return runner.EXIT_PAUSED

    runner.run_queue([("screen", "a", 0), ("screen", "b", 0)], tmp_path, launch,
                     deadline=float("inf"), retries=2, wait=0)
    assert calls == ["a"]


def test_second_runner_cannot_start(tmp_path):
    with runner.single_instance(tmp_path / "lock"):
        with pytest.raises(runner.AlreadyRunning):
            with runner.single_instance(tmp_path / "lock"):
                pass
    with runner.single_instance(tmp_path / "lock"):
        pass


def test_stop_file_pauses_a_run_and_it_resumes_once_removed(tmp_path, corpus):
    stop = tmp_path / "STOP"
    stop.touch()
    args = ("transformer", 0, tiny_cfg(), corpus, tmp_path / "r", tmp_path / "res")
    assert train.run(*args, stop_file=stop) == "paused"
    assert (tmp_path / "r" / "ckpt.pt").exists()
    stop.unlink()
    assert train.run(*args, stop_file=stop) == "done"


def test_runner_starts_nothing_more_once_a_stop_is_requested(tmp_path):
    calls = []

    def launch(stage, arm, seed):
        calls.append(arm)
        return runner.EXIT_DONE

    runner.run_queue([("screen", "a", 0), ("screen", "b", 0)], tmp_path, launch,
                     deadline=float("inf"), wait=0, stop_requested=lambda: bool(calls))
    assert calls == ["a"]


# ---- report -----------------------------------------------------------------------------
def test_report_computes_gap_to_transformer_and_interaction(tmp_path):
    losses = {"transformer": 3.0, "add_ssm": 2.8, "add_conv": 2.9, "v2": 2.6}
    for arm, loss in losses.items():
        d = tmp_path / "screen" / f"{arm}_s0"
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(dict(
            arm=arm, seed=0, val_loss=loss, val_loss_long=loss, copy_gain=0.1,
            params=1, tokens=1, tok_per_s=1.0)))
    text = report.render(tmp_path, "screen")
    assert "-0.400" in text            # v2 minus transformer
    assert "interaction: -0.100" in text  # (2.6 - 2.9) - (2.8 - 3.0)
