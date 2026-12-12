"""Tests for the dashboard: what it reads from disk and what its keys do."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dashboard_state as ds  # noqa: E402
import runner  # noqa: E402
import tui  # noqa: E402

from test_ablation import corpus, tiny_cfg  # noqa: E402,F401
import train  # noqa: E402


def _row(step, val):
    return json.dumps(dict(step=step, tokens=step * 8192, val_loss=val, copy_gain=0.1, tok_per_s=18000.0))


def _make(root: Path):
    done = root / "results" / "screen" / "transformer_s0"
    done.mkdir(parents=True)
    (done / "log.jsonl").write_text(_row(250, 6.5) + "\n" + _row(500, 6.0) + "\n")
    (done / "result.json").write_text(json.dumps(dict(val_loss=3.0, copy_gain=0.2, tok_per_s=19000.0, steps=2441)))
    cur = root / "results" / "screen" / "v2_s0"
    cur.mkdir(parents=True)
    (cur / "log.jsonl").write_text(_row(250, 6.2) + "\n")
    (root / "runs").mkdir()
    return root


def test_queue_rows_show_state_and_compare_at_the_same_step(tmp_path):
    root = _make(tmp_path)
    status = dict(stage="screen", arm="v2", seed=0, step=300, steps=2441, time=1000.0)
    rows = {r.arm: r for r in ds.queue_rows(root, "screen", status, running=True)}
    assert (rows["transformer"].state, rows["transformer"].val_loss) == ("done", 3.0)
    assert (rows["v2"].state, rows["v2"].step) == ("running", 300)
    assert rows["v2"].gap == 6.2 - 6.5          # against the transformer at step 250, not its final 3.0
    assert rows["add_ssm"].state == "waiting"


def test_queue_rows_mark_stopped_and_failed_runs(tmp_path):
    root = _make(tmp_path)
    (root / "runs" / "nightly.log").write_text("2026-01-01 00:00:00 screen/add_ssm_s0 failed with exit code 1\n")
    rows = {r.arm: r for r in ds.queue_rows(root, "screen", None, running=False)}
    assert rows["v2"].state == "paused"
    assert rows["add_ssm"].state == "failed"


def test_queue_follows_edits_to_arms_py_without_restarting_the_dashboard(tmp_path, monkeypatch):
    src = ('"a": Arm(("attn",), what="first"),\n# Settings shared by every arm\n'
           'STAGES = {"main": dict(tokens=100, batch=1, seq=10, queue=%s)}\n')
    arms_py = tmp_path / "arms.py"
    arms_py.write_text(src % '[("a", 0)]', encoding="utf-8")
    monkeypatch.setattr(ds, "HERE", tmp_path)
    monkeypatch.setattr(ds, "_ARMS_CACHE", {})
    assert ds.stage_info()["main"]["queue"] == [("a", 0)]
    arms_py.write_text(src % '[("a", 0), ("b", 0)]', encoding="utf-8")
    import os
    os.utime(arms_py, (arms_py.stat().st_atime, arms_py.stat().st_mtime + 5))
    assert ds.stage_info()["main"]["queue"] == [("a", 0), ("b", 0)]


def test_the_arm_training_now_is_listed_even_if_the_queue_does_not_name_it(tmp_path):
    root = _make(tmp_path)
    status = dict(stage="screen", arm="mystery", seed=0, step=40, steps=2441, time=1000.0)
    rows = {r.arm: r for r in ds.queue_rows(root, "screen", status, running=True)}
    assert (rows["mystery"].state, rows["mystery"].step) == ("running", 40)


def test_log_lines_flag_errors_but_not_warnings():
    assert ds.is_error("torch.AcceleratorError: CUDA error: unspecified launch failure")
    assert ds.is_error("2026-01-01 screen/v2_s0 failed with exit code 1")
    assert ds.is_error("Traceback (most recent call last):")
    assert not ds.is_error("attention.py:65: UserWarning: Flash Efficient attention is experimental")
    assert not ds.is_error("16:19:50 transformer s0 step 250/2441 train 7.575 val 6.552 copy +0.04")


def test_running_means_somebody_holds_the_runner_lock(tmp_path):
    assert not ds.is_running(tmp_path)
    with runner.single_instance(tmp_path / "runs" / "runner.lock"):
        assert ds.is_running(tmp_path)
    assert not ds.is_running(tmp_path)


def test_trainer_writes_a_heartbeat_the_dashboard_can_read(tmp_path, corpus):  # noqa: F811
    path = tmp_path / "runs" / "status.json"
    train.run("v2", 0, tiny_cfg(), corpus, tmp_path / "r", tmp_path / "res",
              max_steps_now=4, status_file=path, status_extra={"stage": "screen"}, status_every=2)
    s = ds.read_status(tmp_path)
    assert (s["stage"], s["arm"], s["step"], s["steps"]) == ("screen", "v2", 4, 6)
    assert s["loss"] > 0 and s["tok_per_s"] > 0


def test_keys_start_and_stop_training(tmp_path):
    root = _make(tmp_path)
    started = []

    async def scenario():
        app = tui.Dashboard(root, spawn=lambda r: started.append(r))
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.press("s")
            await pilot.pause()
            assert started == [root]
            with runner.single_instance(root / "runs" / "runner.lock"):
                await pilot.press("s")        # already running: must not start a second one
                await pilot.press("x")
                await pilot.pause()
            assert started == [root]
            assert (root / "runs" / "STOP").exists()

    asyncio.run(scenario())


def test_dashboard_renders_with_no_data_at_all(tmp_path):
    async def scenario():
        app = tui.Dashboard(tmp_path, spawn=lambda r: None)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("v", "e")
            await pilot.pause()

    asyncio.run(scenario())
