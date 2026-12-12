"""Everything the dashboard shows, read from the files the trainer and runner write.

No torch import here, so the dashboard starts instantly and uses no GPU memory.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import runner

HERE = Path(__file__).resolve().parent

_ERROR = re.compile(r"Traceback|\b\w*Error\b|Exception|failed with exit code|CUDA error|non-finite|another runner")
_ARMS_CACHE: dict = {}
_ARMS_MTIME: float | None = None


def is_error(line: str) -> bool:
    return "Warning" not in line and bool(_ERROR.search(line))


def stage_info() -> dict:
    """{stage: {tokens, tokens_per_step, queue, what}} read from arms.py without importing torch."""
    global _ARMS_MTIME
    path = HERE / "arms.py"
    mtime = path.stat().st_mtime
    if _ARMS_MTIME != mtime or not _ARMS_CACHE:   # re-read when arms.py changes (queue edits)
        _ARMS_CACHE.clear()
        _ARMS_MTIME = mtime
        src = path.read_text(encoding="utf-8")
        start = src.index("# Settings shared by every arm")
        space: dict = {}
        exec(compile(src[start:], "arms.py", "exec"), space)      # plain dicts, no imports
        what = dict(re.findall(r'"(\w+)": Arm\([^\n]*?(?:\n\s*)?[^\n]*?what="([^"]+)"', src))
        for name, s in space["STAGES"].items():
            _ARMS_CACHE[name] = dict(tokens=s["tokens"], per_step=s["batch"] * s["seq"],
                                     queue=s["queue"], what=what)
    return _ARMS_CACHE


def read_status(root: Path) -> dict | None:
    try:
        return json.loads((root / "runs" / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_rows(path: Path) -> list[dict]:
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass          # a half-written last line
    except OSError:
        pass
    return rows


def log_tail(root: Path, n: int = 400) -> list[str]:
    try:
        with open(root / "runs" / "nightly.log", "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 120_000))
            return f.read().decode("utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def is_running(root: Path) -> bool:
    lock = root / "runs" / "runner.lock"
    if not lock.exists():
        return False
    try:
        with runner.single_instance(lock):
            return False
    except runner.AlreadyRunning:
        return True


@dataclass
class Row:
    arm: str
    seed: int
    what: str
    state: str                 # done | running | paused | failed | waiting
    step: int = 0
    steps: int = 0
    val_loss: float | None = None
    gap: float | None = None   # vs transformer, same seed; same step while unfinished
    copy_gain: float | None = None
    tok_per_s: float | None = None


def queue_rows(root: Path, stage: str, status: dict | None, running: bool) -> list[Row]:
    info = stage_info()[stage]
    steps = info["tokens"] // info["per_step"]
    failed = " ".join(line for line in log_tail(root) if "failed with exit code" in line)
    out = []
    queue = list(info["queue"])
    if status and status.get("stage") == stage and (status.get("arm"), status.get("seed")) not in queue:
        queue.insert(0, (status["arm"], status["seed"]))   # a run the queue no longer names
    for arm, seed in queue:
        d = root / "results" / stage / f"{arm}_s{seed}"
        base = root / "results" / stage / f"transformer_s{seed}"
        row = Row(arm, seed, info["what"].get(arm, ""), "waiting", steps=steps)
        log = read_rows(d / "log.jsonl")
        if log:
            last = log[-1]
            row.step, row.val_loss = last["step"], last.get("val_loss")
            row.copy_gain, row.tok_per_s = last.get("copy_gain"), last.get("tok_per_s")
            row.state = "paused"
        try:
            result = json.loads((d / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            result = None
        here = bool(status) and (status.get("stage"), status.get("arm"), status.get("seed")) == (stage, arm, seed)
        if result:
            row.state, row.step = "done", result.get("steps", steps)
            row.val_loss, row.copy_gain = result.get("val_loss"), result.get("copy_gain")
            row.tok_per_s = result.get("tok_per_s")
            try:
                base_final = json.loads((base / "result.json").read_text(encoding="utf-8"))["val_loss"]
                row.gap = row.val_loss - base_final if arm != "transformer" else None
            except (OSError, ValueError, KeyError):
                pass
        else:
            if here:
                row.step = status["step"]
                row.state = "running" if running else "paused"
            elif f"{stage}/{arm}_s{seed} failed" in failed:
                row.state = "failed"
            if log and arm != "transformer":
                at = {r["step"]: r.get("val_loss") for r in read_rows(base / "log.jsonl")}
                if log[-1]["step"] in at:
                    row.gap = log[-1]["val_loss"] - at[log[-1]["step"]]
        out.append(row)
    return out


def curves(root: Path, stage: str, arms: list[tuple[str, int]]) -> dict[str, tuple[list, list]]:
    out = {}
    for arm, seed in arms:
        rows = [r for r in read_rows(root / "results" / stage / f"{arm}_s{seed}" / "log.jsonl")
                if r.get("val_loss") is not None]
        if rows:
            out[arm if seed == 0 else f"{arm} s{seed}"] = (
                [r["tokens"] / 1e6 for r in rows], [r["val_loss"] for r in rows])
    return out


def seconds_left(rows: list[Row], per_step: int, speed: float) -> float:
    return sum((r.steps - r.step) * per_step for r in rows if r.state != "done") / max(speed, 1.0)
