"""Resume the ablation queue. Safe to start every night: finished runs are skipped, the
unfinished one continues from its checkpoint, and it pauses itself after --hours.

    python v2_ablation/runner.py --hours 8

Or double-click start.bat / stop.bat / status.bat. stop.bat creates runs/STOP: the current
run saves its checkpoint and the queue exits.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

EXIT_DONE, EXIT_FAILED, EXIT_PAUSED = 0, 1, 3


class AlreadyRunning(RuntimeError):
    pass


@contextmanager
def single_instance(lock: Path):
    """OS file lock: released automatically even if the process is killed."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    f = open(lock, "a+")
    try:
        try:
            f.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise AlreadyRunning(f"another runner holds {lock}") from e
        yield
    finally:
        f.close()


def run_queue(items, results_dir: Path, launch, deadline: float, retries: int = 2,
              wait: float = 60.0, log=lambda s: None, stop_requested=lambda: False) -> None:
    """items: (stage, arm, seed). A GPU crash is retried from the last checkpoint."""
    for stage, arm, seed in items:
        if (results_dir / stage / f"{arm}_s{seed}" / "result.json").exists():
            continue
        for attempt in range(retries + 1):
            if time.time() >= deadline or stop_requested():
                return
            log(f"start {stage}/{arm}_s{seed} (attempt {attempt + 1})")
            code = launch(stage, arm, seed)
            if code == EXIT_DONE:
                break
            if code == EXIT_PAUSED:
                return
            log(f"{stage}/{arm}_s{seed} failed with exit code {code}")
            time.sleep(wait)


def keep_awake(on: bool) -> None:
    if os.name == "nt":   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED; the screen may still turn off
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


def main() -> int:
    import arms
    import report

    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0, help="pause after this long (0 = no limit)")
    ap.add_argument("--stages", nargs="+", default=["screen", "main"], choices=list(arms.STAGES))
    a = ap.parse_args()
    deadline = time.time() + a.hours * 3600 if a.hours > 0 else math.inf
    log_file = HERE / "runs" / "nightly.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def launch(stage: str, arm: str, seed: int) -> int:
        # A separate process per run: a GPU kernel crash cannot take the queue down.
        cmd = [sys.executable, "-u", str(HERE / "train.py"), "--stage", stage, "--arm", arm,
               "--seed", str(seed), "--deadline", str(deadline)]
        with open(log_file, "a", encoding="utf-8") as f, subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:      # show progress in the window and keep it in the log
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
        return proc.returncode

    items = [(s, arm, seed) for s in a.stages for arm, seed in arms.STAGES[s]["queue"]]
    try:
        with single_instance(HERE / "runs" / "runner.lock"):
            stop = HERE / "runs" / "STOP"
            stop.unlink(missing_ok=True)      # left over from the last stop.bat
            keep_awake(True)
            log(f"runner started: stages {a.stages}, hours {a.hours}")
            try:
                run_queue(items, HERE / "results", launch, deadline, log=log, stop_requested=stop.exists)
            finally:
                keep_awake(False)
                for stage in a.stages:
                    out = HERE / "results" / f"REPORT_{stage}.md"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(report.render(HERE / "results", stage), encoding="utf-8")
                log("runner stopped")
    except AlreadyRunning as e:
        log(str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
