"""Live dashboard for the ablation queue.

    python v2_ablation/tui.py          (or double-click dashboard.bat)

It only watches and signals: training runs in its own process, so closing the dashboard never
stops a run. S starts, X saves and stops, V switches stage, E filters the log to errors.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rich.table import Table  # noqa: E402
from rich.text import Text  # noqa: E402
from textual.app import App, ComposeResult  # noqa: E402
from textual.containers import Horizontal, Vertical  # noqa: E402
from textual.theme import Theme  # noqa: E402
from textual.widgets import DataTable, Footer, ProgressBar, RichLog, Static  # noqa: E402
from textual_plotext import PlotextPlot  # noqa: E402

import dashboard_state as ds  # noqa: E402

STATE_STYLE = {
    "done": ("✔ done", "#4ade80"), "running": ("▶ running", "bold #38bdf8"),
    "paused": ("❚❚ paused", "#fbbf24"), "failed": ("✖ failed", "bold #f87171"),
    "waiting": ("· waiting", "#64748b"),
}
LINE_COLORS = {"transformer": (148, 163, 184), "v2": (56, 189, 248)}
EXTRA_COLORS = [(251, 191, 36), (74, 222, 128), (244, 114, 182)]


def spawn_runner(root: Path) -> None:
    """Start the queue in its own hidden console so it outlives this window."""
    (root / "runs").mkdir(parents=True, exist_ok=True)
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    python = Path(sys.executable).with_name("python.exe") if sys.platform == "win32" else Path(sys.executable)
    with open(root / "runs" / "nightly.log", "a", encoding="utf-8") as err:
        subprocess.Popen([str(python), "-u", str(HERE / "runner.py"), "--hours", "0"],
                         cwd=HERE.parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=err, creationflags=flags)


def _dur(seconds: float) -> str:
    m = int(seconds // 60)
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m}m"


class Dashboard(App):
    TITLE = "Aether ablation lab"
    CSS = """
    Screen { background: #0b1020; color: #e2e8f0; }
    #header { height: 3; padding: 1 2 0 2; background: #111a33; }
    #top { height: 16; }
    .panel { border: round #334155; border-title-color: #93c5fd; border-title-style: bold;
             border-subtitle-color: #64748b; background: #0f172a; padding: 0 1; }
    #now { width: 52; }
    #chart { width: 1fr; }
    ProgressBar { width: 100%; margin: 0 0 1 0; }
    ProgressBar Bar { width: 1fr; }
    ProgressBar Bar > .bar--bar { color: #38bdf8; }
    ProgressBar Bar > .bar--complete { color: #4ade80; }
    #queue { height: 1fr; min-height: 8; }
    DataTable { background: #0f172a; }
    DataTable > .datatable--header { background: #1e293b; color: #93c5fd; text-style: bold; }
    #logbox { height: 10; }
    RichLog { background: #0f172a; }
    Footer { background: #111a33; }
    """
    BINDINGS = [
        ("s", "start", "Start / resume"),
        ("x", "stop", "Save & stop"),
        ("v", "stage", "Screen / main"),
        ("e", "errors", "Errors only"),
        ("q", "quit", "Close (training keeps going)"),
    ]

    def __init__(self, root: Path = HERE, spawn=spawn_runner) -> None:
        super().__init__()
        self.root, self.spawn = Path(root), spawn
        self.view_stage: str | None = None      # None = follow whatever is training
        self.errors_only = False
        self._log_seen: tuple = ()
        self._chart_seen: tuple = ()
        self._starting_until = 0.0

    # ---- layout ----------------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Static(id="header")
        with Horizontal(id="top"):
            with Vertical(id="now", classes="panel"):
                yield Static(id="now_title")
                yield ProgressBar(id="progress", total=100, show_eta=False)
                yield Static(id="now_stats")
            with Vertical(id="chart", classes="panel"):
                yield PlotextPlot(id="plot")
        with Vertical(id="queue", classes="panel"):
            yield DataTable(id="table", cursor_type="none", zebra_stripes=True)
        with Vertical(id="logbox", classes="panel"):
            yield RichLog(id="log", wrap=True, min_width=20, highlight=False)
        yield Footer()

    def on_mount(self) -> None:
        # The plot takes its colours from the app theme.
        self.register_theme(Theme(name="aether", primary="#38bdf8", accent="#fbbf24", dark=True,
                                  background="#0b1020", surface="#0f172a", panel="#111a33",
                                  foreground="#e2e8f0"))
        self.theme = "aether"
        self.query_one("#now").border_title = "Now training"
        self.query_one(DataTable).add_columns(
            "Arm", "What changes", "Status", "Progress", "Val loss", "vs transformer", "Copy", "tok/s")
        self.call_after_refresh(self.refresh_all)           # after layout, so the log knows its width
        self.set_interval(2.0, self.refresh_all)

    def on_resize(self) -> None:
        self._log_seen = ()                                 # rewrap the log at the new width

    # ---- actions ---------------------------------------------------------------------
    def action_start(self) -> None:
        if ds.is_running(self.root) or time.time() < self._starting_until:
            self.notify("Training is already running.", severity="warning")
            return
        self.spawn(self.root)
        self._starting_until = time.time() + 15
        self.notify("Starting. It resumes from the last checkpoint.")
        self.refresh_all()

    def action_stop(self) -> None:
        if not ds.is_running(self.root):
            self.notify("Nothing is running.", severity="warning")
            return
        (self.root / "runs" / "STOP").touch()
        self.notify("Saving the checkpoint, then stopping.")
        self.refresh_all()

    def action_stage(self) -> None:
        names = list(ds.stage_info())
        self.view_stage = names[(names.index(self._stage(ds.read_status(self.root))) + 1) % len(names)]
        self.refresh_all()

    def action_errors(self) -> None:
        self.errors_only = not self.errors_only
        self._log_seen = ()
        self.refresh_all()

    # ---- refresh ---------------------------------------------------------------------
    def _stage(self, status: dict | None) -> str:
        return self.view_stage or (status or {}).get("stage") or next(iter(ds.stage_info()))

    def refresh_all(self) -> None:
        running = ds.is_running(self.root)
        status = ds.read_status(self.root)
        stage = self._stage(status)
        rows = ds.queue_rows(self.root, stage, status, running)
        lines = ds.log_tail(self.root)
        self._header(running, status, lines)
        self._now(running, status)
        self._table(stage, rows)
        self._chart(stage, status)
        self._log(lines)

    def _header(self, running: bool, status: dict | None, lines: list[str]) -> None:
        age = time.time() - status["time"] if status else None
        last_start = max((i for i, s in enumerate(lines) if "runner started" in s), default=0)
        errors = sum(ds.is_error(s) for s in lines[last_start:])
        if running and (self.root / "runs" / "STOP").exists():
            badge = Text(" ◼ STOPPING ", style="bold black on #fbbf24")
        elif running and age is not None and age > 900:
            badge = Text(f" ⚠ NO PROGRESS {_dur(age)} ", style="bold black on #fbbf24")
        elif running:
            badge = Text(" ● RUNNING ", style="bold black on #4ade80")
        elif time.time() < self._starting_until:
            badge = Text(" … STARTING ", style="bold black on #38bdf8")
        else:
            badge = Text(" ■ STOPPED ", style="bold white on #475569")
        grid = Table.grid(expand=True)
        grid.add_column()
        grid.add_column(justify="right")
        left = Text("AETHER  ABLATION LAB   ", style="bold #e2e8f0")
        left.append_text(badge)
        right = Text()
        right.append(f"{errors} error{'s' if errors != 1 else ''} this run   ",
                     style="bold #f87171" if errors else "#4ade80")
        right.append(time.strftime("%a %H:%M:%S"), style="#94a3b8")
        grid.add_row(left, right)
        self.query_one("#header", Static).update(grid)

    def _now(self, running: bool, status: dict | None) -> None:
        title, bar = self.query_one("#now_title", Static), self.query_one(ProgressBar)
        stats = self.query_one("#now_stats", Static)
        if not status:
            title.update(Text("Nothing has run yet. Press S to start.", style="#94a3b8"))
            bar.update(total=100, progress=0)
            stats.update("")
            return
        info = ds.stage_info()[status["stage"]]
        title.update(Text.assemble(
            (f"{status['arm']}", "bold #38bdf8"), (f"  seed {status['seed']} · {status['stage']}\n", "#64748b"),
            (info["what"].get(status["arm"], ""), "#cbd5e1")))
        bar.update(total=status["steps"], progress=status["step"])
        speed = status.get("tok_per_s") or 0.0
        left_arm = (status["steps"] - status["step"]) * info["per_step"] / max(speed, 1.0)
        queue = ds.queue_rows(self.root, status["stage"], status, running)
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="#64748b", width=12)
        grid.add_column(style="bold #e2e8f0")
        grid.add_row("step", f"{status['step']:,} / {status['steps']:,}")
        grid.add_row("phase", status.get("phase", "?") if running else "stopped")
        grid.add_row("train loss", f"{status['loss']:.3f}" if status.get("loss") is not None else "-")
        grid.add_row("speed", f"{speed:,.0f} tok/s" if speed else "-")
        if status.get("vram_total_gb"):
            used, total = status["vram_gb"], status["vram_total_gb"]
            grid.add_row("GPU memory", Text(f"{used:.1f} / {total:.1f} GB",
                                            style="bold #f87171" if used > 0.85 * total else "bold #e2e8f0"))
        grid.add_row("arm left", _dur(left_arm) if speed else "-")
        grid.add_row("stage left", _dur(ds.seconds_left(queue, info["per_step"], speed)) if speed else "-")
        grid.add_row("updated", f"{_dur(time.time() - status['time'])} ago")
        stats.update(grid)

    def _table(self, stage: str, rows: list[ds.Row]) -> None:
        box = self.query_one("#queue")
        done = sum(r.state == "done" for r in rows)
        box.border_title = f"Queue · {stage} · {done}/{len(rows)} done"
        box.border_subtitle = "lower loss is better · negative gap beats the transformer · V switches stage"
        table = self.query_one(DataTable)
        table.clear()
        for r in rows:
            label, style = STATE_STYLE[r.state]
            frac = r.step / r.steps if r.steps else 0.0
            meter = Text("━" * round(frac * 12), style="#38bdf8" if r.state != "done" else "#4ade80")
            meter.append("━" * (12 - round(frac * 12)), style="#1e293b" if r.state == "waiting" else "#334155")
            meter.append(f" {frac:4.0%}", style="#94a3b8")
            gap = Text("-", style="#64748b")
            if r.gap is not None:
                gap = Text(f"{r.gap:+.3f}", style="bold #4ade80" if r.gap < -0.005
                           else "bold #f87171" if r.gap > 0.005 else "#cbd5e1")
            table.add_row(
                Text(r.arm if r.seed == 0 else f"{r.arm} s{r.seed}", style="bold"),
                Text(r.what, style="#94a3b8"), Text(label, style=style), meter,
                "-" if r.val_loss is None else f"{r.val_loss:.3f}", gap,
                "-" if r.copy_gain is None else f"{r.copy_gain:+.2f}",
                "-" if r.tok_per_s is None else f"{r.tok_per_s:,.0f}")

    def _chart(self, stage: str, status: dict | None) -> None:
        names = [("transformer", 0), ("v2", 0)]
        if status and status.get("stage") == stage and (status["arm"], status["seed"]) not in names:
            names.append((status["arm"], status["seed"]))
        data = ds.curves(self.root, stage, names)
        key = (stage, tuple((n, len(x)) for n, (x, _) in data.items()))
        if key == self._chart_seen:
            return
        self._chart_seen = key
        self.query_one("#chart").border_title = f"Held-out loss · {stage}"
        widget = self.query_one(PlotextPlot)
        plt = widget.plt
        plt.clear_data()
        plt.clear_figure()
        extra = iter(EXTRA_COLORS)
        for name, (x, y) in data.items():
            plt.plot(x, y, label=name, color=LINE_COLORS.get(name) or next(extra), marker="braille")
        plt.xlabel("million tokens")
        if not data:
            plt.title("first points appear after the first evaluation (step 250)")
        widget.refresh()

    def _log(self, lines: list[str]) -> None:
        box = self.query_one("#logbox")
        box.border_title = "Log · errors only" if self.errors_only else "Log"
        shown = [s for s in lines if not self.errors_only or ds.is_error(s)][-200:]
        key = (self.errors_only, len(shown), shown[-1] if shown else "")
        if key == self._log_seen:
            return
        self._log_seen = key
        log = self.query_one(RichLog)
        log.clear()
        if not shown:
            log.write(Text("No errors." if self.errors_only else "Nothing logged yet.", style="#64748b"))
        for s in shown:
            style = ("bold #f87171" if ds.is_error(s) else "#fbbf24" if "Warning" in s or "paused" in s
                     else "#4ade80" if "DONE" in s else "#cbd5e1")
            log.write(Text(s, style=style), width=log.scrollable_content_region.width or None)


if __name__ == "__main__":
    Dashboard().run()
