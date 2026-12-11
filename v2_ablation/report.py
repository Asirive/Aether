"""Per-component tables from results/<stage>/.

    python v2_ablation/report.py screen
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(stage_dir: Path):
    done, partial = {}, {}
    for d in sorted(stage_dir.glob("*_s*")):
        arm, seed = d.name.rsplit("_s", 1)
        if (d / "result.json").exists():
            done[(arm, int(seed))] = json.loads((d / "result.json").read_text())
        elif (d / "log.jsonl").exists():
            rows = (d / "log.jsonl").read_text().splitlines()
            if rows:
                partial[(arm, int(seed))] = json.loads(rows[-1])
    return done, partial


def render(results_dir: Path, stage: str) -> str:
    done, partial = _load(Path(results_dir) / stage)
    lines = [f"# {stage}: held-out loss (nats/token, lower is better)", "",
             "| arm | seed | val loss | perplexity | vs transformer | 2x length | copy gain | tok/s |",
             "|---|---|---|---|---|---|---|---|"]
    for (arm, seed), r in sorted(done.items(), key=lambda kv: kv[1]["val_loss"]):
        base = done.get(("transformer", seed))
        gap = f"{r['val_loss'] - base['val_loss']:+.3f}" if base else "-"
        lines.append(f"| {arm} | {seed} | {r['val_loss']:.3f} | {math.exp(r['val_loss']):.1f} | {gap} | "
                     f"{r['val_loss_long']:.3f} | {r['copy_gain']:+.2f} | {r['tok_per_s']:.0f} |")
    if partial:
        lines += ["", "Unfinished (latest eval, not comparable across different steps):"]
        lines += [f"- {arm} s{seed}: step {r['step']}, val {r['val_loss']:.3f}"
                  for (arm, seed), r in sorted(partial.items())]

    cells = ("transformer", "add_conv", "add_ssm", "v2")
    if all((c, 0) in done for c in cells):
        t, c, s, v = (done[(a, 0)]["val_loss"] for a in cells)
        lines += ["", "## Do conv and SSM help each other? (2 x 2, attention kept in 1 layer of 4)", "",
                  f"- conv alone: {c - t:+.3f}", f"- SSM alone: {s - t:+.3f}", f"- both (v2): {v - t:+.3f}",
                  f"- interaction: {(v - c) - (s - t):+.3f} (negative = the pair beats the sum of its parts; "
                  "positive = they overlap)"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(HERE / "results", sys.argv[1] if len(sys.argv) > 1 else "screen"))
