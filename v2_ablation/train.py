"""Train one arm, resumably.

    python v2_ablation/train.py --stage screen --arm v2 --seed 0

Exit codes: 0 finished, 3 paused (deadline reached; run again to continue), 1 error.
Checkpoints go to runs/<stage>/<arm>_s<seed>/ (git-ignored); log.jsonl and result.json go to
results/<stage>/<arm>_s<seed>/ (small, committed).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Must be set before torch is imported. Flash attention on RDNA3 is flagged experimental, and
# without it attention memory spills out of 8 GB and training is ~15x slower.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.pop("SSLKEYLOGFILE", None)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import arms  # noqa: E402
import data  # noqa: E402

EXIT_DONE, EXIT_FAILED, EXIT_PAUSED = 0, 1, 3


@dataclass
class TrainConfig:
    batch: int
    seq: int
    steps: int
    lr: float
    warmup: int
    eval_every: int
    ckpt_every: int
    eval_windows: int
    device: str
    dims: arms.Dims = field(default_factory=arms.Dims)
    weight_decay: float = 0.1
    min_lr_ratio: float = 0.1
    clip: float = 1.0


def forward_hidden(model, ids: torch.Tensor, checkpoint_blocks: bool):
    """Same computation as AetherForCausalLM.forward, with per-block activation checkpointing."""
    x = model.token_embedding(ids)
    router = model.mod_router
    gate, cap_total = None, x.new_zeros((), dtype=torch.float32)
    for i, block in enumerate(model.blocks):
        if router is not None and i in router.points:
            gate, cap = router.gate(x, router.points.index(i))
            cap_total = cap_total + cap
        if checkpoint_blocks:
            y = checkpoint(lambda t, b=block: b(t)[0], x, use_reentrant=False)
        else:
            y = block(x)[0]
        x = y if gate is None else gate * y + (1.0 - gate) * x
    return model.norm(x), model.config.mod_loss_weight * cap_total


def _ce_sum(model, hidden, targets):
    return F.cross_entropy(model._compute_logits(hidden).float(), targets, reduction="sum")


def lm_loss(model, hidden, ids, chunk: int = 2048) -> torch.Tensor:
    """Next-token cross entropy without holding all (tokens x vocab) logits at once."""
    h = hidden[:, :-1].reshape(-1, hidden.size(-1))
    y = ids[:, 1:].reshape(-1)
    total = h.new_zeros((), dtype=torch.float32)
    for s in range(0, y.numel(), chunk):
        if torch.is_grad_enabled():
            total = total + checkpoint(_ce_sum, model, h[s : s + chunk], y[s : s + chunk], use_reentrant=False)
        else:
            total = total + _ce_sum(model, h[s : s + chunk], y[s : s + chunk])
    return total / y.numel()


def _autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def val_loss(model, windows: torch.Tensor, device, batch: int) -> float:
    total, n = 0.0, 0
    for i in range(0, len(windows), batch):
        ids = windows[i : i + batch].to(device)
        with _autocast(device):
            hidden, _ = forward_hidden(model, ids, False)
            total += lm_loss(model, hidden, ids).item() * len(ids)
        n += len(ids)
    return total / n


@torch.no_grad()
def copy_gain(model, tokens: np.ndarray, device, seq: int, batch: int, n: int = 32) -> float:
    """Loss on a held-out span minus loss on its immediate repeat. > 0 means it retrieves."""
    span = seq // 4
    spans = data.eval_windows(tokens, n, span)
    ids = torch.cat([spans, spans], dim=1)
    first, second = 0.0, 0.0
    for i in range(0, n, batch):
        x = ids[i : i + batch].to(device)
        with _autocast(device):
            hidden, _ = forward_hidden(model, x, False)
            logp = model._compute_logits(hidden[:, :-1]).float().log_softmax(-1)
        nll = -logp.gather(-1, x[:, 1:, None]).squeeze(-1)
        first += nll[:, : span - 1].mean().item() * len(x)
        second += nll[:, span:].mean().item() * len(x)
    return (first - second) / n


def _lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cos)


def _optimizer(model, cfg: TrainConfig, device):
    no_decay_names = ("A_log", "dt_bias", ".D", "norm", "pool", "bias")
    decay, plain = [], []
    for name, p in model.named_parameters():
        (plain if p.ndim < 2 or any(s in name for s in no_decay_names) else decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": plain, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(0.9, 0.95), fused=device.type == "cuda")


def pick_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    for i in range(torch.cuda.device_count()):   # device 0 on this PC is the integrated GPU
        if name in torch.cuda.get_device_name(i):
            torch.cuda.set_device(i)
            return torch.device("cuda", i)
    raise RuntimeError(f"no GPU named {name!r}; refusing to fall back to CPU silently")


def _replace(src: Path, dst: Path, tries: int = 12) -> None:
    """os.replace that outlasts a virus scanner or indexer holding the file (Windows)."""
    for attempt in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(min(10.0, 0.5 * 2 ** attempt))


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    _replace(tmp, path)


def run(arm: str, seed: int, cfg: TrainConfig, corpus, run_dir: Path, res_dir: Path,
        deadline: float = math.inf, max_steps_now: int | None = None,
        stop_file: Path | None = None, status_file: Path | None = None, status_extra: dict | None = None,
        status_every: int = 10, log=lambda s: None) -> str:
    """Train until done, the deadline, max_steps_now, or stop_file appearing. Returns "done" or "paused"."""
    train_tokens, val_tokens = corpus
    run_dir, res_dir = Path(run_dir), Path(res_dir)
    if (res_dir / "result.json").exists():
        return "done"
    run_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg.device)

    settings = {k: v for k, v in asdict(cfg).items()
                if k not in ("device", "eval_every", "ckpt_every")}
    settings.update(arm=arm, seed=seed, train_tokens_on_disk=len(train_tokens))

    torch.manual_seed(seed)
    model = arms.build(arm, cfg.dims).to(device)
    opt = _optimizer(model, cfg, device)
    state = dict(step=0, loss_sum=0.0, loss_n=0, seconds=0.0, skipped=0, bad_in_a_row=0, max_grad=0.0)
    ckpt_path, log_path = run_dir / "ckpt.pt", res_dir / "log.jsonl"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ck["settings"] != json.dumps(settings, sort_keys=True):
            raise RuntimeError(f"{ckpt_path} was made with different settings; move it away to restart")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
    # Drop log rows written after the checkpoint we are resuming from.
    rows = log_path.read_text().splitlines() if log_path.exists() else []
    log_path.write_text("".join(r + "\n" for r in rows if json.loads(r)["step"] <= state["step"]))

    def save():
        _atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state,
                          settings=json.dumps(settings, sort_keys=True)), ckpt_path)

    beat_at = [time.time(), state["step"]]
    last_beat = {"loss": None, "tok_per_s": None}

    def beat(phase: str, loss_value: float | None = None) -> None:
        """Small heartbeat file for the dashboard."""
        if status_file is None:
            return
        now = time.time()
        if loss_value is not None:
            done_steps = state["step"] - beat_at[1]
            last_beat["loss"] = loss_value
            if done_steps and now > beat_at[0]:
                last_beat["tok_per_s"] = done_steps * cfg.batch * cfg.seq / (now - beat_at[0])
            beat_at[:] = [now, state["step"]]
        info = dict(status_extra or {}, arm=arm, seed=seed, step=state["step"], steps=cfg.steps,
                    phase=phase, time=now, **last_beat)
        if device.type == "cuda":
            info.update(vram_gb=torch.cuda.max_memory_reserved() / 1e9,
                        vram_total_gb=torch.cuda.get_device_properties(device).total_memory / 1e9)
        try:
            status_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = status_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(info), encoding="utf-8")
            os.replace(tmp, status_file)
        except OSError:
            pass          # the dashboard is reading it right now; the next beat will land

    beat("starting")
    windows = data.eval_windows(val_tokens, cfg.eval_windows, cfg.seq)
    done_now = 0
    clock = time.time()
    while state["step"] < cfg.steps:
        if (time.time() >= deadline or (max_steps_now is not None and done_now >= max_steps_now)
                or (stop_file is not None and stop_file.exists())):
            state["seconds"] += time.time() - clock
            save()
            beat("stopped")
            log(f"{arm}: paused at step {state['step']}/{cfg.steps}")
            return "paused"
        step = state["step"]
        ids = data.train_batch(train_tokens, step, cfg.batch, cfg.seq, seed).to(device)
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, cfg)
        with _autocast(device):
            hidden, aux = forward_hidden(model, ids, True)
            loss = lm_loss(model, hidden, ids)
        (loss + aux).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip).item()
        value = loss.item()
        if math.isfinite(norm) and math.isfinite(value):
            opt.step()
            state["loss_sum"] += value
            state["loss_n"] += 1
            state["max_grad"] = max(state["max_grad"], norm)
            state["bad_in_a_row"] = 0
        else:
            state["skipped"] += 1
            state["bad_in_a_row"] += 1
            if state["bad_in_a_row"] >= 20:
                raise FloatingPointError(f"{arm}: 20 non-finite steps in a row at step {step}")
        opt.zero_grad(set_to_none=True)
        state["step"] = step + 1
        done_now += 1
        if state["step"] % status_every == 0:
            beat("training", value)
            beat_at[0] = time.time()

        if state["step"] % cfg.eval_every == 0 or state["step"] == cfg.steps:
            state["seconds"] += time.time() - clock
            beat("evaluating")
            model.eval()
            row = dict(step=state["step"], tokens=state["step"] * cfg.batch * cfg.seq,
                       train_loss=state["loss_sum"] / max(1, state["loss_n"]),
                       val_loss=val_loss(model, windows, device, cfg.batch),
                       copy_gain=copy_gain(model, val_tokens, device, cfg.seq, cfg.batch),
                       tok_per_s=state["step"] * cfg.batch * cfg.seq / max(1e-9, state["seconds"]),
                       max_grad=state["max_grad"], skipped=state["skipped"], lr=opt.param_groups[0]["lr"])
            model.train()
            with open(log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            log(f"{arm} s{seed} step {row['step']}/{cfg.steps} train {row['train_loss']:.3f} "
                f"val {row['val_loss']:.3f} copy {row['copy_gain']:+.2f} {row['tok_per_s']:.0f} tok/s")
            state.update(loss_sum=0.0, loss_n=0, max_grad=0.0)
            clock = time.time()
            beat_at[:] = [clock, state["step"]]       # evaluation time is not training speed
        if state["step"] % cfg.ckpt_every == 0:
            state["seconds"] += time.time() - clock
            save()
            clock = time.time()

    beat("final evaluation")
    model.eval()
    long_n = max(1, cfg.eval_windows // 2)
    result = dict(
        arm=arm, seed=seed, what=arms.ARMS[arm].what, steps=cfg.steps,
        tokens=cfg.steps * cfg.batch * cfg.seq, params=model.num_parameters(),
        val_loss=val_loss(model, data.eval_windows(val_tokens, cfg.eval_windows * 4, cfg.seq), device, cfg.batch),
        val_loss_long=val_loss(model, data.eval_windows(val_tokens, long_n, cfg.seq * 2), device,
                               max(1, cfg.batch // 2)),
        copy_gain=copy_gain(model, val_tokens, device, cfg.seq, cfg.batch, n=128),
        tok_per_s=cfg.steps * cfg.batch * cfg.seq / max(1e-9, state["seconds"]),
        skipped=state["skipped"],
    )
    weights = {k: (v.half() if device.type == "cuda" else v).cpu() for k, v in model.state_dict().items()}
    _atomic_save(weights, run_dir / "final.pt")
    tmp = res_dir / "result.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    _replace(tmp, res_dir / "result.json")
    ckpt_path.unlink(missing_ok=True)
    log(f"{arm} s{seed} DONE val {result['val_loss']:.4f}")
    return "done"


def stage_config(stage: str, device: str = "RX 7600") -> TrainConfig:
    s = arms.STAGES[stage]
    return TrainConfig(batch=s["batch"], seq=s["seq"], lr=s["lr"], warmup=s["warmup"],
                       steps=s["tokens"] // (s["batch"] * s["seq"]), eval_every=s["eval_every"],
                       ckpt_every=s["ckpt_every"], eval_windows=s["eval_windows"], device=device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(arms.STAGES))
    ap.add_argument("--arm", required=True, choices=list(arms.ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=math.inf, help="unix time to pause at")
    ap.add_argument("--max-steps-now", type=int, default=None)
    ap.add_argument("--device", default="RX 7600")
    a = ap.parse_args()
    name = f"{a.arm}_s{a.seed}"
    status = run(a.arm, a.seed, stage_config(a.stage, a.device), data.load(),
                 HERE / "runs" / a.stage / name, HERE / "results" / a.stage / name,
                 deadline=a.deadline, max_steps_now=a.max_steps_now, stop_file=HERE / "runs" / "STOP",
                 status_file=HERE / "runs" / "status.json", status_extra={"stage": a.stage},
                 log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
    return EXIT_DONE if status == "done" else EXIT_PAUSED


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore", message=".*experimental.*")
    sys.exit(main())
