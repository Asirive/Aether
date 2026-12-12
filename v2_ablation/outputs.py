"""Output tests for finished runs: what the models do, not just their training loss.

    python v2_ablation/outputs.py --stage main            # every finished main run
    python v2_ablation/outputs.py --stage main --arms v2 transformer

Scores, per finished run (results/outputs/<stage>/<arm>_s<seed>.json):
  blimp        grammar: share of 67,000 sentence pairs where the good sentence is likelier
  lambada      last word of a passage that needs the whole passage (accuracy, loss)
  recall       a fact ("The secret number of Ana is 417.") buried N tokens back, then asked
               for: accuracy picking the right number out of 10, and log-prob gain over the 9
  val_loss_at  held-out loss on 2,048-token inputs (4x the 512 the models trained on)
  decode       generation speed (ms per token) and decode memory at 256 / 1,024 / 2,048 tokens
  samples      short continuations of fixed prompts, to read

Run it when the GPU is free: it refuses while the training runner is running (--force overrides).
Already-scored runs are skipped, so it can be stopped and restarted at any time.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

import arms

HERE = Path(__file__).resolve().parent
EVAL_DIR = HERE / "data" / "eval"
EOS = 50256

NAMES = ["Ana", "Ben", "Clara", "David", "Elena", "Farid", "Grace", "Hugo", "Ines", "Jamal",
         "Kenji", "Lena", "Marco", "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Samir", "Tara"]
RECALL_DISTANCES = (64, 256, 448, 960, 1984)     # first three inside the 512 trained, last two past it
PROMPTS = [
    "The most important thing about learning to read is",
    "In the middle of the forest, the children found",
    "Water boils at 100 degrees Celsius because",
    "The history of the printing press begins",
    "To make a simple bridge out of paper, you",
]


@dataclass
class Trial:
    ids: list[int]
    answer: int
    candidates: list[int]          # answer first, then distractors never shown in ids


@dataclass
class EvalData:
    blimp: list[tuple[list[int], list[int]]]
    lambada: list[tuple[list[int], list[int]]]
    recall: dict[int, list[Trial]]
    prompts: list[list[int]]
    decode: Callable[[list[int]], str]
    long_val: torch.Tensor                       # (n, length) held-out windows
    blimp_fields: list[str] = field(default_factory=list)


def _autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda"))


def _padded(seqs: list[list[int]], device) -> tuple[torch.Tensor, list[int]]:
    width = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), width, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
    return ids.to(device), [len(s) for s in seqs]


@torch.no_grad()
def _logprobs(model, ids: torch.Tensor) -> torch.Tensor:
    return model(ids, return_logits=True)["logits"].float().log_softmax(-1)


@torch.no_grad()
def sequence_logprobs(model, seqs: list[list[int]], device, batch: int = 64) -> list[float]:
    """Sum over each sequence of log p(token | everything before it). Right padding is harmless:
    the models are causal, so padding after a sequence never changes its own scores."""
    out = []
    for i in range(0, len(seqs), batch):
        chunk = seqs[i : i + batch]
        ids, lens = _padded(chunk, device)
        with _autocast(device):
            logp = _logprobs(model, ids)
        tok = logp[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
        for row, n in zip(tok, lens):
            out.append(row[: n - 1].sum().item())
    return out


def blimp_accuracy(model, pairs, device) -> float:
    lp = sequence_logprobs(model, [s for pair in pairs for s in pair], device)
    return float(np.mean([g > b for g, b in zip(lp[0::2], lp[1::2])]))


def lambada_split(text: str, encode) -> tuple[list[int], list[int]]:
    text = text.rstrip()
    cut = text.rfind(" ")
    return encode(text[:cut]), encode(text[cut:])


@torch.no_grad()
def lambada_accuracy(model, items, device, batch: int = 32) -> tuple[float, float]:
    """Right when every token of the last word is the model's top guess. Also mean loss per token."""
    hits, nll, n_tok = [], 0.0, 0
    for i in range(0, len(items), batch):
        chunk = items[i : i + batch]
        ids, _ = _padded([c + t for c, t in chunk], device)
        with _autocast(device):
            logp = _logprobs(model, ids)
        for row, (ctx, tgt) in zip(logp, chunk):
            pos = torch.arange(len(ctx) - 1, len(ctx) - 1 + len(tgt), device=device)
            want = torch.tensor(tgt, device=device)
            hits.append(bool((row[pos].argmax(-1) == want).all()))
            nll -= row[pos, want].sum().item()
            n_tok += len(tgt)
    return float(np.mean(hits)), nll / n_tok


def make_recall_trials(filler: np.ndarray, encode, names, numbers, distance: int, n: int, rng,
                       n_candidates: int = 10) -> list[Trial]:
    singles = {}
    for num in numbers:
        ids = encode(" " + num)
        if len(ids) == 1:
            singles[num] = ids[0]
    trials = []
    for _ in range(n):
        name = names[rng.integers(len(names))]
        num = list(singles)[rng.integers(len(singles))]
        start = int(rng.integers(0, len(filler) - distance))
        ids = (encode(f" The secret number of {name} is {num}.")
               + [int(t) for t in filler[start : start + distance]]
               + encode(f" The secret number of {name} is"))
        unseen = [t for t in singles.values() if t not in set(ids)]
        pick = rng.choice(len(unseen), n_candidates - 1, replace=False)
        trials.append(Trial(ids, singles[num], [singles[num]] + [unseen[j] for j in pick]))
    return trials


@torch.no_grad()
def recall_score(model, trials: list[Trial], device, batch: int = 16) -> tuple[float, float]:
    acc, gain = [], []
    for i in range(0, len(trials), batch):
        chunk = trials[i : i + batch]
        ids, lens = _padded([t.ids for t in chunk], device)
        with _autocast(device):
            logp = _logprobs(model, ids)
        for row, n, tr in zip(logp, lens, chunk):
            lp = row[n - 1, tr.candidates]
            acc.append(bool(lp[0] > lp[1:].max()))
            gain.append((lp[0] - lp[1:].mean()).item())
    return float(np.mean(acc)), float(np.mean(gain))


def _state_bytes(state) -> int:
    if torch.is_tensor(state):
        return state.numel() * state.element_size()
    if isinstance(state, dict):
        return sum(_state_bytes(v) for v in state.values())
    if isinstance(state, (list, tuple)):
        return sum(_state_bytes(v) for v in state)
    return 0


@torch.no_grad()
def decode_speed(model, lengths, device, window: int = 16) -> dict:
    """Generate one token at a time up to max(lengths). Reports the average time per token over the
    last `window` steps before each length, and the decode memory (caches/states) at that length."""
    cuda = str(device).startswith("cuda")
    state = model.init_state(1, device=device, dtype=torch.bfloat16 if cuda else torch.float32)
    tok = torch.zeros(1, dtype=torch.long, device=device)
    times, out = [], {"ms_per_token": {}, "state_mb": {}}
    for t in range(1, max(lengths) + 1):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with _autocast(device):
            logits, state = model.step(tok, state)
        tok = logits.float().argmax(-1)
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        if t in lengths:
            out["ms_per_token"][str(t)] = round(1000 * float(np.mean(times[-window:])), 3)
            out["state_mb"][str(t)] = round(_state_bytes(state) / 1e6, 4)
    return out


@torch.no_grad()
def generate(model, prompt: list[int], n: int, device, seed: int = 0, temperature: float = 0.8,
             top_k: int = 40) -> list[int]:
    gen = torch.Generator().manual_seed(seed)
    cuda = str(device).startswith("cuda")
    state = model.init_state(1, device=device, dtype=torch.bfloat16 if cuda else torch.float32)
    for t in prompt[:-1]:
        with _autocast(device):
            _, state = model.step(torch.tensor([t], device=device), state)
    tok, out = prompt[-1], []
    for _ in range(n):
        with _autocast(device):
            logits, state = model.step(torch.tensor([tok], device=device), state)
        probs = (logits[0].float().cpu() / temperature)
        top = probs.topk(top_k)
        tok = int(top.indices[torch.multinomial(top.values.softmax(-1), 1, generator=gen)])
        out.append(tok)
    return out


@torch.no_grad()
def long_loss(model, windows: torch.Tensor, device) -> float:
    import train   # chunked loss: never holds a whole (tokens x vocab) logit table
    total = 0.0
    for w in windows:
        ids = w[None].to(device)
        with _autocast(device):
            hidden, _ = train.forward_hidden(model, ids, False)
            total += train.lm_loss(model, hidden, ids).item()
    return total / len(windows)


def evaluate_run(stage, arm, seed, runs_dir: Path, out_dir: Path, bank: EvalData, device,
                 dims: arms.Dims = arms.Dims(), speed_lengths=(256, 1024, 2048),
                 sample_tokens: int = 60) -> Path:
    path = out_dir / stage / f"{arm}_s{seed}.json"
    if path.exists():
        return path
    need = max([bank.long_val.size(1), max(speed_lengths)]
               + [len(t.ids) for trials in bank.recall.values() for t in trials]) + 8
    model = arms.build(arm, dims, max_positions=need)
    model.load_state_dict(torch.load(runs_dir / stage / f"{arm}_s{seed}" / "final.pt",
                                     map_location="cpu", weights_only=True))
    model.to(device).eval()
    res: dict = dict(arm=arm, seed=seed, stage=stage)
    res["blimp"] = blimp_accuracy(model, bank.blimp, device)
    if bank.blimp_fields:
        by: dict[str, list] = {}
        for f, pair in zip(bank.blimp_fields, bank.blimp):
            by.setdefault(f, []).append(pair)
        res["blimp_by_field"] = {f: blimp_accuracy(model, ps, device) for f, ps in sorted(by.items())}
    res["lambada_acc"], res["lambada_nll"] = lambada_accuracy(model, bank.lambada, device)
    res["recall"] = {}
    for d, trials in bank.recall.items():
        acc, gain = recall_score(model, trials, device)
        res["recall"][str(d)] = dict(acc=acc, gain=gain)
    res["val_loss_at"] = {str(bank.long_val.size(1)): long_loss(model, bank.long_val, device)}
    try:
        res["decode"] = decode_speed(model, speed_lengths, device)
        res["samples"] = [bank.decode(p) + " |" + bank.decode(generate(model, p, sample_tokens, device))
                          for p in bank.prompts]
    except NotImplementedError:      # the depth-router arm has no word-by-word mode
        res["decode"], res["samples"] = None, []
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


# ---- real data ----------------------------------------------------------------------------
def load_bank(eval_dir: Path = EVAL_DIR, long_len: int = 2048, recall_n: int = 64) -> EvalData:
    import pyarrow.parquet as pq
    import truststore
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    import data
    truststore.inject_into_ssl()
    tok = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json"))

    def encode(text):
        return tok.encode(text).ids

    blimp, fields = [], []
    for f in sorted((eval_dir / "blimp").glob("*/*.parquet")):
        t = pq.read_table(f, columns=["sentence_good", "sentence_bad", "field"]).to_pydict()
        for g, b, fld in zip(t["sentence_good"], t["sentence_bad"], t["field"]):
            blimp.append(([EOS] + encode(g), [EOS] + encode(b)))
            fields.append(fld)
    lambada = []
    for line in (eval_dir / "lambada" / "data" / "lambada_test_en.jsonl").read_text(encoding="utf-8").splitlines():
        ctx, tgt = lambada_split(json.loads(line)["text"], encode)
        lambada.append(([EOS] + ctx, tgt))
    _, val = data.load()
    rng = np.random.default_rng(0)
    numbers = [str(n) for n in range(100, 1000)]
    recall = {d: make_recall_trials(val, encode, NAMES, numbers, d, recall_n, rng) for d in RECALL_DISTANCES}
    return EvalData(blimp=blimp, lambada=lambada, recall=recall,
                    prompts=[[EOS] + encode(p) for p in PROMPTS],
                    decode=lambda ids: tok.decode([i for i in ids if i != EOS]),
                    long_val=data.eval_windows(val, 16, long_len), blimp_fields=fields)


def render(out_dir: Path, stage: str) -> str:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out_dir / stage).glob("*.json"))]
    dist = [str(d) for d in RECALL_DISTANCES]
    head = (["arm", "BLiMP", "LAMBADA acc", "LAMBADA loss", "loss @2048"]
            + [f"recall @{d}" for d in dist] + ["ms/tok @256", "ms/tok @2048", "decode MB @2048"])
    lines = [f"# Output tests - {stage}", "",
             "Higher is better except loss, ms/tok and MB. Recall chance = 0.10.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        dec = r.get("decode") or {"ms_per_token": {}, "state_mb": {}}
        cells = [f"{r['arm']} s{r['seed']}", f"{r['blimp']:.3f}", f"{r['lambada_acc']:.3f}",
                 f"{r['lambada_nll']:.2f}", f"{next(iter(r['val_loss_at'].values())):.3f}"]
        cells += [f"{r['recall'].get(d, {}).get('acc', float('nan')):.2f}" for d in dist]
        cells += [str(dec["ms_per_token"].get("256", "-")), str(dec["ms_per_token"].get("2048", "-")),
                  str(dec["state_mb"].get("2048", "-"))]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Samples", ""]
    for r in rows:
        lines += [f"**{r['arm']} s{r['seed']}**", ""] + [f"- {s}" for s in r.get("samples", [])] + [""]
    return "\n".join(lines)


def main() -> None:
    import dashboard_state
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main")
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true", help="run even while training is running")
    a = ap.parse_args()
    if dashboard_state.is_running(HERE) and not a.force:
        raise SystemExit("Training is running; output tests wait for a free GPU (or pass --force).")
    runs, out = HERE / "runs", HERE / "results" / "outputs"
    done = sorted(p.parent.name for p in (runs / a.stage).glob("*/final.pt"))
    if a.arms:
        done = [d for d in done if d.rsplit("_s", 1)[0] in a.arms]
    bank = load_bank()
    for name in done:
        arm, seed = name.rsplit("_s", 1)
        t0 = time.time()
        evaluate_run(a.stage, arm, int(seed), runs, out, bank, a.device)
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)
    report = out / f"REPORT_outputs_{a.stage}.md"
    report.write_text(render(out, a.stage), encoding="utf-8")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
