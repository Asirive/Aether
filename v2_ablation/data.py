"""FineWeb-Edu, tokenised once to a flat uint16 file so every arm sees identical batches.

    python v2_ablation/data.py        # downloads one parquet shard and tokenises it

A batch is a pure function of (seed, step), which is what makes resuming exact.
"""
from __future__ import annotations

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
REPO = "HuggingFaceFW/fineweb-edu"
SHARD_PREFIX = "sample/10BT"
EOS = 50256


@lru_cache(maxsize=4)
def _order(n_windows: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n_windows)


def train_batch(tokens: np.ndarray, step: int, batch: int, seq: int, seed: int) -> torch.Tensor:
    """Non-overlapping windows in a seeded random order: no repeats within one pass."""
    n = len(tokens) // seq
    order = _order(n, seed)
    starts = [int(order[(step * batch + i) % n]) * seq for i in range(batch)]
    return torch.from_numpy(np.stack([tokens[s : s + seq] for s in starts]).astype(np.int64))


def eval_windows(tokens: np.ndarray, n: int, seq: int) -> torch.Tensor:
    """n windows spread evenly over the held-out tokens."""
    starts = np.linspace(0, len(tokens) - seq, n).astype(np.int64)
    return torch.from_numpy(np.stack([tokens[s : s + seq] for s in starts]).astype(np.int64))


def load(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    if not (data_dir / "meta.json").exists():
        raise SystemExit(f"no data in {data_dir}; run: python v2_ablation/data.py")
    return (np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r"),
            np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r"))


def prepare(train_tokens: int, val_tokens: int, data_dir: Path = DATA_DIR) -> dict:
    os.environ.pop("SSLKEYLOGFILE", None)
    try:                       # antivirus HTTPS scanning: trust the Windows certificate store
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from tokenizers import Tokenizer

    data_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json"))
    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.startswith(SHARD_PREFIX) and f.endswith(".parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {SHARD_PREFIX} in {REPO}")

    counts = {"val": 0, "train": 0}
    targets = {"val": val_tokens, "train": train_tokens}
    outputs = {k: open(data_dir / f"{k}.bin.part", "wb") for k in counts}
    used, docs = [], 0
    for name in files:
        path = hf_hub_download(REPO, name, repo_type="dataset", local_dir=data_dir / "raw")
        used.append(name)
        for group in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["text"]):
            texts = group.column("text").to_pylist()
            for enc in tok.encode_batch(texts, add_special_tokens=False):
                split = "val" if counts["val"] < val_tokens else "train"   # val = first documents
                ids = np.asarray(enc.ids + [EOS], dtype=np.uint16)
                outputs[split].write(ids.tobytes())
                counts[split] += len(ids)
                docs += 1
            print(f"\rval {counts['val']/1e6:.1f}M  train {counts['train']/1e6:.1f}M tokens", end="", flush=True)
            if all(counts[k] >= targets[k] for k in counts):
                break
        if all(counts[k] >= targets[k] for k in counts):
            break
    print()
    for k, f in outputs.items():
        f.close()
        os.replace(data_dir / f"{k}.bin.part", data_dir / f"{k}.bin")
    meta = dict(dataset=REPO, files=used, tokenizer="gpt2", documents=docs,
                train_tokens=counts["train"], val_tokens=counts["val"])
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", type=int, default=160_000_000)
    ap.add_argument("--val-tokens", type=int, default=2_000_000)
    args = ap.parse_args()
    print(json.dumps(prepare(args.train_tokens, args.val_tokens), indent=2))
