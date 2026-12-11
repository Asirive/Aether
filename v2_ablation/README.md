# Aether v2 component ablations on the RX 7600

12-layer, ~67M models on FineWeb-Edu (GPT-2 tokenizer). Every arm gets the same tokens in the
same order, the same optimizer settings and the same standard init; only the mixer layers differ.

## Setup (Windows, native ROCm)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1102]==2.15.0+rocm10.2.0"
.\.venv\Scripts\python.exe -m pip install numpy tokenizers pyarrow huggingface_hub truststore pytest textual textual-plotext
.\.venv\Scripts\python.exe v2_ablation\data.py
.\.venv\Scripts\python.exe -m pytest v2_ablation\tests -q
```

Antivirus HTTPS scanning (Avast here) makes pip fail with `CERTIFICATE_VERIFY_FAILED`. Export
the Windows root certificates to a PEM file and set `PIP_CERT` to it; do not disable verification.

## Run

**Double-click `dashboard.bat`** for the live dashboard (status, loss chart, queue, errors;
S starts, X saves and stops). Without it: `start.bat` to run or resume, `stop.bat` to save and stop, `status.bat` to see
results so far. Closing the window also works but loses up to 250 steps. Or from a terminal:

```powershell
.\.venv\Scripts\python.exe v2_ablation\runner.py --hours 8
.\.venv\Scripts\python.exe v2_ablation\report.py screen
```

The runner works through `screen` (20M tokens per arm, ~20 min each) and then `main` (150M
tokens, ~2.5 h each). Finished runs are skipped, the unfinished one resumes from its
checkpoint, and a crashed run is retried. `register_nightly_task.ps1` schedules it for 12 am.

## Files

| file | purpose |
|---|---|
| `arms.py` | the arms and stage settings |
| `data.py` | download + tokenise; batches are a function of (seed, step) |
| `train.py` | one resumable run |
| `runner.py` | the queue |
| `report.py` | per-component tables |
| `tui.py`, `dashboard_state.py` | the dashboard |
| `results/` | `log.jsonl` and `result.json` per run (committed) |
| `runs/`, `data/` | checkpoints and tokens (git-ignored, never commit) |

## Settings that matter on 8 GB

* `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` (set by `train.py`): without flash attention the
  transformer's activations spill into system RAM.
* bf16 autocast and per-block activation checkpointing: peak ~2 GB, nothing spills.
* The integrated GPU is device 0; the trainer selects the card named "RX 7600".
