# Aether component study on FineWeb-Edu (CPU, byte-level)

Same harness as `docs/aether_v2_results.md` (`ablations/lab.py`), new data: the first ~80 MB of
FineWeb-Edu `sample-10BT` (`scripts/prep_fineweb.py`), byte-level, split by document (every 10th
document is validation). Every arm: d_model 256, 8 layers, ~6.9M parameters (v1 arms with
PolyMamba-2 have 8.4M), 1000 steps x 16 x 256 bytes (~4.1M training bytes), AdamW lr 2e-3,
bf16, identical batch order. Metric: held-out bits per byte (bpb, lower is better) on 96 windows.
Run with `ablations/run_fineweb.sh A|B` (resumable; checkpoints are not committed). Raw results:
`ablations/results/23_fineweb/*.json`.

Seed-to-seed spread, measured on the four arms with two seeds: 0.000 to 0.017 bpb.
This is a very short budget; it ranks architectures, it says nothing about convergence or scale.
Copy gain is negative for every arm, so no model has formed in-context retrieval yet. This
study therefore cannot say anything about attention's retrieval role.

## Headline

| design | seed 0 | seed 1 | mean | vs transformer |
|---|---|---|---|---|
| transformer (8 attn) | 2.380 | 2.397 | 2.388 | |
| **Aether v2 (conv, SSM, conv, attn) x2** | 2.060 | 2.057 | **2.059** | **-0.329 (-13.8%)** |

v2 wins on both seeds, and at every learning rate tried (transformer is best at the lr used):

| lr | 1e-3 | 2e-3 | 4e-3 |
|---|---|---|---|
| transformer | 2.414 | **2.380** | 2.674 |
| v2 | 2.087 | **2.060** | 2.062 |

So the margin is not an artefact of a badly tuned baseline. v2 is also less lr-sensitive.

## Per component (seed 0 unless noted; delta vs the arm named)

### Original Aether v1 (vs transformer 2.380)

| change | bpb | delta | params | causal leak (max logit change) |
|---|---|---|---|---|
| + CC-FSA in odd layers | 2.442 | +0.062 | same | 0 |
| + PolyMamba-2 in even layers | 2.504 | +0.123 | +22% | 0 |
| + MoD-GDR router | 2.586 | +0.206 | same | **0.98** |
| all three (Aether v1) | 2.611 | +0.231 | +22% | **1.84** |

Every v1 component hurts, alone and together; MoD-GDR is the worst and is not causal (future
tokens change past logits), so its numbers are optimistic and generation is worse than reported.
This repeats the Python-source result (`aether_v2_results.md` section 1) on a different corpus.
The three effects are sub-additive (sum of single effects +0.39, all three +0.23): the
components are not helping each other, they overlap in how they fail. I did not run the
pairwise cells here.

### Aether v2 (vs v2 = 2.060 s0 / 2.057 s1; transformer 2.380 / 2.397)

| design | change vs v2 | s0 | s1 | delta vs v2 (mean) |
|---|---|---|---|---|
| SSM, SSM, SSM, attn (x2) | conv -> SSM | 2.062 | 2.063 | +0.004 |
| conv, SSM, conv, **fsa2** (x2) | attn -> chunk-compressed attn | 2.060 | | 0.000 |
| conv, SSM, conv, **SSM** (x2) | no attention | 2.069 | | +0.009 |
| conv, SSM, conv, attn + **mod2** router | add depth router | 2.079 | | +0.018 |
| conv, **conv**, conv, attn (x2) | SSM -> conv | 2.187 | 2.178 | **+0.122** |
| transformer | all attention | 2.380 | 2.397 | +0.329 |

* **Selective SSM is the component that matters**: replacing it with conv costs 0.122 on both
  seeds, and conv + attention alone (2.18) already beats the transformer by 0.21.
* **Attention in the 1-in-4 slot is neutral here** (no attention +0.009, within noise of
  0.000-0.017). That is a property of this budget, not a verdict: with no retrieval formed
  yet (copy gain < 0 everywhere) attention has nothing to do. The earlier Python-source runs
  and the copy task (`aether_v2_results.md` sections 5 and 6) show attention is essential once
  retrieval forms. Do not drop it on this evidence.
* **fsa2 ties full attention** on bpb, as before; full attention stays for exact retrieval.
* **Conv vs SSM in the conv slots**: tie (+0.004); conv is the cheaper kernel (~1.2-1.4x
  training throughput in these runs: 5255 vs 4060 tok/s with 2 threads each, noisy because
  jobs shared the machine).
* **The depth router hurts** (+0.018), consistent with the earlier factorial. Keep it dropped.
* **Interaction**: the SSM gives the gain (-0.122 vs conv in the same slots) and attention adds
  nothing measurable on top at this budget (+0.009 without it). I see no evidence that the
  components help each other: the mix equals the best single contributor (SSM).

## What I would change next

1. **Keep v2 as is** (conv, SSM, conv, attn). It already beats the transformer here, so no further
   "fix" was needed on this evidence; I made no architecture change in this session.
2. **Drop the v1 pieces for good** (CC-FSA, PolyMamba-2, MoD-GDR): all hurt, MoD-GDR leaks.
3. **Test where attention should matter**: longer training (6400+ steps) on FineWeb-Edu, a
   subword tokenizer instead of bytes, and the copy/MQAR probes, so the retrieval role of the
   attention slot is actually measured on text.
4. **More seeds** for the near-ties (ssm3_attn, fsa2, no-attn): 1 to 2 seeds cannot separate
   differences below ~0.02 bpb.
5. Scale (GPU, Vast): everything here is 7M parameters and 4M bytes.

## Vision teacher check (CPU, `scripts/check_vl_teacher.py --probe-n 20`)

HF is reachable now. Both teachers load; image/text alignment passes; probe accuracy on the
synthetic spatial test (4 relations, chance 0.25), n = 20 scenes each, so the 95% interval is
about +/-0.22 and the two are not distinguishable:

| teacher | params | vocab | spatial probe |
|---|---|---|---|
| Qwen/Qwen3.5-2B | 2.21B | 248,320 | 0.45 |
| Qwen/Qwen3-VL-4B-Instruct | 4.44B | 151,936 | 0.50 |
| encoder google/siglip2-base-patch16-224 | 92.9M | | 196 tokens x 768 |

Both are above chance but far from strong on a simple synthetic task. Qwen3-VL-4B's vocabulary
matches the text-stage teacher (151,936); Qwen3.5-2B's does not. A larger probe (n >= 100) is
needed before choosing. Raw: `ablations/results/22_spatial/vl_teacher_check_cpu.json`.
