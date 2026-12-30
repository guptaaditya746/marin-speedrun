# Experiment Log

## First depth-sharing ladder

At width 128 after 4,000 updates on WikiText-2 raw, the independent model averaged 1.9918 test bits per byte. Repeating one shared block scored 2.1222 with 280,448 parameters versus 676,992. The shared version lost on 5 of five seeds. The reduced comparison uses identical byte windows across each pair.

Run the small-grid command in [the study design](study.md). Five seeds at four step counts and two parameter layouts give 40 training runs. Use the complete five-pair contrasts in [the table](../results/study.md). The common test split is a diagnostic throughout. The first Torch import failed until torchgen was staged alongside the existing environment. Smoke training and CPU causality, split-collision and uniform-loss checks then passed.

## Width replication

Sharing at width 256 changed error by +0.0706 bits per byte at 8,000 steps. Its parameter count was 37.7% of the independent model's. The fit from the first three budgets gave a valid decaying curve for 10 of 10 pairs and preserved the final ranking for 10 pairs. This retrospective diagnostic used already inspected test data.

Predict the fourth score from the first three via a geometric sequence of decreases. Reject flat, increasing and accelerating curves. Record unavailable predictions as null. Inspect [individual errors](../results/extrapolation.json). Run both commands from [the study design](study.md). Execute `python scripts/paired.py` and `python scripts/plot_study.py` from the repository root with Matplotlib 3.10.8. The [run table](../results/study.md) reports paired 95% intervals.

## Allocation closeout

The research step closed when the five-hour Codex allowance reached the reserved 5%. Slurm still had time available. One existing allocation served all eight studies. The work stopped before additional training. Both widths and all 80 training states finished. The first figure pass failed on an empty second panel. The plotting script now skips missing widths. The first publication pass for the second width missed the updated extrapolation JSON in the commit. The follow-up commit added the file and synchronized main.

## Leaderboard baseline reproduction (To-try idea 1)

**Goal.** Rebuild Marin's speedrun entry `nano_arch_ablations/00_baseline` (1.3160 bits per byte on Paloma `c4_en` validation, 1.53e17 model FLOPs) in PyTorch and train it on one GPU.

**What was checked first.**
- Pinned Marin commit `e28e7ca202303ea701042efd5603ebb53809684a`. Read `experiments/speedrun/nano_arch_ablations/00_baseline/main.py`, `minimal_grug_wrapper.py`, `lib/marin/src/marin/speedrun/speedrun.py`, `paloma_local_download.py`, `experiments/paloma.py`, `experiments/defaults.py`, and in Levanter `optim/grugmuon.py`, `optim/config.py` (learning-rate schedule), `optim/util.py` (Newton-Schulz coefficients), `data/text/examples.py` (loss mask, document mask), `eval.py` and `utils/hf_utils.py` (bits per byte).
- `data/runs.json` of the speedrun repo (commit `31fe8028f8caa6e47082c02de095b1fed4f517a8`) lists the entry at 1.3159953 BPB and 1.52995e17 model FLOPs. Our FLOP formula gives 194,543,616 forward FLOPs per token, 150,215,168 parameters and 1.52995e17 model FLOPs, the same numbers (unit-tested in `tests/test_leaderboard_baseline.py`).

**Recipe copied from Marin.** 6 layers, width 512, 8 heads of 64, MLP 2048 with ReLU, RMSNorm before each block (eps 1e-5, in fp32), RoPE theta 10,000 (split-half rotation), untied input and output embeddings, no biases, all matrices truncated normal (std 0.02, cut at 3 std), Llama 3.1 vocabulary (128,256). Batch 128 x 2,048 tokens, 1,000 steps = 262,144,000 tokens. Muon (lr 0.02, momentum 0.95, Nesterov, 5 quintic Newton-Schulz steps, scale sqrt(max(1, fan_out/fan_in)), no clipping) for the 36 hidden matrices; Adam (lr 0.0064, betas 0.8/0.95, eps 1e-15, gradient norm of this group clipped to 1) for the embedding, output layer and norm weights. No weight decay, no warm-up, constant learning rate for 500 steps then linear decay to 10% at step 1,000. fp32 weights, bf16 compute, fp32 logits. Attention does not cross document boundaries (a new document starts after each end-of-text token). Each document is `[BOS] text [EOS]`. The last position of each window gets no loss.

**Where our version differs from Marin's, and why.**

| Part | Marin (JAX, Levanter) | Ours (PyTorch) | Why / expected effect |
|---|---|---|---|
| Training text | Marin's pre-tokenized FineWeb-Edu 10B cache (`fineweb-edu-10B-ac65f6`), its own shuffle with data seed 42 | First 261,359 documents of FineWeb-Edu `sample/10BT/000_00000.parquet` (revision `87f0914`), cut into 128,000 windows, shuffled with NumPy seed 42 | Marin's cache is on Google Cloud, not public. Same source and token count, **different sample and order** |
| Hardware | TPU v4-8 (4 chips, no gradient accumulation) | One A100 40 GB shared with other jobs; 8 micro-batches of 16 sequences (gradient accumulation), GPU memory capped at 9 GiB | Memory budget. Same mean loss; only float rounding differs |
| Random numbers | JAX keys for initialisation | PyTorch generator; same distribution, different draws | Cannot be matched across frameworks |
| Attention kernel | Levanter grug attention; after RoPE q and k are float32 (bf16 x f32 promotion) | FlexAttention with a document mask; q and k cast back to bf16 after RoPE | Speed and memory. Tiny rounding difference |
| Output loss | Fused, blockwise cross-entropy (`fused_linear_softmax_cross_entropy_loss`) | Own chunked cross-entropy (2,048 tokens per chunk, gradient computed in the forward pass, logits in fp32, logit gradient cast to bf16) | Same maths; unit test shows chunked = full loss and gradients |
| Activation checkpointing | Every block recomputed in backward | Not used | No effect on the numbers |
| Paloma evaluation | All 16 Paloma sets evaluated together; the logged `c4_en/bpb` is a token-weighted mean of per-batch BPB ([issue 10968](https://github.com/marin-community/marin/issues/10968)) | Only `c4_en` val; headline BPB = total bits / total bytes, using Levanter's own per-token byte table. Also reported: the Marin-style batch mean, and BPB with exact UTF-8 byte counts | Asked for by the ideas log |
| Paloma token order | Levanter's tokenizer cache of `c4_en/val/val*.jsonl.gz` (document order not verified) | Files in name order, documents in file order, concatenated, cut into 471 windows of 2,048 (last partial window dropped) | Window boundaries may differ slightly |
| Evaluation during training | Only at the end (step 1,000) | Also at steps 50, 100, 200, ..., 900 for the learning curve | No effect on training |

**Data.** Tokenizer `meta-llama/Llama-3.1-8B` at `d04e592`. Training text: FineWeb-Edu `sample/10BT/000_00000.parquet` (revision `87f0914`), first 262 of 726 row groups, 261,359 documents, 262,146,080 tokens written, the first 262,144,000 used. Evaluation: Paloma `c4_en/val` (revision `65cd6fc`, the one Marin pins), 6 files, 2,091 documents, 4,533,890 UTF-8 bytes, 965,523 tokens with BOS/EOS, 471 windows, 964,137 scored tokens. Checksums are in `results/leaderboard_baseline.json`. No data is in the repo; Paloma is used for aggregates only.

**Commands** (`DATA` is a node-local folder outside the repo; the tokenizer and Paloma need the owner's Hugging Face login):
```bash
python scripts/leaderboard_baseline.py prep "$DATA"                       # ~6 min on 3 CPU threads
python scripts/leaderboard_baseline.py train "$DATA" "$DATA/runs/seed0" --seed 0 --micro 16
python scripts/leaderboard_baseline.py summarize "$DATA" results/leaderboard_baseline.json \
    --runs-json runs.json --runs-commit 31fe8028f8caa6e47082c02de095b1fed4f517a8 --runs-sha256 957febab...
python scripts/plot_leaderboard_baseline.py
```

**Order of work.** Smoke test on random tokens (micro-batch 4, 8 and 16: 30k, 38k and 40k tokens/s, 4.9, 5.5 and 6.6 GiB). A first smoke run with 4,096-token loss chunks ran out of its 9 GiB cap; chunks of 2,048 and an in-place softmax fixed it. Then a 3-step real-data smoke test, a resume test (stop at step 3, restart, continue to step 5), and the full seed 0 run.

**Seed 0 result.** 1,000 steps, 262,144,000 tokens, 1.52995e17 model FLOPs. Paloma `c4_en` val: **1.3171 bits per byte** (total bits / total bytes; 1.317119). Exact UTF-8 bytes: 1.317121. Marin-style batch mean: 1.317192. The leaderboard entry is 1.3160 (difference +0.0011). Training took 6,830 s of step time (median 40,343 tokens/s on the A100 shared with other jobs; peak 6.62 GiB). Marin's run took 582 s on a TPU v4-8.

Learning curve (BPB): step 50: 1.9822, 100: 1.8000, 200: 1.6260, 300: 1.5042, 400: 1.4529, 500: 1.4208, 600: 1.3889, 700: 1.3668, 800: 1.3446, 900: 1.3297, 1,000: 1.3171.

**What was cut.** Seeds 1 and 2 were not run: the shared GPU was overloaded and the main session asked for seed 0 only, with all GPU work finished by 03:00. Seed 0 finished at about 02:10. The queued seed 1 and 2 commands were blocked on purpose and exited within seconds (they opened a CUDA context but trained nothing). So the 3-seed decision rule is **not evaluated**; the result is preliminary.
