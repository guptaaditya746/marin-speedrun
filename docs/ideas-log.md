# Ideas log (Marin Speedrun)

## To try

So far we trained small byte models on WikiText-2. Those numbers cannot be compared with Marin's. The [Speedrun leaderboard](https://marin.community/speedrun/) measures bits per byte (BPB) on the Paloma C4-en text set against training FLOPs ([data file](https://github.com/marin-community/speedrun/blob/main/data/runs.json)). Its small entries are cheap enough for one A100. Be honest about the status: the old speedrun experiment folder is no longer on Marin's main branch, and current work is [Marin Belay](https://github.com/marin-community/marin/issues/9451), which uses another metric and 8 H100s. I am not sure the old leaderboard still takes submissions. So the goal is a **leaderboard-comparable number**, not a claim of a rank. Ideas are in priority order. Hours are rough guesses.

**Rules for all ideas.** Use the leaderboard's FLOP formula (3 × forward FLOPs per token × training tokens, [code](https://github.com/marin-community/marin/blob/e28e7ca202303ea701042efd5603ebb53809684a/lib/marin/src/marin/speedrun/speedrun.py)). Report BPB as total bits divided by total bytes ([known bug in Marin's own logger](https://github.com/marin-community/marin/issues/10968)). Tune on the Paloma validation split or on held-out training text; keep the Paloma test split for confirmation.

### 1. Real task end to end: reproduce one leaderboard entry (size: large, GPU, 5-8 h)
**Why:** This is the missing step. The entry `nano_arch_ablations/00_baseline` scored 1.3160 BPB with 1.53e17 model FLOPs (6 layers, width 512, 8 heads, 1,000 steps, batch 128, length 2048, Muon, about 262M tokens).

**Plan:**
1. Data: a part of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 10BT (only as many files as needed). Eval: [Paloma](https://huggingface.co/datasets/allenai/paloma) `c4_en/val`, the split Marin's [code](https://github.com/marin-community/marin/blob/e28e7ca202303ea701042efd5603ebb53809684a/experiments/paloma.py) uses.
2. Tokenizer: Llama 3.1 (128,256 words). It is gated on Hugging Face, so the owner must accept the licence. Do not use an unofficial copy without asking.
3. Rewrite the [JAX baseline](https://github.com/marin-community/marin/blob/e28e7ca202303ea701042efd5603ebb53809684a/experiments/speedrun/nano_arch_ablations/00_baseline/main.py) in PyTorch with the same settings.
4. Sub-steps: unit test the FLOP count (must give 1.53e17); test that all-zero logits give the expected BPB; checkpoint and resume; log tokens per second. Also record the data part, because it is a different sample from Marin's cache.

**Decision:** Works if the mean of 3 seeds is within 0.015 BPB of 1.3160. Report the seed spread. If it misses, explain why before going on.

**Chart:** BPB against model FLOPs: our run with its learning curve, on top of the public leaderboard points.

**Interview angle:** Perplexity, bits per byte, FLOP counting, and why BPB can compare different tokenizers.

**Sources:** [leaderboard data](https://github.com/marin-community/speedrun/blob/main/data/runs.json), [baseline code](https://github.com/marin-community/marin/blob/e28e7ca202303ea701042efd5603ebb53809684a/experiments/speedrun/nano_arch_ablations/00_baseline/main.py)

### 2. Which architecture tricks are real? Climb the public ablation ladder with seeds (size: large, GPU, 10-20 h, two or more sessions)
**Why:** The public ladder goes from 1.3160 to 1.2757 in ten small steps, and the file shows one run per step. Some steps are tiny (1.3160 to 1.3156). Our repo already showed that paired seeds can give tight intervals.

**Plan:**
1. Add the steps one by one on top of idea 1: QK-norm, ReLU², residual scales, skip from the input, value embeddings, gates, head size 128, partial RoPE, attention gate, bigram hash embedding.
2. Start with 1 seed for every step, then 3 paired seeds (same data order) for the steps that matter.
3. Sub-step: remove one trick at a time from the final model, because adding in order hides interactions.
4. Sub-step: count the added FLOPs and parameters for each trick.

**Decision:** A trick is "real" if the paired mean gain is at least 0.003 BPB and all 3 seeds agree in sign. Say "not resolved" otherwise.

**Chart:** Waterfall chart of BPB change per step, our interval next to the leaderboard value.

**Interview angle:** Modern transformer parts, ablation design, seed noise.

**Sources:** [leaderboard data](https://github.com/marin-community/speedrun/blob/main/data/runs.json), [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)

### 3. Muon against AdamW at equal FLOPs, both tuned fairly (size: large, GPU, 8-10 h)
**Why:** The fastest small-model recipes use Muon. A fair test needs the same tuning effort for both. Marin's leaderboard also has optimizer families, for example Muon 1.1698 and AdamW 1.1862 at the 130M rung.

**Plan:**
1. Use a reduced budget (for example a quarter of idea 1) for tuning. Give AdamW and Muon the same number of trials.
2. Run the best setting of each at the full budget with 3 paired seeds.
3. Sub-step: corrected weight decay ([Defazio](https://arxiv.org/abs/2506.02285)) and its effect on gradient norm at the end of training.
4. Sub-step: Muon variants (other orthogonalisation, NorMuon) only if the main test is finished.
5. Sub-step: report wall time per step, not only BPB.

**Decision:** Muon wins if the paired gain is at least 0.005 BPB in all 3 seeds and still positive per wall-clock second.

**Chart:** BPB against learning rate for both optimisers (two U-shaped curves), plus gradient norm over steps.

**Interview angle:** Optimisers, weight decay with normalisation layers, fair baselines.

**Sources:** [Muon post](https://kellerjordan.github.io/posts/muon/), [Defazio](https://arxiv.org/abs/2506.02285), [leaderboard data](https://github.com/marin-community/speedrun/blob/main/data/runs.json)

### 4. Scaling ladder: best size per budget, then predict a bigger run (size: large, GPU, 10-15 h)
**Why:** Our curve fit picked the better model in 10 of 10 pairs. But the gap between the models (0.07 BPB or more) was much larger than the fit error, so the test was easy. A real test needs close recipes, matched FLOPs and a hidden bigger run. This also covers the old idea about tokens versus parameters.

**Plan:**
1. Choose budgets 1.5e16, 5e16, 1.5e17, and keep 5e17 hidden.
2. At each of the three small budgets, train 3 model sizes and keep the best (an IsoFLOP sweep).
3. Fit `L = a·C^(-b) + c` as the [leaderboard code](https://github.com/marin-community/speedrun/blob/main/website/src/utils/regression.ts) does. Do it for two close recipes (for example the two best from idea 3).
4. Predict the hidden point. Only then train it, 2 seeds.
5. Sub-step: show the leaderboard-style projection at 1e22 with a wide interval, and say it is an extrapolation over more than four orders of magnitude.
6. Sub-step: with only three points, the three-parameter fit has no spare data; test how much the floor `c` changes the answer. Sub-step: try shared-prefix checkpoints to make the ladder cheaper.

**Decision:** Works if the prediction error at the hidden budget is below 0.01 BPB for both recipes and the predicted order matches the measured order. If the measured gap is under 2 seed standard deviations, call the order "not resolved".

**Chart:** Log-FLOPs against BPB: fit points, fitted curves with bands, hidden points marked.

**Interview angle:** Scaling laws, compute-optimal size (Chinchilla), and the risk of extrapolation.

**Sources:** [Chinchilla](https://arxiv.org/abs/2203.15556), [fit code](https://github.com/marin-community/speedrun/blob/main/website/src/utils/regression.ts), [Hinted Scaling Laws](https://arxiv.org/abs/2611.02270)

### 5. Spend less on the output layer: smaller vocabulary, more tokens (size: large, GPU, 6-8 h)
**Why:** This is our own estimate from the baseline numbers: the output layer is 512 × 128,256 ≈ 66M of the 195M FLOPs per token, about one third. BPB is measured per byte, so another tokenizer is allowed for comparison. At equal FLOPs, a smaller vocabulary buys more training tokens.

**Plan:**
1. Train byte-level BPE tokenizers on training text only: 8k, 16k, 32k. Compare with Llama 3.1.
2. Match FLOPs exactly, not tokens. Train each with 3 seeds.
3. Sub-step: measure real bytes per token. A small vocabulary makes more tokens for the same text, which works against it.
4. Sub-step: verify byte counting on emoji and non-English text, because wrong byte tables can favour small vocabularies.

**Decision:** Works if one vocabulary beats 128k by at least 0.01 BPB in all seeds at equal model FLOPs, with correct byte counting.

**Chart:** BPB against vocabulary size, with a stacked bar of where the FLOPs go.

**Interview angle:** Tokenisation and compute cost of each part of a language model.

**Sources:** [baseline config](https://github.com/marin-community/marin/blob/e28e7ca202303ea701042efd5603ebb53809684a/experiments/speedrun/nano_arch_ablations/00_baseline/speedrun_results.json), [byte counting issue](https://github.com/marin-community/marin/issues/10968)

### 6. Can relaxed weight sharing fix our negative result? (size: medium, GPU, 5-7 h)
**Why:** Plain sharing lost by 0.13 BPB (width 128) and 0.07 BPB (width 256) in every seed. [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) add a small separate low-rank part per depth to a shared block. They started from pretrained models, so our from-scratch test is a new question.

**Plan:**
1. Arms: independent; fully shared; shared plus per-depth LoRA; shared plus per-depth norms only.
2. Two comparisons: equal FLOPs, and equal parameter count (make the shared model wider and train it on fewer tokens).
3. Sub-step: LoRA rank 4, 16, 64. Sub-step: run on the idea 1 setup, not only WikiText.

**Decision:** Works if a relaxed arm closes at least half of the gap between shared and independent in all 3 paired seeds. It "beats" independent only at equal FLOPs with a gain of at least 0.005 BPB.

**Chart:** BPB against stored parameters, one point per arm (the trade-off frontier).

**Interview angle:** Parameters versus FLOPs, LoRA, model compression.

**Sources:** [paper](https://arxiv.org/abs/2410.20672), our [findings](findings.md)

### 7. True speedrun on one A100: fastest time to 1.316 BPB (size: medium, GPU, 5-8 h)
**Why:** FLOPs are not seconds. Interviews often ask about training speed. This gives a clear engineering story on top of idea 1.

**Plan:**
1. Profile the baseline step: data loading, forward, backward, optimiser.
2. Add one at a time: fused attention, `torch.compile`, fused optimiser, bf16, better batch size.
3. Sub-step: MFU (share of the peak GPU compute really used) before and after each change. Sub-step: short sequences first, long later.

**Decision:** Works if time to reach 1.316 (same eval) is at least 2 times shorter than our plain port, median of 3 runs.

**Chart:** BPB against wall-clock minutes, one line per stage; small bar chart of time per step part.

**Interview angle:** GPU profiling, mixed precision, throughput.

**Sources:** [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)

## Tried: worked

| Idea | Result | Evidence |
|---|---|---|
| Reproduce one leaderboard entry end to end (To-try idea 1, **preliminary, 1 seed**) | PyTorch port of `nano_arch_ablations/00_baseline`: 1.3171 BPB on Paloma c4_en val at 1.53e17 model FLOPs, against 1.3160 on the leaderboard (+0.0011). The 3-seed rule is not evaluated yet | [leaderboard_baseline.json](../results/leaderboard_baseline.json), [findings](findings.md) |
| Predict the largest budget from the three smaller ones (a small version of idea 2) | Kept the winner in 10 of 10 seed pairs. Too optimistic for the shared model at width 128 | [extrapolation.json](../results/extrapolation.json) |

## Tried: did not work (and why)

| Idea | Result | Why |
|---|---|---|
| Share one block three times (depth sharing) | Worse in all 40 seed pairs: +0.1304 bits per byte at width 128 after 4,000 steps, +0.0706 at width 256 after 8,000 steps | Same compute per token, less capacity. It saved 59-62% of the parameters but only 8-9% of the time ([paired.json](../results/paired.json)) |

## First depth-sharing ladder

At width 128 after 4,000 updates on WikiText-2 raw, the independent model averaged 1.9918 test bits per byte. Repeating one shared block scored 2.1222 with 280,448 parameters versus 676,992. The shared version lost on 5 of five seeds. The reduced comparison uses identical byte windows across each pair.

Test the width interaction and extrapolate the final point from the first three log budgets. Compare predicted and observed rankings under each seed.

## Width replication

Sharing at width 256 changed error by +0.0706 bits per byte at 8,000 steps. Its parameter count was 37.7% of the independent model's. The fit from the first three budgets gave a valid decaying curve for 10 of 10 pairs and preserved the final ranking for 10 pairs. This retrospective diagnostic used already inspected test data.
