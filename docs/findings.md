# Findings

## First depth-sharing ladder

At width 128 after 4,000 updates on WikiText-2 raw, the independent model averaged 1.9918 test bits per byte. Repeating one shared block scored 2.1222 with 280,448 parameters versus 676,992. The shared version lost on 5 of five seeds. The reduced comparison uses identical byte windows across each pair.

## Width replication

Sharing at width 256 changed error by +0.0706 bits per byte at 8,000 steps. Its parameter count was 37.7% of the independent model's. The fit from the first three budgets gave a valid decaying curve for 10 of 10 pairs and preserved the final ranking for 10 pairs. This retrospective diagnostic used already inspected test data.

## Leaderboard baseline reproduction (preliminary, 1 seed)

Our PyTorch rewrite of Marin's `nano_arch_ablations/00_baseline` scored **1.3171 bits per byte** on Paloma `c4_en` validation, at exactly the entry's 1.53e17 model FLOPs. The public entry is **1.3160**, so we are 0.0011 worse. This is one seed. The ideas-log rule asks for the mean of 3 seeds within 0.015, so the rule is not evaluated yet. The seed spread is unknown, so we cannot say whether 0.0011 is noise or a real gap.

```mermaid
flowchart LR
    A["FineWeb-Edu sample-10BT<br/>262M tokens"] --> B["Llama 3.1 tokenizer<br/>[BOS] doc [EOS]"]
    B --> C["6-layer, width-512 transformer<br/>Muon + Adam, 1,000 steps"]
    C --> D["Paloma c4_en val<br/>471 windows of 2,048"]
    D --> E["total bits / total bytes<br/>= 1.3171"]
    F["Leaderboard entry<br/>1.3160"] -.-> E
```

![BPB against model FLOPs: our learning curve on the public leaderboard](figures/leaderboard_baseline.png)

**What this shows.**
- The recipe transfers across frameworks (JAX on TPU to PyTorch on GPU) with a gap of about 0.001 BPB on one seed.
- The three ways to count BPB agree here: total bits / total bytes 1.317119, exact UTF-8 bytes 1.317121, Marin's per-batch mean 1.317192. On this set the known logger issue changes the 4th decimal only.
- The learning-rate decay still matters a lot: BPB fell from 1.4208 at step 500 (end of the constant phase) to 1.3171 at step 1,000.

**Honest limits.**
- 1 seed only, so no spread.
- Different FineWeb-Edu sample and data order from Marin's cache; different random initialisation; FlexAttention and our own chunked loss instead of Levanter's kernels; gradient accumulation (8 x 16 sequences) instead of one 128-sequence batch. The full list is in the [experiment log](experiment-log.md).
- We evaluated during training on the same validation split we report. No setting was tuned on it, so it is not selected on the test data, but the Paloma test split is still unused.
- Time is not comparable: 6,830 s on a shared A100 against 582 s on a TPU v4-8.

Numbers: [leaderboard_baseline.json](../results/leaderboard_baseline.json).
