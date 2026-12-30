# Marin Speedrun · scaling track

**Interview prep:** [60-second pitch, questions, bugs to find and CV bullets](docs/interview.md)

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

**Question.** Which training recipe gives the lowest bits per byte for a fixed compute budget?

**Answer so far.** Two small findings with byte-level models on WikiText-2:

1. **Weight sharing did not pay.** Reusing one transformer block three times saves 59%-62% of the parameters, but the model was worse at every budget and in every seed: **+0.13 bits per byte** at width 128 after 4,000 steps, and +0.07 at width 256 after 8,000 steps.
2. **Small runs predicted the next one.** A curve fitted to the three smaller budgets predicted the fourth closely, and picked the better model in 10 of 10 seed pairs.

![Test bits per byte by training steps, independent versus shared blocks](docs/figures/study.png)

> **Read this first.** These are tiny models (0.28M to 2.5M parameters) on one A100 MIG slice, far below the leaderboard's scale. Nothing was submitted. Budgets are matched in training steps and tokens, which roughly matches compute here because both models run three blocks per step. The test set was looked at during the study, so confirm on a fresh corpus.

## How it works

```mermaid
flowchart LR
    A["WikiText-2 raw bytes"] --> B["Small byte transformer:<br/>3 block passes"]
    B --> C["Independent:<br/>3 separate blocks"]
    B --> D["Shared:<br/>1 block used 3 times"]
    C & D --> E["Same seed, same byte windows,<br/>4 training budgets"]
    E --> F["Test bits per byte,<br/>paired over 5 seeds"]
```

Pairing means each shared model is compared with the independent model that saw exactly the same data, which removes most of the seed noise.

## Results

| Width | Steps | Independent | Shared | Shared minus independent [95%] | Shared worse |
|--:|--:|--:|--:|--:|--:|
| 128 | 500 | 2.7808 | 2.8973 | +0.1164 [+0.0855, +0.1473] | 5 of 5 |
| 128 | 1,000 | 2.3188 | 2.5077 | +0.1889 [+0.1678, +0.2099] | 5 of 5 |
| 128 | 2,000 | 2.0977 | 2.2576 | +0.1599 [+0.1518, +0.1680] | 5 of 5 |
| 128 | 4,000 | 1.9918 | 2.1222 | +0.1304 [+0.1245, +0.1363] | 5 of 5 |
| 256 | 1,000 | 2.1007 | 2.2003 | +0.0996 [+0.0875, +0.1118] | 5 of 5 |
| 256 | 2,000 | 1.9611 | 2.0516 | +0.0905 [+0.0802, +0.1008] | 5 of 5 |
| 256 | 4,000 | 1.8784 | 1.9606 | +0.0822 [+0.0764, +0.0880] | 5 of 5 |
| 256 | 8,000 | 1.8308 | 1.9014 | +0.0706 [+0.0665, +0.0747] | 5 of 5 |

Parameters: width 128 has 676,992 (independent) vs 280,448 (shared). Width 256 has 2,533,632 vs 954,112.

![Extrapolation error per seed](docs/figures/extrapolation.png)

[Run table](results/study.md) · [Paired numbers](results/paired.json) · [Extrapolation](results/extrapolation.json) · [Study design](docs/study.md)

## What this teaches

- **Fewer parameters is not less compute.** The shared model does the same forward computation per token but has less capacity. It took only 8-9% less time (median time ratio 0.910-0.920).
- **Paired seeds give tight intervals** from only five seed pairs (10 runs).
- **Scaling-law fits can be biased.** The fit was close in three groups but too optimistic for the shared model at width 128.

## Open work

- **Leaderboard baseline, preliminary (1 seed):** our PyTorch port of `nano_arch_ablations/00_baseline` scored 1.3171 BPB on Paloma `c4_en` validation against the official 1.3160, at the same model FLOPs (`results/leaderboard_baseline.json`, chart `docs/figures/leaderboard_baseline.png`). The 3-seed rule (mean within 0.015) needs seeds 1 and 2, about 2 hours each.
- Compare recipes at matched FLOP budgets, holding out the largest run for extrapolation.
- Repeat on a fresh corpus that the study has not seen.

## Try it

```bash
python -m unittest discover -s tests -v   # standard library only
python scripts/demo.py                    # tiny made-up example, prints JSON
```

Redraw the new chart from the saved results (needs matplotlib): `python scripts/plot_extrapolation.py`

[Scaling leaderboard](https://marin.community/speedrun/?track=scaling&xAxis=model_flops&yAxis=absolute) · [Run plan](docs/PLAN.md) · [Ideas log](docs/ideas-log.md) · [Experiment log](docs/experiment-log.md) · [Findings](docs/findings.md) · [Next steps](docs/next-steps.md) · [Learning notes](NOTES.md) · [Cluster guide](docs/slurm-guide.md) · [Sources](NOTICE.md)
