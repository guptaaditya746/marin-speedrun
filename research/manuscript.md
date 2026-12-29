# Scaling law extrapolation — working manuscript

## Abstract

An extrapolation can favour a recipe at large budgets even when it loses at small budgets. A hidden point tests whether the ranking is credible. We propose a paired study of development-selected floor against fixed floor fit. The primary question is whether the change improves absolute BPB prediction error on unseen groups.

## Methods

Require the floor below all fitting observations. Fit smaller budgets and forecast the next one. Reserve new families for confirmation. The proposed search varies candidate floor in BPB over 0.6, 0.8, 1. We select the best mean development gain, resolving ties by the listed order. Each independent training family contributes equally to the exploratory estimate.

For BPB = c + a × FLOPs^b, compare the absolute distance between the predicted and observed BPB at the hidden budget.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| absolute BPB prediction error | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

Shared checkpoints are correlated. Keep all branches from the same training prefix together. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[Marin scaling study](https://marin.community/blog/2026/05/11/delphi/)

## First depth-sharing ladder

At width 128 after 4,000 updates on WikiText-2 raw, the independent model averaged 1.9918 test bits per byte. Repeating one shared block scored 2.1222 with 280,448 parameters versus 676,992. The shared version lost on 5 of five seeds. The reduced comparison uses identical byte windows across each pair.

Test the width interaction and extrapolate the final point from the first three log budgets. Compare predicted and observed rankings under each seed.

![Five-seed budget ladder](../docs/figures/study.png)

## Width replication

Sharing at width 256 changed error by +0.0706 bits per byte at 8,000 steps. Its parameter count was 37.7% of the independent model's. The fit from the first three budgets gave a valid decaying curve for 10 of 10 pairs and preserved the final ranking for 10 pairs. This retrospective diagnostic used already inspected test data.
