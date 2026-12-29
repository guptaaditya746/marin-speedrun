# Scaling law extrapolation

**Does a fitted loss floor improve compute extrapolation?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

An extrapolation can favour a recipe at large budgets even when it loses at small budgets. A hidden point tests whether the ranking is credible. [Read the reference](https://marin.community/blog/2026/05/11/delphi/)

Start with [the existing project entry point](../scripts/demo.py). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | fixed floor fit |
| Candidate | development-selected floor |
| Outcome | absolute BPB prediction error (lower is better) |
| Independent unit | independent training family |
| Development grid | candidate floor in BPB · 0.6, 0.8, 1 |

Require the floor below all fitting observations. Fit smaller budgets and forecast the next one. Reserve new families for confirmation.

**Source fields.** family, model FLOPs, seed, validation bytes and absolute BPB. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** For BPB = c + a × FLOPs^b, compare the absolute distance between the predicted and observed BPB at the hidden budget.

**What could produce a misleading win?** Shared checkpoints are correlated. Keep all branches from the same training prefix together.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
