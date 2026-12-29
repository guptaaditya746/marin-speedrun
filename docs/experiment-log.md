# Experiment Log

## First depth-sharing ladder

At width 128 after 4,000 updates on WikiText-2 raw, the independent model averaged 1.9918 test bits per byte. Repeating one shared block scored 2.1222 with 280,448 parameters versus 676,992. The shared version lost on 5 of five seeds. The reduced comparison uses identical byte windows across each pair.

Run the small-grid command in [the study design](study.md). Five seeds at four step counts and two parameter layouts give 40 training runs. Use the complete five-pair contrasts in [the table](../results/study.md). The common test split is a diagnostic throughout. The first Torch import failed until torchgen was staged alongside the existing environment. Smoke training and CPU causality, split-collision and uniform-loss checks then passed.

## Width replication

Sharing at width 256 changed error by +0.0706 bits per byte at 8,000 steps. Its parameter count was 37.7% of the independent model's. The fit from the first three budgets gave a valid decaying curve for 10 of 10 pairs and preserved the final ranking for 10 pairs. This retrospective diagnostic used already inspected test data.

Predict the fourth score from the first three via a geometric sequence of decreases. Reject flat, increasing and accelerating curves. Record unavailable predictions as null. Inspect [individual errors](../results/extrapolation.json). Run both commands from [the study design](study.md). Execute `python scripts/paired.py` and `python scripts/plot_study.py` from the repository root with Matplotlib 3.10.8. The [run table](../results/study.md) reports paired 95% intervals.
