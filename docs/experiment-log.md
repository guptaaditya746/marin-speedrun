# Experiment Log

## First depth-sharing ladder

At width 128 after 4,000 updates on WikiText-2 raw, the independent model averaged 1.9918 test bits per byte. Repeating one shared block scored 2.1222 with 280,448 parameters versus 676,992. The shared version lost on 5 of five seeds. The reduced comparison uses identical byte windows across each pair.

Run the small-grid command in [the study design](study.md). Five seeds at four step counts and two parameter layouts give 40 training runs. Use the complete five-pair contrasts in [the table](../results/study.md). The common test split is a diagnostic throughout. The first Torch import failed until torchgen was staged alongside the existing environment. Smoke training and CPU causality, split-collision and uniform-loss checks then passed.
