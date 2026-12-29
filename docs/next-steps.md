# Next steps

[Existing ideas](ideas-log.md) · [Run plan](PLAN.md)

Measure absolute bits per byte at several matched FLOP budgets. Hold out the largest run for extrapolation.

## First depth-sharing ladder

At width 128 after 4,000 updates on WikiText-2 raw, the independent model averaged 1.9918 test bits per byte. Repeating one shared block scored 2.1222 with 280,448 parameters versus 676,992. The shared version lost on 5 of five seeds. The reduced comparison uses identical byte windows across each pair.

Test the width interaction and extrapolate the final point from the first three log budgets. Compare predicted and observed rankings under each seed.
