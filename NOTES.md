# Reading a scaling curve

The horizontal axis measures model FLOPs. The vertical axis measures absolute validation bits per byte, where lower is better. Record wall time separately because hardware throughput varies.

The demo fits `BPB = floor + exp(intercept) × FLOPs^slope`. Subtracting a fixed floor makes the remaining curve linear in log space. A steeper slope can still give worse projected BPB if the intercept or floor is higher.

## Check the extrapolation

Hide the largest measurement and predict it from the smaller ones. Repeat over plausible floors and report how often the recipe ranking changes. Use the official fitting procedure for comparisons with the leaderboard.
