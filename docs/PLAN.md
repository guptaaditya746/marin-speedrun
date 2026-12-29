# Scaling experiment

1. Pin the [Marin reference](https://marin.community/speedrun/), training corpus, evaluator and FLOP accounting convention. Record model dimensions, token count, seed, validation bytes and data order.
2. Run a reference recipe at four or more distinct budgets. Match FLOPs across recipes and repeat seeds. Keep the highest budget hidden during fitting.
3. Compare predicted and measured absolute BPB at the hidden budget. Estimate uncertainty by resampling independent runs at each budget.
4. Refit with the reference method. Report measured points separately from projections at 10²² model FLOPs. Save training logs, timing, hardware and revision alongside the table.
