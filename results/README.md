# Results

| File | What it holds |
|---|---|
| [study.json](study.json) | All 80 byte-model runs: width, steps, seed, shared or not, test bits per byte, time. |
| [study.md](study.md) | The same runs as a paired table. |
| [paired.json](paired.json) | Shared minus independent per width and budget, over 5 seeds. |
| [extrapolation.json](extrapolation.json) | Prediction of the largest budget from the three smaller ones, per seed. |
| [leaderboard_baseline.json](leaderboard_baseline.json) | PyTorch port of Marin's `nano_arch_ablations/00_baseline`: settings, data revisions and checksums, Paloma c4_en BPB with learning curve, GPU, and the public leaderboard points. One seed (preliminary). |
| [demo.json](demo.json) | Output of the tiny made-up CPU demo. CI runs the demo but does not compare it with this file. |

None of these is an official competition score. The main [README](../README.md) explains each result and its limits.

## Run record

Save one Markdown report per run with its date, commit, configuration, seed, data revision, split, evaluator, hardware, elapsed time, reference score, candidate score, uncertainty and conclusion. Keep raw outputs in `runs/`.

## Which GPU

Scripts run on exactly one GPU: an A100 MIG slice or a full A100 40 GB ([scripts/gpu.py](../scripts/gpu.py)). New result files record `gpu` (name and memory). A slice and a full card run at different speeds, so the summary scripts refuse to compare results from different GPUs. Older files only record the name, which already tells them apart (a slice name ends in `MIG 3g.20gb`).
