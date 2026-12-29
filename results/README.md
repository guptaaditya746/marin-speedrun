# Results

| File | What it holds |
|---|---|
| [study.json](study.json) | All 80 byte-model runs: width, steps, seed, shared or not, test bits per byte, time. |
| [study.md](study.md) | The same runs as a paired table. |
| [paired.json](paired.json) | Shared minus independent per width and budget, over 5 seeds. |
| [extrapolation.json](extrapolation.json) | Prediction of the largest budget from the three smaller ones, per seed. |
| [demo.json](demo.json) | Output of the tiny made-up CPU demo. CI runs the demo but does not compare it with this file. |

None of these is an official competition score. The main [README](../README.md) explains each result and its limits.

## Run record

Save one Markdown report per run with its date, commit, configuration, seed, data revision, split, evaluator, hardware, elapsed time, reference score, candidate score, uncertainty and conclusion. Keep raw outputs in `runs/`.
