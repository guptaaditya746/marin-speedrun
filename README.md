# Marin Speedrun · scaling track

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

Which training recipe gives the lowest absolute bits per byte (BPB) at a fixed model FLOP budget?

[Scaling leaderboard](https://marin.community/speedrun/?track=scaling&xAxis=model_flops&yAxis=absolute) · [Run plan](docs/PLAN.md) · [Ideas log](docs/ideas-log.md) · [Notes](NOTES.md)

The local demo fits a power law to four invented runs with a fixed loss floor and projects BPB at 10²² FLOPs. The leaderboard fits an asymptote. This simplified example illustrates sensitivity to the assumed floor. Real training and evaluation are pending.

## Quick start

From the repository root with Python 3.11 or newer, run

```bash
python scripts/demo.py
python -m unittest discover -s tests -v
```

[Example output](results/demo.json) · [Implementation](src/marin_speedrun/baseline.py)
