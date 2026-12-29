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

## First depth-sharing ladder

At width 128 after 4,000 updates on WikiText-2 raw, the independent model averaged 1.9918 test bits per byte. Repeating one shared block scored 2.1222 with 280,448 parameters versus 676,992. The shared version lost on 5 of five seeds. The reduced comparison uses identical byte windows across each pair. [Measurements](results/study.json) · [Run instructions](docs/experiment-log.md) · [Cluster guide](docs/slurm-guide.md)

## Width replication

Sharing at width 256 changed error by +0.0706 bits per byte at 8,000 steps. Its parameter count was 37.7% of the independent model's. The fit from the first three budgets gave a valid decaying curve for 10 of 10 pairs and preserved the final ranking for 10 pairs. This retrospective diagnostic used already inspected test data.
