# Paired byte study

## Data

Use [wikitext-2-raw-v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) at `b08601e04326c79dfdd32d625aee71d232d685c3`. Place the three Parquets outside Git as train.parquet, validation.parquet and test.parquet. Compare hashes against each published configuration. Join text rows with a single newline and encode UTF-8. Score one next-byte target per byte after the initial token and drop the final incomplete context. The validation diagnostic uses up to 1,024 chunks. Test uses complete chunks of 128. Windows start 128 bytes apart, so a boundary byte is a target once and a context token once.

## Run

Stage Python 3.11, Torch 2.4.0+cu124, NumPy 1.26.4 and PyArrow 23.0.1. Use one A100 MIG device and two CPU threads. From a private node-local checkout run:

```bash
python scripts/test_byte.py
python scripts/byte_lm.py "$DATA" runs/small --steps 500 1000 2000 4000 --seeds 0 1 2 3 4
python scripts/byte_lm.py "$DATA" runs/wide --width 256 --steps 1000 2000 4000 8000 --seeds 0 1 2 3 4
```

Each arm uses three applications of a four-head pre-norm block. The shared arm reuses one set of block parameters. Keep the same random byte offsets across each seed pair. Accumulate two 32-window microbatches in BF16 autocast per step. AdamW peaks at 0.002, warms up over 50 updates and decays linearly in the final fifth. Clip global gradient norm to one. Each budget starts fresh. Every 500 steps, replace a local checkpoint atomically. Rerunning the same command restores model, optimizer and sample stream. Leave the scratch folder outside version control.

## Interpretation

This WikiText study isolates a depth-sharing choice with equal token exposure and approximately equal forward compute. Stored parameters and optimizer work differ. Time includes validation and checkpoint writes. Different budgets share training text. Five seed pairs quantify training variability on this corpus. Intervals use a paired t statistic with four degrees of freedom and are descriptive across multiple comparisons. Use the extra width as a follow-up after the initial grid. Test performance was monitored, so reserve a fresh corpus for confirmation.
