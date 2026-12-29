# Interview prep: Marin Speedrun scaling study

**How to use this page:** read a question, answer it out loud in under 90 seconds, then open the model answer.
Interviewers almost always ask "why?" next, so practise the reason, not only the fact.

> **Read this first.** This is a small study in the spirit of the Marin Speedrun scaling track, not a leaderboard entry.
> The models are tiny (280,448 to 2,533,632 parameters), byte-level, trained on WikiText-2 on one A100 MIG slice
> (a fraction of one GPU). Nothing was submitted. The test set was looked at during the study, so every result here
> still needs a confirmation on a fresh corpus. All numbers come from [`results/`](../results/README.md).

## Whole project in one picture

```mermaid
flowchart LR
    A["Data<br/>WikiText-2 raw bytes"] --> B["Method<br/>small byte transformer,<br/>3 block passes"]
    B --> C["Two recipes<br/>independent: 3 blocks<br/>shared: 1 block used 3 times"]
    C --> D["Design<br/>2 widths x 4 budgets x 5 seeds<br/>= 80 runs, paired by seed"]
    D --> E["Evaluation<br/>test bits per byte,<br/>paired t interval"]
    E --> F["Result 1<br/>shared worse in 40 of 40 pairs,<br/>+0.0706 to +0.1889 bits per byte"]
    E --> G["Result 2<br/>3-point fit kept the ranking 10 of 10,<br/>but was too optimistic for shared, width 128"]
    F --> H["Lesson<br/>fewer parameters is not less compute,<br/>test set was seen, confirm on fresh data"]
    G --> H
```

## 60-second pitch

> I asked: if you reuse one transformer block three times instead of training three separate blocks,
> do you get a better model for the same compute? I trained tiny byte-level models on WikiText-2,
> at two widths and four training lengths, with five seeds each, so 80 runs. Each shared model was paired with an
> independent model that saw exactly the same bytes, to cancel seed noise. Sharing saved about 60% of
> the parameters, but it lost in all 40 pairs, by 0.07 to 0.19 bits per byte, and it saved only 8 to 9% of the time.
> The lesson: fewer parameters is not less compute. I also checked whether the three smaller budgets predict the
> largest one. They kept the right winner 10 of 10 times, but the gap was large, so that was easy,
> and the fit was too optimistic for one model. I looked at the test set during the study, so a fresh corpus must confirm it.

## Likely interview questions

1. What is "bits per byte", and why use it instead of loss per token?
   > *your answer*

   <details><summary>Model answer</summary>

   It is the average number of bits the model needs to encode each byte of text. You take the cross-entropy loss in
   nats, divide by ln 2 to get bits, and divide by the number of bytes. Lower is better. Because it is per byte of the
   original text, it does not depend on the tokenizer, so models with different tokenizers can be compared fairly.
   Here the models read raw bytes, so one token is one byte. My best model reached 1.8308 bits per byte (independent,
   width 256, 8,000 steps, mean of 5 seeds).

   </details>

2. Why did you compare the two recipes in seed pairs instead of comparing two averages?
   > *your answer*

   <details><summary>Model answer</summary>

   With the same seed, both models see exactly the same random byte windows in the same order. So the "luck" of the
   data order is shared, and it cancels when I take the difference. In maths: Var(B − A) = Var(A) + Var(B) − 2 Cov(A, B),
   and the covariance is large when the data order is shared. That is why only five pairs gave tight intervals: at
   width 128 after 4,000 steps the difference was +0.1304 with a 95% interval of [+0.1245, +0.1363].

   </details>

3. The shared model has only 41.4% of the parameters. Why was it not much faster?
   > *your answer*

   <details><summary>Model answer</summary>

   Because compute per token depends on how many block passes you run, not on how many different weights you store.
   Both models run three block passes per token, so the forward computation is almost the same. Sharing only saves
   memory and a little optimizer work. The measured median time ratio (shared / independent) was 0.910 to 0.920, so
   only 8% to 9% less wall time. And that time includes validation and checkpoint writes, so it is a rough number.

   </details>

4. How did you make the comparison "fair"? What exactly is matched?
   > *your answer*

   <details><summary>Model answer</summary>

   Both arms get the same number of training steps and therefore the same tokens (for example 4,096,000 tokens at
   500 steps), the same seed, the same data windows, and the same schedule. Because both run three block passes,
   matching steps roughly matches compute. What is *not* matched is the number of stored parameters. So the honest
   question answered is "at equal compute, is sharing better?" and the answer was no. A study at equal stored size
   (for example a wider shared model) would answer a different question.

   </details>

5. Weight sharing lost everywhere. Why do you think it lost?
   > *your answer*

   <details><summary>Model answer</summary>

   With sharing, the three passes must use the same weights, so the model has less capacity: 280,448 instead of
   676,992 parameters at width 128. It does the same amount of work but with fewer "knobs" to learn from. The gap did
   shrink at the larger width and longer training: at width 256 it fell from +0.0996 (1,000 steps) to +0.0706
   (8,000 steps). But it never crossed zero, and I only have four budgets, so I cannot claim it would cross later.

   </details>

6. Did the result hold everywhere, or only on average?
   > *your answer*

   <details><summary>Model answer</summary>

   Everywhere. There are 8 settings (2 widths × 4 budgets) with 5 seed pairs each, so 40 pairs, and the shared model
   was worse in every one of them. All 8 intervals are above zero; the smallest lower bound is +0.0665 (width 256,
   8,000 steps). One caution: the 8 intervals are not independent tests, because the settings share the same corpus
   and test text, so I treat them as a description, not as 8 separate proofs.

   </details>

7. How did you predict the largest budget from the smaller ones?
   > *your answer*

   <details><summary>Model answer</summary>

   Each budget doubles the steps. I assumed that each doubling removes a constant fraction of the remaining
   improvement, which is what a power law with a floor gives you. With three scores a, b, c, the next drop is
   (b − c) × (b − c)/(a − b), so the prediction is c − (b − c)²/(a − b). If the curve was flat, rising or speeding up,
   I recorded no prediction instead of forcing one. Then I compared the prediction with the real fourth run, which
   was hidden from the fit.

   </details>

8. The fit picked the winner 10 of 10 times. Is that impressive?
   > *your answer*

   <details><summary>Model answer</summary>

   Not very, and I would say so. The gap between the recipes at the last budget was at least +0.0706 bits per byte,
   while the prediction errors were at most 0.0343 in size. When the gap is that big, almost any reasonable fit keeps
   the ranking. A real test of extrapolation is a case where the curves are close or cross. The more useful number is
   the error itself: within 0.008 for every independent model.

   </details>

9. Where did the extrapolation fail, and why?
   > *your answer*

   <details><summary>Model answer</summary>

   For the shared model at width 128 it was too optimistic on all 5 seeds: the real score was 0.0102 to 0.0343 bits
   per byte worse than predicted. So that model slowed down more than a "constant fraction per doubling" curve
   expects. A likely reason is that the small shared model is closer to its capacity limit, so its curve bends
   toward a higher floor. With only three points to fit, the method cannot see that bend. The lesson: a scaling fit
   can be biased exactly for the model you most want to judge.

   </details>

10. You say the test set was "seen". Why does that matter if you never trained on it?
    > *your answer*

    <details><summary>Model answer</summary>

    Because I looked at test scores while deciding what to run next (for example, adding the width 256 follow-up).
    Every decision made after looking at test scores is a small piece of tuning on the test set. It does not change
    the 40 of 40 result much, because the gap is so large, but it means the numbers are no longer a clean held-out
    estimate. The fix is to confirm on a corpus the study has never touched. This is a real gap, documented in the
    README.

    </details>

11. Why does every budget train from scratch instead of reading checkpoints from one long run?
    > *your answer*

    <details><summary>Model answer</summary>

    The learning rate decays to zero in the last fifth of each run. A checkpoint at step 1,000 of a 4,000-step run
    has not had that cool-down, so it would look worse than a real 1,000-step run. Training each budget fresh keeps
    the comparison clean, at the cost of more compute. Sharing a training prefix and branching off cool-downs is a
    cheaper idea to test next, as long as the shared compute is counted honestly.

    </details>

12. Is this result comparable to the Marin leaderboard?
    > *your answer*

    <details><summary>Model answer</summary>

    No. The leaderboard uses much larger models, its own data, evaluator and FLOP accounting. My models have at most
    2,533,632 parameters and use WikiText-2 bytes. What carries over is the method: paired seeds, a hidden largest
    budget, and the habit of checking whether a "cheaper" recipe is really cheaper in compute.

    </details>

13. What would you do next, and what result would change your mind about sharing?
    > *your answer*

    <details><summary>Model answer</summary>

    First, repeat on a fresh corpus. Second, compare at equal FLOPs with several model sizes per budget, and hold out
    the largest budget again. Third, test sharing at equal *stored size*, where it could plausibly win, because a
    shared model can be wider for the same bytes. I would change my mind if a shared model beat an independent model
    of the same compute in most seed pairs on fresh data, with an interval that excludes zero.

    </details>

## Bugs to find

Each snippet is adapted from this repo's real code. **One bug was planted in each for practice.** The real code
in `scripts/` does not have these bugs.

### Bug 1: the paired difference

```python
def contrast(independent, shared):
    # independent, shared: lists of test bits per byte, one per seed 0..4
    independent = sorted(independent)
    shared = sorted(shared)
    delta = [s - i for i, s in zip(independent, shared)]
    m = statistics.mean(delta)
    half = 2.776 * statistics.stdev(delta) / math.sqrt(len(delta))
    return dict(mean=m, range95=[m - half, m + half])
```

*Hint:* what does each pair have in common in the real study?

<details><summary>Answer</summary>

Sorting each list separately breaks the pairing: seed 3 of one arm is now matched with some other seed of the other
arm. The mean stays the same, but the interval is wrong (pairs by rank, not by shared data order). Pair by seed
(`zip` in seed order, no sorting), which is what `scripts/paired.py` does.

</details>

### Bug 2: the training loss

```python
def loss(net, batch):
    # batch: [windows, LENGTH + 1] bytes
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = net(batch[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), batch[:, :-1].reshape(-1))
```

*Hint:* what should the model predict at each position?

<details><summary>Answer</summary>

The targets are the inputs themselves (`batch[:, :-1]`), not the next byte. The model can see the current byte, so
the loss drops to almost zero and the bits per byte look amazing but mean nothing: target leakage. The targets must
be shifted by one: `batch[:, 1:]`.

</details>

### Bug 3: averaging over batches

```python
@torch.no_grad()
def bpb(net, data, count=1024):
    n = min(count, (len(data) - 1) // LENGTH)
    rows = data.unfold(0, LENGTH + 1, LENGTH)[:n]
    total = sum(loss(net, b) for b in rows.split(BATCH))   # loss = mean over the batch
    return total.item() / (n * math.log(2))
```

*Hint:* the last batch is usually smaller than the others.

<details><summary>Answer</summary>

`loss` returns a *mean* per batch, but the sum treats every batch as if it had one window, and then divides by the
number of windows. The result is far too small, and the last, smaller batch gets the same weight as a full one
(wrong denominator). Multiply each batch mean by its size before summing: `loss(net, b) * len(b)`.

</details>

### Bug 4: the hidden point

```python
for (width, shared, seed), obs in groups.items():
    x, y = np.array(sorted(obs)).T          # 4 budgets, each double the last
    a, b, c = y[1:]                          # three points for the fit
    if a <= b or b <= c or a - b <= b - c:
        pred = None
    else:
        pred = c - (b - c) ** 2 / (a - b)
    error = None if pred is None else pred - y[-1]
```

*Hint:* which score is supposed to be hidden from the fit?

<details><summary>Answer</summary>

`y[1:]` uses the 2nd, 3rd and 4th scores, so the "hidden" 4th score is inside the fit. It also predicts one doubling
*beyond* the last point, then compares with the last point. This is leakage plus an off-by-one. Use the first three:
`a, b, c = y[:3]`.

</details>

## CV bullet points

- Ran a paired study of 80 tiny byte-level transformers on WikiText-2 (2 widths × 4 budgets × 5 seeds, not a
  leaderboard score) and showed that reusing one block three times cuts parameters to 37.7%–41.4% but worsens test
  bits per byte in all 40 seed pairs (+0.0706 to +0.1889).
- Showed that fewer parameters did not mean less compute: the shared model with about 60% fewer parameters saved only
  8%–9% of wall time, because both models run three block passes per token.
- Built a hidden-point check of 3-budget extrapolation: errors within 0.008 bits per byte for all independent models
  and the correct winner in 10 of 10 seed pairs, but a consistent 0.0102–0.0343 optimistic bias for the small shared
  model, which I reported as a limit.

## Be ready for these follow-ups

- *"Is this result good?"* The sharing result is clear and consistent (40 of 40 pairs), but it is on tiny models and
  one small corpus, and the test set was seen. It is a solid small study, not a scaling-law claim.
- *"What was your part?"* I worked with an AI assistant on code and runs. A decision I made and can defend: training
  every budget from scratch rather than reading early checkpoints, because the learning-rate cool-down would make
  early checkpoints look worse than real short runs.
- *"Why only five seeds?"* Pairing made five enough here: the narrowest interval is only about ±0.004 wide around
  +0.0706. For small effects I would need more seeds.
- *"Why not FLOPs on the x-axis?"* Both recipes do the same work per step, so steps are a fair proxy here. For recipes
  with different compute per step, I would count FLOPs.

## Where every number comes from

All files are in `results/`. "mean of 5 seeds" means the mean of `test_bpb` over seeds 0–4 in `study.json` (also shown
in `study.md`). Pair keys in `paired.json` are `"<width>-<steps>"`.

| Number | Meaning | Source |
|---|---|---|
| 280,448 | parameters, shared, width 128 | `study.json -> [config.width=128, shared=true] -> params` |
| 676,992 | parameters, independent, width 128 | `study.json -> [width=128, shared=false] -> params` |
| 954,112 | parameters, shared, width 256 | `study.json -> [width=256, shared=true] -> params` |
| 2,533,632 | parameters, independent, width 256 | `study.json -> [width=256, shared=false] -> params` |
| 80 | number of runs | `study.json` (list length) |
| 2 widths, 4 budgets, 5 seeds | design (128/256; 500–4,000 and 1,000–8,000 steps; seeds 0–4) | `study.json -> config` |
| 1,000 / 4,000 / 8,000 / 500 steps | budgets named in the text | `study.json -> config.steps` |
| 4,096,000 | training tokens at 500 steps | `study.json -> [steps=500] -> tokens` |
| 40 of 40 | pairs where shared was worse (8 settings × 5) | `paired.json -> * -> bpb -> improved` (all 0) |
| +0.0706 [+0.0665, +0.0747] | shared − independent, width 256, 8,000 steps | `paired.json -> 256-8000 -> bpb -> mean, range95` |
| +0.1889 | largest gap, width 128, 1,000 steps | `paired.json -> 128-1000 -> bpb -> mean` |
| +0.1304 [+0.1245, +0.1363] | gap, width 128, 4,000 steps | `paired.json -> 128-4000 -> bpb -> mean, range95` |
| +0.0996 | gap, width 256, 1,000 steps | `paired.json -> 256-1000 -> bpb -> mean` |
| 0.07 to 0.19 (pitch) | the same range, rounded outward | `paired.json -> 256-8000 / 128-1000 -> bpb -> mean` |
| 1.8308 | best mean test bits per byte (independent, width 256, 8,000 steps) | `study.json`, mean of 5 seeds (also `study.md`) |
| 41.4% / 37.7% | shared params ÷ independent params | `paired.json -> 128-* / 256-* -> size_ratio` (0.4143, 0.3766) |
| about 60% fewer | 1 − size ratio = 58.6% to 62.3% | `paired.json -> size_ratio` |
| 0.910 to 0.920; 8% to 9% | median time ratio shared ÷ independent; 1 − ratio | `paired.json -> * -> median_duration_ratio` (min 0.9101, max 0.9200) |
| 10 of 10 | seed pairs where the fit kept the ranking | `extrapolation.json -> * -> rank_agrees` |
| 0.0343 | largest prediction error in size | `extrapolation.json -> width128-seed3 -> shared -> error` (−0.0343) |
| within 0.008 | largest independent error in size (0.0078) | `extrapolation.json -> width256-seed2 -> independent -> error` |
| 0.0102 to 0.0343 | shared, width 128: real minus predicted, all 5 seeds | `extrapolation.json -> width128-seed* -> shared -> error` |
| about ±0.004 | half-width of the narrowest interval | `paired.json -> 256-8000 -> bpb -> range95` |
| 3 block passes | architecture fact, the same in both arms (not a result) | `scripts/byte_lm.py -> LM.forward` |
