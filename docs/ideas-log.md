# Ideas log (Marin Speedrun)

## To try

### 1. Which allocation of tokens and parameters scales best?

At each FLOP budget train several model sizes on the same corpus with matched compute. Fit a curve through development winners and compare with a fixed token-to-parameter ratio. Require lower measured BPB at the reserved budget across seeds.

### 2. Can small runs predict a change in architecture?

Compare dense and parameter-sharing variants on a geometric compute ladder. Fit each family independently and hide the final point. Report prediction error, measured ranking and sensitivity to the loss floor. Trust a projected crossover only after a larger run confirms it.

### 3. Can intermediate checkpoints replace separate training runs?

Compare independent schedules with a shared training prefix and separate cooldown branches. Count shared FLOPs once for total study cost and include the full prefix in each model's compute. Require comparable held-out BPB predictions at lower total study cost.

## Tried: worked

No measured runs yet. Record compute, scores, uncertainty and artifact links.

## Tried: did not work (and why)

Record unstable fits, divergence and ranking reversals here.

## First depth-sharing ladder

At width 128 after 4,000 updates on WikiText-2 raw, the independent model averaged 1.9918 test bits per byte. Repeating one shared block scored 2.1222 with 280,448 parameters versus 676,992. The shared version lost on 5 of five seeds. The reduced comparison uses identical byte windows across each pair.

Test the width interaction and extrapolate the final point from the first three log budgets. Compare predicted and observed rankings under each seed.

## Width replication

Sharing at width 256 changed error by +0.0706 bits per byte at 8,000 steps. Its parameter count was 37.7% of the independent model's. The fit from the first three budgets gave a valid decaying curve for 10 of 10 pairs and preserved the final ranking for 10 pairs. This retrospective diagnostic used already inspected test data.
