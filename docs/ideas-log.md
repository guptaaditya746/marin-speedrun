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
