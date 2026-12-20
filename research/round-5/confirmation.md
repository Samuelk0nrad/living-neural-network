# Round 5 confirmation plan

Frozen on 20 December before running the reserved cable family. The
development comparisons on arms, the drone and generated layouts informed
these choices. The first 12 lives are too few to pick a winning update
rule reliably. Use six new initializations, **20 through 25**, with eight
paired lives per initialization. All families in training remain unchanged.
The cable connects two masses only when it is taut. This equation is absent
from pretraining. It still shares observations, numerical integration, room
boundaries and controls with other generated worlds. The signal is transfer
in a related simulator. Hardware transfer remains an open question.

Report means over lives, paired wins and per-initialization differences.
Repeated visits, actions and individual ticks are never counted as
independent trials. Treat differences that change sign across training
initializations cautiously. Do not select or refit a new method on these
results. A later iteration will need a new test family.

## A · Remembering bodies

Use the original A → B → A → C → B → A design, 20 seconds per visit, 25
grid commands and two-step planning. Use two sensor offsets and two motors.
Keep the known zero target, original six training passes over 4,096 generated
round-4 episodes with varied delay, and matching before/after source panel.

- First repeat the original arm, delayed arm and raw drone route on seeds
  8000–8047. Then run cable, ordinary arm and raw drone on seeds 8100–8147.
  The latter two bodies use offsets of 100,000 and 200,000 from the life seed.
- Retain the temporal model from scratch with original updates, pretrained
  frozen, original updates and slow updates. Include the temporary-weight
  variant because it reduced the loss on new arrivals. Include slow GRU and
  slow GRU trained on context switches. The latter had the strongest absolute
  return in development but still underperformed its isolated copy.
- Compare each with frozen temporal weights. Primary outcome is mean
  early reward on the three returns. Report the two cable returns separately,
  first visits, gaps to the paused copies, drone crashes and source error.
  Poor initial skill cannot be redeemed by a small gap alone.

## B · One learner through three interfaces

Each life goes from the **five-sensor, three-motor cable** to the full
eight-sensor arm, back to cable, then the five-sensor single-motor cart and
pole, arm and cable. Same visit timing and offsets as A. Use seeds 9000–9047.
The cart and pole was difficult in development. Keep that failure visible.
The model sees only the shuffled readings, issued commands and real rewards.
Only the control tests in A and C get a known zero target.

- Pretrain on 4,096 episodes across four sizes and four families for eight
  passes, H = 8, W = 48. Carry the model, update state and experience between
  visits. Clear incompatible short histories. Use the same two-step horizon
  and 25 continuous proposals per decision throughout.
- Compare absolute readings plus motion with slow updates against frozen
  weights, the same network learning from scratch with the original step
  size, the original reward-change predictor with slow updates, the
  temporary reward fit trained on varied objectives with slow updates,
  neutral and random commands. For the passive controls use all neutral or
  all random commands throughout. Report each body separately.
- Primary outcome is whole-visit native reward on cable across its three
  visits relative to neutral commands. Also report paired differences from
  frozen weights, the arm and cart-pole results, failures, and return gaps.
- Separately compare the absolute readout with and without the temporary
  fit under varied goal pretraining, both with slow updates. On the cable
  use **2/2** and **5/3**, reversing the hidden offset after 100 decisions
  exactly as in the [goal study](goals.md). Seeds 9100–9147. The main
  measure is mean reward over the second half for each size. Keep each
  quarter after the reversal. A positive result only on 2/2 would still
  leave the problem of identifying useful channels open.

## C · Transfer of the scaling choices

Use a fresh 2/2 cable, seeds 9200–9247. Keep the known goal, frozen weights,
two-step planning, grid and timing of the scale study. Test the anchor,
width 128, the varied slide-only set, and 16,384 episodes at equal updates.
These isolate the strongest source prediction, narrow training and more
distinct experience from the original anchor. Each gets 8,192 updates.
Use the same 16,384-episode pool and trial draws as in the scale study.
Primary outcome is first-five-second reward relative to the anchor.
Also measure whole visits and prediction error on the generated source panel.
Do not infer a scaling law or claim equivalence from similar means.
