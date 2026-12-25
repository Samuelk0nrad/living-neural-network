# Does this particular decision benefit from more computation?

Recorded on 23 December before collecting these visits, after seeing two [whole-visit timing](private-timing-design.md) blocks. This is a separate descriptive test. It cannot change the earlier decision criteria. The [earlier single-request experiment](request-design.md) changed whether the network saw a reading halfway through a cycle. Here every real reading arrives on time. The only intervention changes how often the same network updates memory between two real packets.

## Fork one decision

Use the twelve frozen Metered files from training seeds 1240–1251. Block *b*, starting at zero, gets eight new starts numbered 895000 + 8 × *b* through 895007 + 8 × *b*. Run all seven main bodies, four additional bodies and both motor lags. Each visit contains 500 real packets at 40 ms intervals. Take 16 non-overlapping samples, at zero-based packets 32 × *j* + (*j* modulo 2) for *j* from 0 to 15. This includes both halves of the ordinary 80 ms cycle. Each sample begins on the original visit, so an earlier intervention never changes a later sample.

1. The controller reads the real packet and sends a motor command. The simulator advances under that command or the previous command when the motor lag is 40 ms. The new physical reading stays hidden until the next real packet.
2. Measure the probability *p* of the first silent update and the conditional probability *q* of the second, calculated on a copy after one update. The three possible depths have probabilities 1 − *p*, *p* × (1 − *q*) and *pq*. This diagnostic can ask the second question even when the real controller stops at zero.
3. Keep the command fixed and copy the state of the body, queue, network and random streams. Force zero, one or two memory updates on this one packet. Each update uses the same weights, issued command, observation and feedback. There is no new sensory evidence during those updates. All three copies then choose every later action and depth for themselves. Match motor noise, request draws and exogenous disturbances. Real observations and feedback may diverge in response to changed movements.
4. Record the command, physical reward and count of private calls at each of eight packets, starting with the intervened packet. Compare the first four packets (160 ms) and all eight (320 ms). A private update cannot change the already issued command, the first reward, or the second reward with a 40 ms motor lag. These are placebo checks. The realized depth must also reproduce every later command, reward and count in the corresponding window of an independent, unmodified [ordinary visit](../../lab/continual/loop/spare.py).

## What would show useful allocation?

On each history take the probability-weighted average of the three outcomes. Compare it with always assigning zero, one or two calls **at that instant**. Also ask how the same probability vectors would do if randomly reassigned among eight lives at exactly the same fit, body, motor lag and packet. The mean probability vector gives the exact expectation over all permutations, including fixed points. This preserves expected initial work in each group. Later requests may diverge and incur different charges.

Report both physical reward and net reward per 40 ms packet. Net subtracts 0.01 × 0.25 per silent call within the window, including subsequent decisions and calls on the last packet. The last call can have later benefits beyond this window. This is a modeled charge, independent of hardware latency. The hindsight bound takes the largest observed outcome among the three branches separately for each score. It uses future observations and luck unavailable to the controller.

The central comparison is learned allocation against reassignment over 320 ms on the seven main bodies. A positive difference shows useful local timing information beyond body, motor delay and age. It can coexist with a loss against always skipping. The four additional bodies, shorter window, individual delays, fixed assignments and hindsight bound give context. Contrasts use equal weight per start, age, body and delay within each training block. Report descriptive 95% paired bootstrap intervals from 20,000 resamples of twelve training blocks with seed 12009. No sample is an independent training run.

A positive local gain would not establish planning, long-term improvement, safety, or the ability to predict unseen outcomes. In particular, changing every depth would change which histories the network encounters. Only the evaluator can inspect the copies. Nothing changes in the deployed controller.

## Reproduction

Use the [portable CPU environment](reproduce.md). Each archive stores the model digest, starts, probabilities, command traces with unused motor columns padded with zeros, rewards, call counts and a fingerprint of the independent reference windows. The replay compares all arrays exactly. Select one block by appending `--fits 1240` to either command.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m lab.continual.loop.silent_value --evaluate --resume --jobs 6
.venv/bin/python -W error -m lab.continual.loop.silent_value --replay --jobs 6
```

[Results](silent-value.md) · [Study implementation](../../lab/continual/loop/silent_value.py) · [Overview](README.md)
