# Does the training signal value a private update correctly?

Recorded on 23 December before collecting these measurements. The [Metered pilot](spare.md) improved on some bodies when allowed to request extra updates and regressed on others. We had seen two independent whole-visit blocks and preliminary [individual interventions](silent-value-design.md). This diagnostic leaves those comparisons unchanged. It asks whether an approximation in training is worth replacing.

## What the network currently learns

The motor receives its command on every real packet. Before the next packet, one set of recurrent weights can update memory zero, one or two times. Write *p* for the probability of the first call and *q* for the conditional probability of a second. Each is the sigmoid of a logit averaged over sensor–motor pairs. The probabilities of the three outcomes are 1 − p, p(1 − q) and pq. Neither write can change the command already sent.

[The training code](../../lab/continual/loop/online.py) samples a depth. To decide whether more computation would have helped, its backward pass projects the derivative at that sampled state onto the two finite changes of memory. A linear continuation value would give the correct slope. Under later nonlinear control, each change of memory can send the body down a different trajectory. The exact expected local charge is already differentiated. An apparent agreement could come from that shared charge alone.

The [stochastic computation graph framework](https://arxiv.org/abs/1506.05254) separates random choices from ordinary differentiable operations. [Expected policy gradients](https://www.jmlr.org/papers/v21/18-012.html) motivate summing over the available choices. Here the only choice we enumerate is the current depth. We can evaluate it by copying the training simulation. No extra critic, policy or inference rule is needed.

## One intervention per generated life

Use the twelve frozen Metered files from training seeds 1240–1251. Generate a fresh practice batch for each of four sensor × motor layouts in order, 4 × 2, 6 × 3, 5 × 1 and 8 × 2. For zero-based training block *b* and layout *j* use seed 896000 + 4b + j. Keep variety 4, the original 64 events at 40 ms per event, 48 lives, the original motor noise and delays, the uniform price per life, and the original gradient bounds. Training receives real readings on every packet. None of the native evaluation bodies or held-out test starts enter these runs.

In each batch assign life *i* to position *i* modulo six in the list **0, 15, 32, 49, 60, 63**. Each position gets eight separate lives. Both halves of the ordinary two-packet cycle occur. There are 2,304 independent probe histories conditional on the fitted files, including 384 terminal checks. Each history has one intervention. No earlier intervention can affect a later sample. For uncertainty the unit is still one of twelve paired training blocks.

1. Run the existing Metered forward and backward pass. Read the gradient of each of the two logits by summing gradients of coordinate 4 over the wires entering its mean. Check that the full sum over both decisions, all packets and lives recovers the gradient of the shared request bias.
2. Repeat the same simulation three times. On the selected packet for each life set only its private sampling draw to select a specified depth. Keep the two probabilities, charge derivative and straight-through backward rule unchanged. Reuse all subsequent draws. Each copy chooses its own later actions and calls, including any reactions to changed observations. Verify the shared prefix, the already sent command and reward, and exact reproduction of all commands, rewards and call counts at the originally sampled depth. Verify its measured logit gradients too.
3. Use the actual sampled gradient as the primary diagnostic. Also average the three forced gradients according to their conditional depth probabilities. Remaining disagreement survives averaging over the local draw. It can include errors in later straight-through gradients and the effect of the training clamps.

The code uses CPU float32 with the actual checkpoint weights and training equations, including the hidden-state and command gradient clamps. It analyzes fresh draws at the end of training. Arithmetic, random streams and weights during earlier GPU updates can differ. The probe stops at the local logits before optimizer-wide clipping, parameter sharing across decisions and AdamW can combine or rescale the signals.

## The comparison

Let *Gd* be the sum of rewards on **all following packets** through packet 63 minus their realized fees when the initial depth is *d*. The reward on the selected packet is identical across depths. Let *c* be 0.01 times that life's price. For a paid comparison use *Ud = Gd − cd*. For the second comparison remove only the initial fee and use *Ud = Gd*. Earlier packets are fixed. The expected change relative to stopping is

    p (U1 − U0) + pq (U2 − U1).

Its derivatives with respect to the first and second logits are

    p (1 − p) [(U1 − U0) + q (U2 − U1)]
    pq (1 − q) (U2 − U1).

These are exact conditional derivatives in real arithmetic for the measured outcomes, holding the rest of the policy and the future random tape fixed. They average over the current draw only. The computed values retain floating-point error and uncertainty about other future disturbances. Multiply the loss gradients from training by −48 × 64 to put them in the same units of summed reward gained per unit increase in a logit. Removing the initial fee adds back *c p(1 − p)(1 + q)* and *c pq(1 − q)* to the corresponding training gradients. Later charges remain in both comparisons. At packet 63 the remaining value must be exactly zero and the paid gradient must contain only the known fee.

Exclude those terminal checks from the main comparison. Within each training block compare signs **weighted by the absolute conditional derivative**. Each local choice is weighted by its sensitivity to a logit change, including the chance of reaching it. An estimated zero receives half credit. A zero reference has no weight. Compare with always suggesting a smaller continuation logit. Also report cosine similarity and the ratio of the estimate's length to the reference length. Compute each measure within each training block before averaging, with descriptive paired 95% bootstrap intervals over the twelve blocks. Report undefined directions separately.

The decision check measures the effect of this single request on total net reward relative to assigning zero calls or reassigning the depth probabilities across the eight same-age lives in its layout and block. The latter preserves expected initial calls. Its charge can differ because prices vary. The best realized outcome among the three uses hindsight. It includes information about future luck unavailable to the network. These are local changes on practice histories. They do not measure performance when the schedule changes throughout a visit.

If disagreement persists after averaging over depths and removing the local fee, test learning the request directly from these finite differences, with equal-practice and reassigned controls. If the directions already agree well, investigate what information the extra writes preserve and which practice worlds call for it. Changing the gradient would still have to improve steering with the same observations and generalize to unfamiliar bodies.

## Reproduce

Use the training interpreter from the [environment guide](reproduce.md). Use one CPU thread per process. Add `--fits 1240` for one block. The portable archives under `depth-audit/` include the checkpoint digest. Replay repeats the simulations and gradients and checks every saved array.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
"$gpu" -u -m lab.continual.loop.depth_audit --evaluate --resume --jobs 2
"$gpu" -u -m lab.continual.loop.depth_audit --replay --jobs 2
```

[Results](depth-audit.md) · [Implementation](../../lab/continual/loop/depth_audit.py) · [Whole-visit test](private-timing-design.md)
