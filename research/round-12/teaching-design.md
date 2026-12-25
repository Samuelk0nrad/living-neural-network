# Can later steering teach the network which predictions matter?

Recorded on 23 December before fitting this exploratory study. We had seen the development screen, the first independent action block, half of the duration runs and most width and retention results. This is a separate comparison. It cannot change any earlier endpoint, nomination or default controller. The [research note](research.md) explains the distinction between discovering a prediction, adjusting its training weight and matching policy gradients.

## Question

A [local measurement](interference.md) found that improving action-gap forecasts on fresh data often had little immediate effect on control. Can the next batch’s realized return teach us how much to emphasize each kind of prediction? We implement a short differentiable training loop. It retains the full 101,640-parameter recurrent model. Three numbers in the training optimizer are discarded after the experiment. No extra learned module or rule chooses a movement.

## One step of credit

For each of the twelve frozen physics-first online parents 1240–1251, use 256 further CPU training updates. Generate 24 new lives of 64 events per update. Each event spans 40 ms. Use ordinary variety 4, the eight-entry layout order and action targets of [Amplified](effect-design.md). The simulator draws, clock, initial weights, price tape, command samples, number of updates and optimizer schedule agree across methods. Starting from the second batch, different controls can lead the same bodies to different states. Generate CPU worlds with seed 880000 + 256 × block + zero-based step. Block numbers start at zero.

* As in [the earlier gradient audit](interference.md), measure the bounded motor descent gradient, the motion prediction gradient, the gradient for the gap between commands, and the total prediction gradient before amplification. The remainder is total minus motion minus the explicit gap. The squared error on absolute levels still contains information about differences between commands. These are three terms in an objective, not three independent abilities.
* Three training logits start at zero. Multiply their softmax probabilities by three to obtain the applied weights for motion, **64 times** the explicit gap, and the remainder. Add 0.065 times this weighted sum to the bounded motor gradient. Unit weights give the original amplified objective with a factor of 64 on the explicit gap. A constant sum fixes the sum of multipliers, not gradient length.
* Clip the full gradient norm at 0.5. Take a differentiable AdamW step with the existing learning rate 0.0004 multiplied by 0.55 + 0.45 cos(π × step / 256). Use the usual 0.9 and 0.999 moment factors, 10⁻⁸ denominator offset and 0.01 weight decay. The scalar implementation flattens all tensors. It checks zero coordinates explicitly.
* At the next update, measure the negative of actual mean reward in the newly drawn worlds. Differentiate this loss through the preceding optimizer step with respect to the three logits used in it. Use the actual unbounded derivative of return here. Treat older histories, moment inputs, and the previous batch's component gradients as fixed. This is a partial derivative through one update. It omits longer effects. Take a scalar Adam update of the logits with learning rate 0.03 and no weight decay. The next batch is used normally for training in **every** arm. There are 255 such observations. Weights used at update 256 cannot receive later credit in this study.

Only the generated training batches teach these numbers. No score or state from the independent evaluation bodies, test starts or extra physical simulator enters the optimizer.

## Controls and outcomes

| Method | Applied weights |
| --- | --- |
| Parent | No further training |
| Motor | Return gradient alone |
| Equal | 1, 1, 1 at every update |
| Learned | Adjust the three weights after observing the next batch |
| Mean | First update neutral. Use the Learned schedule's mean over the remaining 255 updates for every remaining update |
| Shuffled | Keep the neutral first update. Randomly permute the remaining Learned weights within each layout slot using seed 883100 + block |

The last two controls use a completed training schedule and therefore know something about future training data. They are retrospective tools. The permutation preserves which layout slot sees each triple, but changes the stage of learning and the learning rate at which it is used. Mean distinguishes a useful static emphasis from a dependence on timing. Motor still generates the prediction questions in this diagnostic so it has no extra command draws or loss evaluations available to spend elsewhere.

Use eight fresh physical starts per block at 890000 + 8 × block through 890007 + 8 × block. Evaluate all six files at full rate on seven primary and four additional bodies, both motor delays and 20-second lives. The primary comparison is actual seven-body control by Learned against Equal, Motor, Mean and Shuffled, keeping all four contrasts. Report paired improvements and descriptive 95% resamples over twelve training blocks. Also report reward on the extra four bodies and compare [action order and direct choice](consequence-design.md), [self-estimation](assessment-design.md) and [the best pair](shortlist-design.md). All forecasts on the common histories use the original Parent’s actions and later behavior. Own histories use each controller's direct output. Short recency tests cannot establish lifelong learning.

The controller parameters continue to learn in this test. The three scalar preferences belong to training only. This experiment neither discovers a new prediction target nor asks the controller to select a planning strategy. It can fail because of the one-update horizon, noisy derivatives, a restricted set of predictions, training duration or limited transfer of generated worlds. We do not choose a checkpoint from the independent scores.

[Results](teaching.md) · [Study implementation](../../lab/continual/loop/teaching.py) · [Independent checks](review.md)
