# Should copying every sensor change the command?

**A known digital copy adds no evidence.** Repeat every sensor column
`k` times throughout the recorded history and current observation, including
the original noise. Keep motors, reward, masks, timing and proposed actions
fixed. The original observation is recoverable by discarding copies. The
optimal action set is unchanged if copy count conveys nothing about the
world. A consistent tie rule should give the same command.

The [training layouts](../../lab/continual/data.py) have 1, 2, 4 or 6
sensors. The [quad](../../lab/worlds/quad.py) has 38, including 26 lidar
directions. Those directions can reveal different obstacles. Exact copying
isolates the effect of sensor count under a fixed distribution of readings.

## Where the symmetry breaks

1. [PortPredictor](../../lab/continual/ports.py) averages sensor states
   and pools motors separately. [Retrieval](../../lab/continual/attention/retrieval.py)
   takes keys and queries from motors and combines each sensor's values
   across time. Thus each predicted movement repeats, including on the
   second imagined step. [Centering](../../lab/continual/balanced.py) the
   motion-based gain logits subtracts the same mean after replication.
2. Let `φᵢ = gainᵢ × tanh(slope × xᵢ + bias)` have width F. The
   [prior](../../lab/continual/context.py) uses `tanh(b + w·Σφᵢ/√S)` for S
   sensors. Replication multiplies the term **before adding b** by `√k`.
   A single uncorrected step preserves ordering in exact arithmetic.
   [Summing two steps](../../lab/continual/value.py) can reverse it. With
   zero intercept and no correction, logits (2, 0) beat (0.45, 0.45)
   by 0.964 to 0.844 after tanh. Four copies give 0.999 versus 1.433.
   This is an algebraic example.
3. Ridge uses `flat(φ)/√(SF)`. Each block repeats k times at `1/√k`
   amplitude. All history and query inner products, intercept contribution
   and ridge penalty survive. But the right side contains **reward minus
   prior**, which can change. [Full slope](../../lab/continual/context_learning.py)
   scales the feature correction by `clip(1 − P·R/(P·P + 0.001), 0, 1)`
   for centered prior P and measured rewards R on two or more real rows.
   Its common offset alone cannot reorder commands.
   [Adaptive 8/16](../../lab/continual/adaptive_reward.py) can then change
   its mixing weight on the latest two measured outcomes. An invariant
   prior makes both fits, the mix and final scores invariant in exact arithmetic.

## Which normalization to test

For `Σφᵢ/S^p`, replication multiplies the pooled vector by `k^(1−p)`.
Learning p can soften the effect. Only p = 1 guarantees invariance across
inputs. The current p = ½ preserves variance for independent centered
terms of equal variance. With common pairwise correlation ρ, its variance
is instead `σ²[1+(S−1)ρ]`. A mean can dilute a few useful wires among
many distractors. Copying just one wire changes its share even under a mean.

[Xu et al., §5.3](https://arxiv.org/pdf/1810.00826#page=7) show how means
lose absolute multiplicity. [Corso et al., §2.2](https://arxiv.org/pdf/2004.05718#page=4)
deliberately restore size information for graph tasks. A different learned
power, the [generalized mean, Eq. 3](https://arxiv.org/pdf/1711.02512#page=4),
takes powers **inside** a normalized mean and is replication invariant
where defined. Its nonnegative image activations differ from our signed
features. [Soelch et al., Table 2](https://arxiv.org/pdf/1903.07348#page=9)
found that the best model on 1,000-point clouds lost its lead at 100
points. This tests resampling, a different intervention from copying.
None of these studies establishes a control improvement here.

Independent measurements can justify a different decision. With prior
odds 1:3, a positive reading with likelihood ratio 2 gives odds 2:3.
Digitally copying it leaves 2:3. Two conditionally independent positive
readings give 4:3 and reverse the equal-cost decision. Anonymous values
alone need not identify which experiment produced them.

## Test before retraining

Replay identical prefixes at 1×, 2× and 4×, including cold starts and full
18-outcome histories. Check movement, gains and ridge inner products first.
Log prior changes, correction, mixing weight, two-step scores, winning
margin and command flips. Use a consistent permutation as a numerical
control. Replace `Σφᵢ/√S` with `Σφᵢ/S` in **both** history and query.
Keep ridge normalization intact. Separate near ties and nearly identical
adaptive fits, where rounding can be amplified. Persistent score changes
would falsify the proposed isolation.

Then train the square-root, mean and learned-exponent alternatives on
matched examples. Test untouched layouts, partial redundancy and independent
noise separately. Compare actual paired reward, failures and command regret.
Invariance alone cannot show better transfer.
