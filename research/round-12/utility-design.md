# Independent test of learning from changing goals

We fixed the design after the [preference pilots](preference-design.md) and before starting any of the new training runs. An earlier finding was that pretraining and more frequent observations improved average control while leaving a substantial deficit after a hidden goal switch. The hypothesis is that reaching the center of the visible offsets was too often a shortcut to reward. We change the distribution of goals in the training worlds. No change detector, new policy, stimulus identifier, instruction token, reward rule at deployment or extra memory is introduced.

## Independent training blocks

Train twelve new networks from scratch with seeds 201260–201271. Each uses 2,048 physics updates, 6,144 goal updates and 3,072 online practice updates, the same recipe as the physics-first online study. This is the **parent**. Reuse its weights as the common starting point for four matched continuations. Each continuation gets 3,072 new goal updates on 64 lives of 80 physical events. Keep the stream identical within a block and independent across blocks. Use a fresh optimizer, learning rate 0.0004, the [preference protocol](preference-design.md) and the original online loss. All weights remain trainable.

| Name | Fraction of lives with an unobserved offset | Offset changes within a life |
| --- | --- | --- |
| Visible | 0% | Never |
| Fixed | 60% | Never |
| Changing | 60% | Once, at a random time |
| Mixed | 20% | Once, at a random time |

The mixed treatment uses a subset of the same eligibility draws as the changing treatment. This tests whether reducing exposure recovers ordinary performance. Each fraction is a probability. It need not hold exactly in every minibatch. Give all five policies the same live clock of one update per 40 ms. Compare with the twelve corresponding existing Rank fits, 1020–1031, at their original 80 ms. Neither Rank nor the simulator's hidden preference reaches the model.

## Measurements and criteria

Use eight new physical starts per block, beginning at 460000 + 8 × block. Match initial conditions and wires across methods. Match motor noise within the shared models. Rank has its own proposal draws. On each start repeat the four-family reversal at ten seconds, with a second visit continuing to report reward under the old goal. Score actual reward under the current goal on both. Verify the matching prefix in memory and retain mean rewards before reversal, for the first two seconds and for the full ten after it. Use the same starts on all eleven physical bodies at 0 and 40 ms delay and on the complete historical group of protected outcomes. Verify the scores before changing motor lag or direction and the ordinary no-switch scores against the unmodified trajectory.

For transfer, run an independent continuous redraw on each of 32 new cables for every start, beginning at 461000. Use the same feedback intervention and a previously held-out mechanical family with five sensors and three motors. Report the full-rate controllers on this test. Only use the matching Rank comparator on the four-family test and ordinary bodies. Keep native averages, failures and the ability to adapt to a hidden change separate.

The planned family consists of six comparisons. Measure **ten seconds of reward after reversal** for Changing versus Visible, Changing versus Fixed, Changing versus Rank, and Mixed versus Visible. Also measure the benefit of truthful over stale feedback after reversal for Changing versus Visible and ten seconds of reward after the independent cable redraw for Changing versus Visible. Higher is better. Use one paired mean difference per independent training block. Apply the same 20,000-resample interval, ten-win minimum, positive lower limit and Holm-adjusted sign test below 0.05 as the [primary experiment](confirmation.md). This family is separate from previous comparisons. The design is a local record. We selected it in response to a development result.

Report all differences in ordinary control and counts of failures. In particular compare every continuation with its parent and compare Changing and Mixed with Visible. The earlier recommendation criteria apply to every candidate, including the 21 protected outcomes and a separate comparison on the exact deployment files. The goal experiment alone cannot replace a live default. No result from this experiment will retroactively change the earlier tests.

### Preflight correction

An independent reviewer found that our first choice of seed 1260 for the new parent would reuse the random stream numbered 1460 from the X and Y pilots. Their layouts and objectives differ, so a common seed would not imply identical trajectories. Before any new training or simulator measurement, we moved the whole group to unused seed ranges. Initialization and initial goal practice use 201260–201271, physics uses those numbers plus 10,000,000, online practice uses 201460–201471 and all four continuations use 201750–201761. No comparison, endpoint or eligibility changed.

## Retrospective check against the older recommendation rule

Added on 23 December after seeing the results. Apply the [historical ordinary-control comparison](confirmation.md) to all five learned policies versus Rank. Use the same twelve blocks and both motor lags. Adjust the five paired sign tests together, including the parent even though it received fewer training updates. Retain the protected outcomes as separate vetoes. Check the [installed files](installed.md) separately against both references. The dashboard shows these three checks side by side. The six planned tests on hidden preferences above keep their own correction. This summary adds no fresh evidence, makes no selection within a training run and never changes the default.
