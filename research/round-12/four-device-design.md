# Can the same controller hover and keep its other skills?

[Shared practice](local-teaching.md) · [Earlier accelerator check](l4-pilot.md) · [Training queues](../../lab/continual/loop/four_device/study_plan.py) · [Export](../../lab/continual/loop/four_device/export.py)

## Decision before the four-device run

One desktop pilot kept 66 of 96 generated flights airborne for 20 seconds using 12 readings. Only two met the continuous hold requirement. With 38 readings none stayed airborne. The same 48-packet practice loop with a constant teaching coefficient of one kept no 12-reading flights airborne for 20 seconds. An earlier 64-packet experiment that trained both widths cleared 11 and 10 of 96 at 20 seconds, respectively. Neither pilot earns a new controller designation. Those observations motivated the following comparisons.

The first three panels have identical learning rules and four predetermined rows. All start with a pretrained planar controller. Each has 3,072 optimizer updates with 16 lives per update. A gradient covers 48 packets or 1.92 seconds. Physical state, motor queues, recurrent memory and the previous packet can continue across up to four updates. A full flight visit lasts 7.68 seconds. Labels come from the simulated return of commands held for eight packets. We ask every two packets when the complete answer fits inside the update. A general method derives each label from the reward using one gradient and seven step sizes. Deployment has no search, copied state, teacher, body label or sensor mask.

- **launch** practises 12-reading 3D flight throughout.
- **pair** alternates complete 12- and 38-reading flights.
- **fast** alternates both flights with the planar drone, a three-motor arm and ordinary tasks. The flight questions receive teaching labels. The remaining bodies train by their own reward. Only the data and losses vary.
- **plain** uses reward, **label** adds a constant teaching loss, **fade** removes that loss linearly over 65% of the budget and **rattle** starts with half the teaching weight, removes it by 80% and fades a command perturbation of scale 0.24 to zero by halfway. Both interventions apply only in practice. These arms cannot individually identify the effects of noise and taper. The later factorial comparisons include the missing noise-only control.

The primary outcome is stable seconds on the first flight after the first second, capped at 19. All four criteria must hold at each 20 ms sample. The distance is below 0.4 m, vertical error at most 0.2 m, speed at most 0.5 m/s and tilt at most 15 degrees. Flight ends on first contact. The strict hold requires all 950 eligible samples. Count a clear flight separately even if it drifts. Also report clear through five seconds, full-visit reward including relaunches, stable streak and performance by delay.

1. Does **launch/rattle** beat **launch/plain** on 12 readings?
2. Does **pair/rattle** beat **launch/rattle** on 38 readings? Report its change on 12 separately.
3. Does **fast/rattle** retain arm and planar control relative to **pair/rattle**? Measure the mean of the two family rewards, each reported separately. Report flight losses at each width and the comparison to the unmodified parent as well. A win over another impaired controller can leave substantial damage.

Use matched differences per parent fit. List all contributing fits, count positive differences and compute the mean and a 95% percentile bootstrap over complete pairs. These intervals describe variation between training runs conditional on the test worlds. The initial four fits are preliminary. Seek the same direction in the second block of four before describing a replicated effect. Report missing jobs and exceptions. Never count widths, delays, lives, repeated controls or correlated rows as independent trainings.

## Follow-up questions

The other comparisons are exploratory. They cover the teaching horizon and frequency, extra sensor training, memory across windows, a fixed versus a fading teacher, changing batch and update counts, broader practice, physics pretraining and the size of the original shared network. The **response** panel rehearses causal forecasts during control. The **prior** and **extra** panels add 1,024 and 2,048 physics updates on the same initial weights before the matched control phase. Compare real effects, mismatched effects, ordinary prediction and zero physics gradient. The arms with a disabled gradient still consume the same simulation budget. Report single-motor effect prediction and reward separately. A wider parent comes from a different earlier optimization and has its own matched narrower parent. Neither is the planar parent.

The [queue definitions](../../lab/continual/loop/four_device/study_plan.py) fix names, sizes, initializations, teacher exposure and order. The primary schedules use independently fitted parents 1241–1248 and new training seeds 5,810,000 through 5,817,000 in steps of 1,000. The separate joint control uses parents 1240–1243. Within a panel the four rows share exogenous draws. Changing visit length, training bodies or batch size also changes training draws. Evaluation uses the same 96 launches from seed 2,534,500 at both widths. The older five-family screen reuses its public starts for comparability. It tests control and forecasting on fresh examples of familiar families. Only a separate withheld family can establish unseen-body transfer.

## Which files get further tests?

Always score the three primary comparisons when weights exist. Record the entire panel before selecting candidates. For an additional development candidate, consider recipes completed on the first four training fits. Within each fit subtract its initial arm and planar mean rewards from its own, separately. Require a mean loss no greater than 0.05 on each family across those fits. Among survivors rank by the smaller of the two mean stable times, break ties by 38-reading clear rate, then by name. If none pass, report that and keep any high-performing flight file explicitly diagnostic. Confirmation uses additional training fits when available and new launches in the original simulator. This exercise cannot reopen the earlier blind evaluation or change the locked demonstration choice.

## Budget and integrity

One four-accelerator run has a four-hour external cap. Each device trains one panel at a time. A separate bounded CPU pool scores final weights. No new work starts after 3 h 35 min from the shell start. The hard internal stop is before 3 h 50 min. The complete ordered list contains up to 240 panels. Each optimizer step updates four independent rows in parallel. There are at most 974,848 of those steps across all queues. Eighty-four of the 960 row slots repeat nominal controls. Treat them as checks, with no extra replication credit. Later panels may never start. An individual failure is recorded and skipped. A repeated setup failure ends the run. There is no automatic replacement.

The 13,951,183-byte package has SHA-256 `9cc211055eb3f9426e56442b6f15f579a065eccf502be410140f82641ced9c3c`. Two independent exports matched byte for byte. An allowlist exports 24 public parent files and the necessary source from `04ed896`. The archive contains no credentials, repository history or sealed tasks. Training and scoring write separate atomic bundles. A restart validates the plan, original deadline, hashes and score lineage. CPU checks simulate a failed experiment, interrupted scoring, a stale result and a truncated archive. Reproduction requires the source checkout containing that commit.

```bash
python -B lab/continual/loop/four_device/export.py /tmp/round12-four
python -B lab/continual/loop/four_device/check_bundle.py /tmp/round12-four
```

The second command is a local CPU test with shortened runs. Neither command starts an external job.

## Import and analysis checks specified before reading the outcomes

[Archive reader](../../lab/continual/loop/four_archive.py) · [Main comparisons](../../lab/continual/loop/four_primary.py) · [Physics](../../lab/continual/loop/four_physics.py) · [Selection](../../lab/continual/loop/four_selection.py)

The reader rebuilds the exact plan from its source and 24 parent files. Its JSON has SHA-256 `f27d2cf529cede0e36e0a23bc0fa1196987b334c2d85d27e9ef11058ef7426f8`. Match parents by weight digest. For example, the joint assignments 1241–1244 start from joint files numbered 1240–1243. A filename match would pair them incorrectly. Each import checks both bundle inventories, treatment settings, final checkpoints, training and scoring lineage, simulated physical target counts and energies by family, no-action returns, and launch wiring. Physical target summaries are checks of agreement. They cannot reconstruct full target trajectories.

Keep the training receipts, transfer measurements and per-launch values with the decision. For repeated controls, compare parameters at import while all training files are present. The compact release keeps that comparison and the original digests. It omits unselected weight files, so validating it later does not repeat the parameter comparison itself.

The ranking above still uses the registered recipe names. A named repeat can win on the alphabetical tie break or if two nominally identical optimizations disagree. Show the first eligible recipe after excluding those repeat names as a sensitivity check. The first-block intervals for the selected recipe do not account for having chosen it from a large set. Also distinguish changing the physics budget from carrying on training after an earlier endpoint. Increasing the budget changes the entire learning-rate schedule.

```bash
python -m lab.continual.loop.four_archive --ingest /path/to/returned/run --parents /path/to/verified/parents --out /tmp/round12-four-results
python -m lab.continual.loop.four_archive --out /tmp/round12-four-results
```
