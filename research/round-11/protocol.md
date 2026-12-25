# Round 11 · Can the network propose its own motor commands?

22 December 2026. Recorded after the sampler diagnostic and during development of the three pilot families, before their evaluation on the 210000 series of starts. The pilot and confirmation use different frozen predictors, simulators and starts. All tests are in simulation.

## Decision to test

The [Round 10 ranker](../round-10/README.md) can only score what it is offered. Test the selection mechanism separately from the content of its menu. Freeze the same world model, short-term correction and learned per-command ranking weights within each fit. Do not select a generator based on seeing the main test bodies. Each generator must work across anonymous motors without a body identifier, goal labels, delay, change type, simulator state, future measurement or access to rejected commands' outcomes. It can reuse at most sixteen completed commands and their existing eight-field feedback records. The learned generator shares parameters across motor axes. Evaluation never trains new weights during a visit.

## Preliminary measurement

Use Rank fits 1000–1011 with one start each (200000–200011), eleven bodies, 0 or 40 ms motor delay and the eight Round 10 decision checkpoints. On each common state, retain the exact 19 or 21 commands, then add 10 and 54 more symmetric pairs from the same radius-square law. Score both nested supersets with the same Rank weights, recomputing centering for each menu. Fork the simulator and apply each command twice. Report the lift in the best available return separately from the return of the command Rank selected. This is a finite reference search. The best found command need not be globally optimal. These wider menus are diagnostic and exceed the deployment budget.

## Main comparison

Use one candidate per family. Select each on the true mean reward of the deployed winner on 4,096 held-out generated development decisions under fit 1000. List the chosen names in [nominations](nominations.md) before running them on the new starts.

1. **Direct.** Generate new continuous commands from completed history and private noise with no probe scores.
2. **Refinement.** Use numerical search informed by the current world model's forecasts on nine probes.
3. **Hybrid.** Learn the update from the probe commands, their forecasts and the completed record. Train it with outcomes measured on wider menus.

The original sampler offers zero plus nine or ten symmetric pairs at alternating decisions. All primary interventions retain zero and the first four pairs as nine common probes. Replace the remaining ten or twelve candidates. Reuse the forecasts of the first nine when ranking all candidates together. Include a control replacing the same positions with independent uniform draws. Also try the direct candidate without any external directions, retaining just zero and 18 or 20 generated commands. This last version tests how much the probes support the direct policy. Report other interventions as diagnostic.

Every method receives 5,000 two-step command evaluations over 250 decisions and 20 simulated seconds. Direct generation can be evaluated in one batch. Refinement and hybrid use two batches, so equal numbers of command forecasts do not guarantee equal wall time. Compare actual CPU times and a split random baseline. Additional wider searches must stay clearly labeled. For every diagnostic based on a single choice, hold the command for 160 ms in private simulator copies. For whole visits each model replans every 80 ms using only its own observations.

## Data and tests

The frozen Rank pairs are the [twelve second-group networks](../round-10/replication.md) 1020–1031. Those backbones have already been studied. The proposal fits and starts are new. No pilot weights enter the main experiment. Each training seed receives the same 32,768 generated states for both learned candidates, 65 alternatives per state and eight passes with a batch size of 256. Training uses the four standard mechanisms and four layouts with one to three motors. Use a random mixture of visitors and both ordinary and perturbed feedback. The physical label averages both four-tick intervals, even when the report is corrupt. Keep native test bodies and the cable simulator out of this training data.

Run the existing 20-second protocol with eight consecutive starts per fit beginning at 210000. The seven main bodies, four transfer bodies, four delay conditions, moving goals, reversals, ring feedback, motor flips and ordinary failures remain separate. Use the same starts for fixed-history comparisons under the original Rank driver. A second study tests different motor counts and report reliability on withheld cable mechanics. Treat those outcomes as diagnostics.

Primary endpoint for each candidate is mean reward over the seven main bodies at 0 and 40 ms, weighting both timings equally. Compare each against Rank with the current sampler. The 12 paired training blocks are independent units, with starts, bodies and repeated decisions kept together. Require a positive mean, positive lower end of a paired 95% bootstrap interval (20,000 draws, seed 11009), at least ten paired improvements and a one-sided exact sign test below 0.05 after Holm adjustment across the three families. Drop ties only from the sign test. Separately show differences from uniform replacement. A better alternative set alone cannot establish better control.

Retain the [prior driving criteria](../round-10/driving.md) for a recommendation. Require improved means with at least ten wins at each main timing, no increase in ordinary crashes or falls on each counted mechanism and no consistent losses on protected outcomes. Also require an independent comparison with the actual installed default before changing it. Keep Fit 460 installed unless all requirements are met. Do not make a new promotion claim from a diagnostic or a single lucky checkpoint.
