# Round 10 in Live 3D

Each link runs the actual controller and an independent comparison in the simulator. The colored body follows the selected model. The ghost follows its comparison with identical starting conditions and command menus. The eight primary presets use the first scheduled fit **1000** and start **170000**. Two more presets use the first independent repeat, fit **1020** and start **180000**. One run can show how a decision changes. Use the [study protocol](protocol.md) and [confirmation plan](confirmation.md) for the broader comparison. The default live model is unchanged.

## Watch the effect of training with noisy feedback

Rank and Noisy share one predictor and use the same command ranking algorithm. During post-training, Noisy received reward reports with extra errors that could persist across commands. The simulator still measured the true consequences of each alternative. **Both live controllers receive ordinary simulator feedback.** The viewer adds no artificial reporting errors. The [repeat plan](replication-plan.md) describes the training comparison.

- [Rank vs Noisy on cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r10-rank&reference=r10-noisy&seed=180000&stop=1) starts with Rank in color. They make different choices but both poles fall ten times in 20 seconds.
- [Noisy vs Rank on the delayed rover](http://127.0.0.1:8770/live.html?body=rover&model=r10-noisy&reference=r10-rank&seed=180000&delay=40&stop=1) puts Noisy in color. Both motors receive commands 40 ms late. Both rovers start poorly, then the one driven by Noisy earns higher reward in the second half.

## Try a control

- [Original vs prior on the reaching arm](http://127.0.0.1:8770/live.html?body=arm&model=r10-original&reference=r10-prior&seed=170000&stop=1) always applies the ordinary reward correction. It combines estimates from up to eight and sixteen outcomes using the last two prediction errors.
- [Prior vs original on connected tanks](http://127.0.0.1:8770/live.html?body=tanks&model=r10-prior&reference=r10-original&seed=170000&stop=1) always uses the initial reward estimate. Motion history still changes with experience. Watch the second half after the target changes.

## Compare the three main experiments with Original

- [Switch by value on the rover](http://127.0.0.1:8770/live.html?body=rover&model=r10-switch-value&reference=r10-original&seed=170000&stop=1) uses the [expected gain](switch.md) to choose between the two sets of forecasts.
- [Sequence by value on the delayed tracker](http://127.0.0.1:8770/live.html?body=tracker&model=r10-sequence-value&reference=r10-original&seed=170000&delay=40&stop=1) reads [up to sixteen completed outcomes](sequence.md) in order. It learns one blend to use across the whole menu.
- [Relative ranking on cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r10-relative-regret&reference=r10-original&seed=170000&stop=1) learns to [rank commands](relative.md) by blending their centered forecasts separately. Larger mistakes count more during training.

## Explore three follow-ups

Each uses Original as its comparison. These links let you inspect a later hypothesis and do not establish which model generalizes.

- [Sequence by margin on the telescoping arm](http://127.0.0.1:8770/live.html?body=polar&model=r10-sequence-margin&reference=r10-original&seed=170000&stop=1) changes the training objective to penalize blends that lead to costly choices.
- [Relative direction on the delayed reaching arm](http://127.0.0.1:8770/live.html?body=arm&model=r10-relative-direction&reference=r10-original&seed=170000&delay=40&stop=1) adds a learned adjustment along the difference between the two centered forecasts.
- [Switch by wins on the delayed rover](http://127.0.0.1:8770/live.html?body=rover&model=r10-switch-win&reference=r10-original&seed=170000&delay=40&stop=1) learns how often switching helps, ignoring the size of the gain.

## Read the inspector

Both copies make 250 decisions over 20 simulated seconds. Every 80 ms they rank 19 or 21 commands, alternating to give 5,000 proposals. Command magnitudes use the same squared-radius sampling as evaluation. Delayed presets deliver commands 40 ms late. Only the chosen command is issued, and the next decision starts from the measured observations and reward. The weights stay fixed. Restarting clears the memory.

- **Measured reward** comes from that body’s simulator run. The two traces can diverge after different actions.
- **Predicted reward** is the selected command’s first 80 ms forecast. For the controls, switch and sequence rules, the command bars and the audit table show the mean forecast over two consecutive 80 ms intervals holding that command. The displayed correction weight applies to every option.
- **Rank score** appears for the two relative rules and for Rank and Noisy. Higher ranks win within that menu. Their values depend on the other commands and have no absolute reward interpretation. The correction weight refers to the chosen command, before any extra rank adjustment. **Base forecast** is the ordinary corrected first-step estimate for that command.
- **Check other commands** measures two intervals on independent copies of the pre-decision simulator. The measurements never enter the learner. The second interval holds each alternative fixed, while the actual run plans again.

## What these ten runs show

These are mean rewards over the single 20-second runs above. The last column counts decisions where the two bodies received different command vectors. Once the trajectories split, the controllers can see different states. Use the fixed-history comparison for evidence that one decision rule is better.

| Quick trial | Model | Comparison | Different commands out of 250 |
| --- | ---: | ---: | ---: |
| Original · arm | 0.295697 | 0.038814 | 222 |
| Prior · tanks | 0.725448 | 0.695014 | 193 |
| Switch by value · rover | 0.598361 | 0.651790 | 209 |
| Sequence by value · delayed tracker | 0.698379 | 0.698379 | 0 |
| Relative ranking · cart and pole | 0.102239 | 0.219031 | 175 |
| Sequence by margin · telescoping arm | 0.790766 | 0.770928 | 193 |
| Relative direction · delayed arm | 0.250636 | 0.199838 | 219 |
| Switch by wins · delayed rover | 0.400359 | 0.446601 | 212 |
| Rank vs Noisy · cart and pole | -0.052558 | -0.057820 | 174 |
| Noisy vs Rank · delayed rover | 0.174300 | -0.286611 | 221 |

On the delayed tracker, Sequence by value chose exactly the same 250 commands as Original. The two bodies overlap throughout the run. The separate traces confirm both controllers were active.

## Installed weights and verification

The eight primary controllers share one 4,073-parameter predictor. Rank and Noisy share a second predictor of the same size, trained independently. The total learned counts exclude stored normalization constants.

| Selection | Extra parameters | Total |
| --- | ---: | ---: |
| Original, Prior | 0 | 4,073 |
| Switch by value, Switch by wins | 1,205 | 5,278 |
| Sequence by value, Sequence by margin | 493 | 4,566 |
| Relative ranking, Rank, Noisy | 801 | 4,874 |
| Relative direction | 817 | 4,890 |

The [loader](../../lab/continual/trust/live_files.py) pins the SHA-256 digest of every file in [live/](live/). The ten files total 149,068 bytes. Both controls use the same base. Each learned rule requires the predictor from its own training run plus its rule file. The viewer can load them all without the training cache or a GPU. A missing file removes the affected options. A modified file fails validation.

The [in-memory replay test](../../lab/tests/test_live_trust.py) gave a separate copy of the study controller the same starting body and proposal stream as each side of each link. All 5,000 issued commands, rewards and 20,000 physical poses matched exactly. All eight learned rules and Original produced identical scores. Prior evaluates both steps together in the viewer and separately in the study. Its largest observed absolute score difference was 1.28 × 10⁻¹⁵, with no changed choices. The interface tests use the actual page handlers with a simulated connection and renderer.

Run these commands from the repository root to verify the installed files and exercise the live controllers and interface in memory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m lab.continual.trust.live_files
.venv/bin/python -m unittest lab.tests.test_live_trust
node --test --test-concurrency=1 lab/tests/test_live_research.mjs lab/tests/test_live_timing.mjs
```

To compare both sides of every preset with `data/visits.json.gz` and `data/repeat-visits.json.gz`, run `.venv/bin/python -m lab.continual.trust.live_files --visits`. It checks the identities of the fitted weights and the recipe, then compares counts, crashes and the early, late and full reward means with the matching archived visits.

To reinstall the exact same files after reproducing both fits, run `.venv/bin/python -m lab.continual.trust.live_files --copy lab/.cache/r10`. The loader checks all ten inputs before replacing any installed file.
