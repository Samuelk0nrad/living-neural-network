# Does a larger proposal model or more search experience help?

## Design before scoring

22 December 2026. This is a separate diagnostic of [Utility](hybrid.md) on generated worlds. Freeze the same four archived Rank predictors, development states and simulator intervention protocol used in the follow-up pilots (1001–1004). The pilot selected Utility on a separate fit, 1000. These four development sets have already been analyzed. Do not select or replace a primary model from them.

Train a factorial comparison of two widths (24 and 72), two nested data sizes (8,192 and 32,768 histories) and two optimizer budgets (256 and 1,024 updates). Eight passes on each data size compares adding new histories and extra training together. Matching optimizer updates across data sizes holds the number of examples processed constant. Matching both data and updates across widths tests capacity. A larger width also requires more arithmetic per update. All variants ask the frozen model for the same number of predictions in a decision.

Each training history has 65 alternative commands measured in simulator copies over 160 ms. Use the same nested training histories as the [direct scale study](direct-scale.md). Select 32 of 128 entire pairs of simulator visits per family and wiring layout, without replacement. Keep both visits and all eight checkpoints of each selected pair. Both sizes therefore retain the full mix of four layouts and four physics families. The 8,192 rows here are a subset of a different generation stream from the original hybrid pilot.

Use identical batches, noise and optimizer settings within each matched budget, with 256 histories per update. Width 24 has 1,969 trainable scalars. Width 72 has 9,361. Both have 80 frozen normalization values. Init seeds are shared, though array shape changes the random draws. No change to source predictors or post-training loss. Evaluate true selected reward, best available reward, and cost left on that menu. Use development states from Rank's own trajectories. These measurements do not establish closed-loop control quality.

Report each of the four paired differences and the average. Keep all eight variants and all ties. Compare widths at each size and step budget, compare data at each width with and without matching updates, and compare step budgets with size and width held fixed. No significance tests. Four seed blocks are too few for a strong conclusion on general scaling.

## Measured effects

Rank with its existing sampler scored 0.275407 selected and 0.296721 best available. Gain is selected reward minus this baseline. Missed is best available minus selected within each model’s own menu. Times are median seconds per fit under concurrent load. Peak MiB is the largest allocated GPU memory across the four runs. Neither includes generating the training data or evaluating the controllers.

| Width | States | Updates | Passes | Selected | Gain | Best | Missed | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 8,192 | 256 | 8 | 0.279972 | +0.004565 | 0.304126 | 0.024154 | 1.04 | 37.4 |
| 24 | 8,192 | 1,024 | 32 | 0.279631 | +0.004224 | 0.303391 | 0.023760 | 2.93 | 37.4 |
| 24 | 32,768 | 256 | 2 | 0.280012 | +0.004606 | 0.304403 | 0.024391 | 0.82 | 67.8 |
| 24 | 32,768 | 1,024 | 8 | 0.280298 | +0.004891 | 0.305062 | 0.024764 | 3.10 | 67.8 |
| 72 | 8,192 | 256 | 8 | 0.279843 | +0.004436 | 0.303818 | 0.023975 | 0.82 | 38.0 |
| 72 | 8,192 | 1,024 | 32 | 0.279683 | +0.004276 | 0.302642 | 0.022959 | 3.49 | 38.0 |
| 72 | 32,768 | 256 | 2 | 0.279958 | +0.004551 | 0.305281 | 0.025323 | 0.91 | 68.5 |
| 72 | 32,768 | 1,024 | 8 | 0.280016 | +0.004609 | 0.305199 | 0.025182 | 3.07 | 68.5 |

### Paired changes

Every column for a seed is the selected reward difference on the same 4,096 states. Positive means that increasing the named quantity improved the score. Wins count positive seed differences. The last column reports the mean change in the best available return on the menu.

| Change | 1001 | 1002 | 1003 | 1004 | Mean | Wins | Best change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| More data at width 24, 8 passes | +0.000591 | +0.000271 | +0.000356 | +0.000087 | +0.000326 | 4 | +0.000935 |
| More data at width 72, 8 passes | +0.000284 | +0.000287 | +0.000047 | +0.000075 | +0.000173 | 4 | +0.001381 |
| More data at width 24, 256 updates | +0.000115 | -0.000469 | +0.000285 | +0.000231 | +0.000040 | 3 | +0.000277 |
| More data at width 24, 1,024 updates | +0.000833 | +0.000494 | +0.000898 | +0.000444 | +0.000667 | 4 | +0.001670 |
| More data at width 72, 256 updates | +0.000062 | +0.000386 | +0.000064 | -0.000052 | +0.000115 | 3 | +0.001463 |
| More data at width 72, 1,024 updates | +0.000748 | +0.000019 | +0.000331 | +0.000234 | +0.000333 | 4 | +0.002556 |
| Wider at 8,192 states, 256 updates | +0.000141 | -0.000487 | +0.000035 | -0.000206 | -0.000129 | 2 | -0.000308 |
| Wider at 8,192 states, 1,024 updates | -0.000081 | +0.000005 | +0.000294 | -0.000008 | +0.000052 | 2 | -0.000749 |
| Wider at 32,768 states, 256 updates | +0.000088 | +0.000369 | -0.000186 | -0.000489 | -0.000055 | 2 | +0.000878 |
| Wider at 32,768 states, 1,024 updates | -0.000166 | -0.000470 | -0.000273 | -0.000218 | -0.000282 | 0 | +0.000137 |
| More updates at width 24, 8,192 states | -0.000242 | -0.000223 | -0.000542 | -0.000357 | -0.000341 | 0 | -0.000735 |
| More updates at width 24, 32,768 states | +0.000476 | +0.000740 | +0.000071 | -0.000145 | +0.000286 | 3 | +0.000659 |
| More updates at width 72, 8,192 states | -0.000464 | +0.000269 | -0.000283 | -0.000159 | -0.000159 | 1 | -0.001176 |
| More updates at width 72, 32,768 states | +0.000222 | -0.000099 | -0.000017 | +0.000127 | +0.000058 | 2 | -0.000083 |

### What the comparison can establish

At eight passes, increasing the data from 8,192 to 32,768 histories helped both widths on all four fits. At 1,024 matched updates the gains were larger, again on all four fits. At 256 matched updates the gains were smaller and less consistent. Training four times longer on the smaller sample hurt width 24 every time. That pattern is consistent with overfitting, though this comparison alone cannot establish the cause.

The highest average selected reward came from the main study's recipe with 24 units per hidden layer, 32,768 histories and 1,024 updates. At this budget, increasing width reduced selected reward on all four fits despite raising the average best available return slightly. A better option on the menu helps only if the scorer can identify it. Four generated-world fits and a fixed training recipe cannot determine scaling behavior on other bodies or at much larger budgets.

### Cost and replay

Feature preparation and score approximation ran once per data size per seed, taking a median of 0.066 s for the small set and 0.286 s for the full set. The table above includes optimization, transfer to GPU and saving weights back to CPU memory. Actual time depends on machine load. The [archive](data/hybrid-scale.npz) contains all 32 learned parameter sets, their fingerprints, the source and nested subset identities, batch and noise digests, fit costs and every selected and best return. Row zero of the method axis is the unchanged Rank baseline. The remaining rows follow the stored width, size and update triples.

The [reader](../../lab/continual/proposals/hybrid_scale.py) regenerates the data-selection indices and batch schedule, checks frozen and learned model identities, compares the baseline against the [pilot](hybrid.md) and recomputes these tables without a GPU or training cache. The [tests](../../lab/tests/test_proposals_hybrid_scale.py) also compare the [direct study's archive](data/direct-scale.npz) to confirm matching source data, selected rows, batches, noise and baseline outcomes.

Numerical replay digest `db6ec72336948ea4399af95013a91d7fd4bc0723d3240949cf44ea62aee13d4c`.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m lab.continual.proposals.hybrid_scale --check
.venv/bin/python -W error -m unittest lab.tests.test_proposals_hybrid_scale
```

To rerun on the same GPU stack, use the commands below. The comparison excludes elapsed time and memory. To publish a replacement archive after inspection, use `--run` in place of `--compare`, then use `--publish` to rebuild these tables.

```sh
gpu=lab/.cache/r7/env/bin/python
r=lab.continual.proposals
"$gpu" -W error -m "$r.dataset" --inits {1001..1004} --splits train --resume
"$gpu" -W error -m "$r.hybrid_scale" --compare
```
