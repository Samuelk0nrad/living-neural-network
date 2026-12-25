# Can nine first guesses guide ten or twelve better ones?

[Implementation](../../lab/continual/proposals/refine.py) · [Tests](../../lab/tests/test_proposals_refine.py)

## Plan recorded before running the pilot

22 December 2026. **Question B.** Keep the pretrained predictor and Round 10 ranking rule frozen. Use nine initial predictions to decide *where else to look*. Compare with spending exactly the same number of command forecasts on the existing random sampler. No motor names, body classes, future observations, simulator calls or hidden rewards enter a proposal.

### What previous work suggests

- [Chua and colleagues, NeurIPS 2018, Appendix A.8](https://arxiv.org/pdf/1805.12114#page=16) compared cross-entropy search with random shooting at the same sample count. Their comparison used 2,500 samples and included planning with the true simulator. A single update from nine probes with learned forecasts is a substantially smaller test.
- [Williams and colleagues, information-theoretic MPC, Section III](https://arxiv.org/pdf/1707.02342#page=6) weight perturbations exponentially by predicted cost. This gives a continuous alternative to treating every elite equally. We use only this weighting idea. We do not implement path integrals, importance correction or optimized action sequences.
- [Pinneri and colleagues, CoRL 2020, Section 3 and Appendix E.2](https://arxiv.org/pdf/2008.06389#page=5) kept earlier good proposals and evaluated the mean of the final distribution as a candidate. We retain all nine probes, including their cached predictions. Their trajectory noise and warm starts across time are outside this test.
- [Boney and colleagues, NeurIPS 2019](https://papers.nips.cc/paper_files/paper/2019/hash/21fe5b8ba755eeaece7a450849876228-Abstract.html) describe how optimization can exploit a learned model's errors. This motivates checking what additional commands *actually* earned and what else the same search could have chosen. We add no regularizer or auxiliary network.

### Four proposed rules

The first nine commands are zero and four opposite pairs sampled by the existing squared-radius rule. Use their nine Rank scores. All variants allocate 10 or 12 further commands to reach the scheduled total of 19 or 21. Score every candidate once with the world model and reapply the frozen ranking rule to the entire set of cached forecasts. Recomputing Rank is necessary because it centers predictions across the current menu. This extra ranking pass and the second prediction batch have a runtime cost even when the number of predictions is matched.

1. **Elite** (`refine-elite`). Fit an independent mean and variance per motor among the three highest scoring probes, including all ties at the boundary. Include the mean in the second batch. Draw the rest from a uniform distribution with those moments and clip to the motor range. This is a one-step cross-entropy style update.
2. **Soft** (`refine-soft`). Same construction with a softmax over scores standardized within the nine probes. Use all nine in both moments. The common temperature is one standard deviation. The same small scale floor as Rank avoids dividing by zero on flat menus.
3. **Bounded** (`refine-bounded`). Use the Soft mean as direction d. Construct the extra opposite pairs x from the same random law as the first probes, then shift each coordinate to x + d(1 − x²)/2. This smooth map preserves the endpoints and its derivative 1 − dx is nonnegative on the unit box. Each coordinate can still span the full range.
4. **Slope** (`refine-slope`). Estimate a direction by fitting a linear response to the nine standardized scores with a ridge penalty equal to one tenth of the average squared probe length, floored at the same small scale. Apply tanh coordinate-wise, then the Bounded map. This tests whether accounting for correlations among probes helps. It uses no derivatives of the network.

The same calculation applies to every motor. All four updates are fixed search rules used as controls for learning. The 4,073 base weights and 801 ranking weights supply the predictions. No additional weights are fitted here.

### Readout

Use the shared generated development worlds and fit 1000 to select one refinement by **highest mean measured reward of the command actually selected by Rank**. Report all four, including regressions. Use the existing sampler as a matched reference. A better best-available command alone does not count as success. All selection results here are exploratory. Use independent fits and autonomous visits for the subsequent comparison.

Independently check the new commands on a separate development stream. Compare the chosen command with the best-ranked retained probe scored *within the same final menu*. Rank scores are relative and can shift across menus. A positive score margin can accompany a lower realized reward. Report how often the new command wins, true gain, true harm, change in the best available return and change in the reward actually earned against matched random completion. Keep the driver fixed when comparing alternatives and record both motor count and delay.

The separate audit will use stream 11161 on the four pilot checkpoints 1001–1004, following Rank with the usual sampler for 32 steps in each generated world. Repeat each search after permuting the nine probe scores within each decision, with the same prior command vectors and second-batch noise. This destroys the link between individual motor commands and predictions. It keeps the score distribution and the final ranker intact. Compare each intact rule against its scrambled counterpart. This control helps distinguish a useful search direction from a change in the distribution of command magnitudes. Nomination uses the separate shared pilot only.

### Exploratory extension after the first audit

Use a second stream, 11162, for six sensors and 2, 4, 8 or 16 motors with the same four frozen pilot fits. Keep the four generated physics families. The cable world stays out of this pilot. Start with one common sixteen-port motor fan, choose a uniform first physical axis and take every eighth, fourth, second or first direction around the half-circle. Preserve the anonymous port order, signs, gains and random physics. Each subset contains the same motor to be weakened if that intervention occurs. Retain the original inverse-square-root normalization by port count. This gives nested physical axes and a familiar two-motor reference. Keep the actual visit menus independent across widths. Use all four intact rules and all four score shuffles from the initial audit. This question was added after the initial results and cannot influence nomination.

All widths still deliver two physical force coordinates. The number of motor inputs changes and the model must reason about more possible commands. This experiment does not show that refinement scales to sixteen independent mechanical degrees of freedom.

**What happened with more motors?** Slope gained 0.002626 over Random at four motors and 0.000551 at sixteen. It remained ahead in all four pilot fits at each width. At sixteen motors the extra candidates hurt 45.77% of the times Rank preferred one to its strongest retained probe. Soft and Elite both beat Slope there. All methods averaged negative reward at that width. The starting parameters are paired, but the states the driver reached need not be equally difficult. One possible future control would allocate the same physical force across different motor counts with a separate simulator-only driver and compare actions on matched states. We did not perform that control. A separate [independent slider test](axes.md) increases the mechanical dimension itself.

## Reproduction and limits

The nine probes are zero and the first four positive draws paired with their negatives. For Elite and Soft we draw all but the first completion independently. Bounded and Slope transform opposite pairs so a zero direction reproduces the original law. For the independent audit only, Random also uses the same new noise source. The fixed driver has its own continuation. Methods share raw forecast tensors and cached predictions for the nine commands. Each method receives only its own panel of candidates when computing the final scores. A change to the number of simultaneous queries can affect wall-clock time. Equal candidate counts do not guarantee equal wall time.

The [portable archive](data/refine.npz) contains individual pilot and audit outputs. The shared fields beginning with `dev_` have axes decision and method. The audit axes are fit, layout, physics family, time checkpoint, visit and method. The nine methods are Random, the four intact rules and the four scrambled rules in matching order. For each audit row we save the chosen index and realized return, the best realized return, the preferred retained probe’s true return and the margin of the highest scoring extra command over that probe. The archive also identifies the motor delays, best realized probe rewards, model fingerprints and digests of the candidate commands, scores and returns. The first four layout entries follow the original generator. The last four use the paired extension in ascending order of motor count. Its 1,024 detailed digests allow a rerun to detect changes without storing all trajectories.

Use the CPU environment to rebuild every table and validate the archive. The training environment is needed only for a complete independent simulator rerun. The commands below assume the repository root and the same environments as the other experiments.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m lab.continual.proposals.refine_audit --check
.venv/bin/python -W error -m unittest lab.tests.test_proposals_refine
lab/.cache/r7/env/bin/python -W error -m lab.continual.proposals.refine_audit --compare --device cuda
```

Use `--publish` instead of `--compare` only when intentionally replacing the archive and these results. The methods do not need a GPU for deployment. On the local RTX 4080 SUPER the complete pilot and both audits took 44 seconds together, including startup, alternative simulator measurements and compression during concurrent work. A separate full CUDA replay matched the stored numerical digest exactly. A CPU test independently rebuilt all nine choices and candidate returns for one delayed sixteen-motor decision, including the score shuffles.

## Measured results

### Shared development selection

Rank drove every generated visit. The [common evaluation](../../lab/continual/proposals/dataset.py) used 4,096 decisions from fit 1000. Each method received the same nine probes. The last two columns compare its selection with the command preferred among those nine when shown alone. The predicted difference uses the two scores inside the final menu. The true difference uses private simulator copies. Both commands are held for two 80 ms intervals. The score scale is uncalibrated.

| Search | Selected reward | vs Random | Best offered | Rank difference | True difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 0.291503 | +0.000000 | 0.312570 | +0.004157 | +0.002755 |
| Elite | 0.290256 | -0.001247 | 0.308159 | +0.002988 | +0.001508 |
| Soft | 0.290961 | -0.000542 | 0.309256 | +0.003926 | +0.002213 |
| Bounded | 0.291384 | -0.000120 | 0.313226 | +0.005210 | +0.002635 |
| Slope | 0.293938 | +0.002434 | 0.316209 | +0.008424 | +0.005190 |

**Nomination.** Slope had the highest measured reward among the four refinements. Only the pilot determined that choice. Elite and Soft increased the density near promising regions but reduced the best available reward. Bounded raised it slightly while the selected reward fell slightly.

### Independent check of the search direction

The [audit](../../lab/continual/proposals/refine_audit.py) generated 16,384 additional decisions. Each of four pilot fits drove 32 visits on each of four layouts and four physics families. We sampled eight times per visit. For the alternatives we kept the same nine probes and supplied the *same* private second-batch noise to all methods, including Random. The standard driving action still determined the next state. The simulator forks were created only after all choices were fixed.

| Search | Selected reward | vs Random | Best offered | Missed | vs scrambled | Fits ahead of Random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 0.281041 | +0.000000 | 0.301505 | 0.020464 | — | — |
| Elite | 0.280067 | -0.000974 | 0.297455 | 0.017388 | +0.000657 | 0 |
| Soft | 0.280862 | -0.000179 | 0.298454 | 0.017592 | +0.001221 | 1 |
| Bounded | 0.281575 | +0.000534 | 0.302085 | 0.020510 | +0.000528 | 4 |
| Slope | 0.283495 | +0.002454 | 0.305058 | 0.021563 | +0.002379 | 4 |

Missed is the difference between the best command offered and the one selected. The scrambled comparison uses the identical search with its input scores randomly reassigned to probes. Final ranking always uses intact predictions. Slope improved the best offer more than the chosen action, leaving a larger missed reward than Random. Keeping the association between each probe and its predictions mattered.

### How often did the extra commands actually help?

For this diagnostic, recompute the preferred retained probe *in each final menu*. The extra command wins only if it outscores every retained probe. The harm rate is conditional on such a win. The last four columns average over **all** decisions. We assign zero gain and harm when Rank stays with a probe. A model can show a positive score difference while driving the real outcome down.

| Search | Extra wins | Of wins, worse | Rank margin | True gains | True losses | Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 57.94% | 35.90% | +0.004181 | +0.005267 | -0.002733 | +0.002533 |
| Elite | 77.47% | 35.95% | +0.003077 | +0.003927 | -0.002281 | +0.001646 |
| Soft | 80.17% | 34.77% | +0.003997 | +0.004840 | -0.002448 | +0.002392 |
| Bounded | 67.04% | 35.16% | +0.004962 | +0.006024 | -0.002947 | +0.003077 |
| Slope | 81.05% | 33.29% | +0.008198 | +0.008679 | -0.003637 | +0.005042 |

### Where did the nominated rule help?

| Subset | Decisions | Selected vs Random | Best vs Random |
| --- | ---: | ---: | ---: |
| Fit 1001 | 4096 | +0.002574 | +0.003948 |
| Fit 1002 | 4096 | +0.002034 | +0.003276 |
| Fit 1003 | 4096 | +0.002943 | +0.003698 |
| Fit 1004 | 4096 | +0.002264 | +0.003288 |
| 1 motor | 4096 | +0.000963 | +0.001465 |
| 2 motors | 8192 | +0.002753 | +0.003983 |
| 3 motors | 4096 | +0.003345 | +0.004779 |
| 0 ms | 7792 | +0.003438 | +0.005007 |
| 40 ms | 8592 | +0.001561 | +0.002233 |

Subsets overlap. The two-motor layout count is doubled because both the two-sensor and six-sensor worlds have two motors. These are descriptive comparisons on four pilot fits. They cannot establish autonomous control quality, transfer to larger bodies or the reliability of repeated optimization with the model.

### Exploratory change in motor count

The four additional layouts each have 4,096 decisions and use the same pilot fits. Random gives the selected true return. The four search columns show the change from Random. Each width uses different commands so the trajectories can diverge.

| Motors | Random | Elite | Soft | Bounded | Slope |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.144034 | -0.000676 | -0.000165 | +0.000363 | +0.001873 |
| 4 | 0.064183 | +0.000508 | +0.000631 | +0.000850 | +0.002626 |
| 8 | 0.007940 | +0.000819 | +0.000894 | +0.000830 | +0.001895 |
| 16 | -0.112456 | +0.000844 | +0.000880 | +0.000687 | +0.000551 |

Detailed comparison of Slope with Random and its own scrambled-probe version. Wins count fits ahead of Random. The last two columns use the retained probes in the final menu.

| Motors | Best vs Random | Selected vs Random | vs scrambled | Wins | Extra wins | Of wins, worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | +0.003523 | +0.001873 | +0.001374 | 4 | 81.81% | 38.94% |
| 4 | +0.003835 | +0.002626 | +0.002126 | 4 | 83.52% | 39.84% |
| 8 | +0.001998 | +0.001895 | +0.001649 | 4 | 77.59% | 43.39% |
| 16 | +0.000611 | +0.000551 | +0.000663 | 4 | 62.67% | 45.77% |
