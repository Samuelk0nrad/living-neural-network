# Evidence and checks

[Study](README.md) · [Protocol](protocol.md) · [Reproduction commands](reproduce.md) · [Implementation](../../lab/continual/proposals)

## What was independent?

The three proposals were developed in parallel. Each had its own implementation, research notes, pilot, controls and tests. We selected one candidate from each family on the same development decisions and recorded the [nominations](nominations.md) before the main drives. The development sets are useful for choosing candidates. Their results are optimistic estimates of performance.

| Question | Fitted blocks | State or start allocation | Role |
| --- | --- | --- | --- |
| Can a wider search help? | 1000–1011 | 200000–200011 | Initial diagnostic |
| What should enter the driving test? | 1000, then repetitions 1001–1004 | Generated worlds, separate training and development streams | Pilots |
| Does autonomous driving improve? | 1020–1031 | 210000–210095 | Three primary comparisons |
| Is the menu or the choice responsible? | Same 12 | Same starts, frozen Rank trajectory | Paired analysis |
| Does a cheaper or wider search help? | Same 12 | Same starts | Budget diagnostic |
| Could a different scoring rule help? | Same 12 | 220000–220023 | New fixed decisions |
| Does a longer reward target help? | Same 12 | 230000–230095 | New autonomous starts |
| Does motor count matter? | Same 12 | Separate cable and slider mechanics | Transfer diagnostics |

The later tests reuse frozen predictors from Round 10. A new start adds experience with different initial conditions. It does not create an additional trained network. The sliders also use the numbers 230000–230023. Their physical setup has a separate random stream, 11181. Equal motor counts can share random search directions across protocols. We never pool the slider and follow-up results as independent evidence.

## What was counted?

- The primary run covers 9 policies × 12 fits × 8 starts × 11 bodies × 4 timing conditions, or **38,016 standard 20-second visits**. Additional interventions such as feedback swaps and reversed controls use their own measurements. Each standard visit uses 5,000 forecasts over 250 decisions.
- On the ordinary and 40 ms trajectories, 8 checkpoints per visit give **16,896 common states**. The first 10,752 concern the seven main bodies. The 6,144 on the four transfer bodies are reported separately.
- The budget run adds **12,672 visits**, the longer-label and residual-scoring run **25,344**. That gives **76,032 standard visits** across the three driving studies. Some policies share starts or weights. These counts describe the simulation work, not the sample size for inference.
- The 4,224 new selector states produce 168,960 choices across four menus, two widths and five scorers. The cable and independent sliders have their own mechanics, visit lengths and reward definitions. Their absolute rewards cannot be combined with the native scores.

We compute a mean difference within each of the 12 fitted blocks and resample those paired blocks 20,000 times. All bodies, starts, delays and decisions from a block stay together. The primary three one-sided sign tests have Holm correction. The bootstrap intervals are individual 95% intervals. The many secondary comparisons are exploratory. Read the [decision rule](protocol.md) before interpreting a positive row.

## Can the controller see the answer?

The [generator interface](../../lab/continual/proposals/policy.py) accepts past observations summarized by the model, past commands, permitted predictions and private random draws. The [live agent](../../lab/continual/proposals/controller.py) must select a valid command before observing its effect. The training code can ask the simulator for all returns. The decision path receives only the outcomes of actions executed so far.

Two reviewers independently checked the numerical evidence and the boundary between simulation and inference.

- The action review reconstructed all 168,960 selected rewards and compared 2,112 ordinary and delayed Rank summaries. Altering the later rewards of the private simulator branches in three replays left issued choices and histories unchanged. The review found that two readers could accept inconsistent shared probes. Both readers now check the common commands or their measured effects and the probe forecasts as available. The [selector report](selection.md) also gives the requested intervals by menu source.
- The dynamics review recomputed the 1,210 rows and paired intervals in the [cable table](data/cable.csv). Its largest discrepancy was 2.22 × 10⁻¹⁶. Comparing one standalone NumPy run for each method with its batched version gave a maximum difference below 3.5 × 10⁻⁸ across the seven measurements. It also checked 1,536 extended training labels across all 16 layout and physics combinations, including corrupted reports. The independently simulated labels agreed exactly. Seven native visit summaries agreed with the earlier runner.

The [paired study](../../lab/continual/proposals/paired.py) shares a single actual trajectory and privately scores the union of proposed options. The [selector study](../../lab/continual/proposals/selection.py) changes only the final scoring function on a stored menu. Its ideal blend calculation allows separate hindsight choices of the blend per action and resolves all ties favorably. This gives an upper bound under that particular restriction. It is unavailable to a real controller.

## What was repeated?

The pilot and scale reports record their individual replay checks. On the main GPU path we regenerated the common training streams and checked the parameter fingerprints of the 48 original generators and history controls, 48 new scoring rules and 48 longer-target generators. All four original fits per block share a training digest and minibatch schedule. Recreating the two common intervals of the extended trajectories also checks the short labels for every original option.

The initial repeated-probe test exposed a floating-point difference of about 1.4 × 10⁻¹² when forecasting identical probes in differently sized GPU batches. The dataset now checks agreement to 10⁻⁹. This tolerance applies to the duplicated forecast comparison. Replaying a fit on the same setup still checks its saved numerical identity. Repeating the entire cable simulation on the GPU reproduced the recorded numerical digest across 10,616,832 issued commands.

## What ships with the viewer?

The `live` directory for the [eight comparisons](live.md) contains the predictor, Rank and six generators from fit 1020. Eight comparisons share these files. Refinement needs no extra fitted parameters, and Direct alone reuses Direct. The four generators trained on 640 ms returns use their corresponding 160 ms models as references. All eight replan every 80 ms. The default is still Fit 460.

The live loader reads numerical arrays, checks their identity and makes them read-only. The install test copies the eight files to a temporary directory, verifies each controller can load in isolation and replaces individual files to check that the wrong weights are rejected. The complete viewer inventory test now checks the new bundle as well as the earlier studies.

The [replay check](../../lab/continual/proposals/live_check.py) starts both controllers on each of the eight examples. Over 4,000 issued actions it compares the proposed menus, selected commands, rewards and all 16,000 physical poses with a separate run. The server check reads the published dashboard and notes, repeats the commands, rewards and poses over a real WebSocket, and checks the final menu in the inspector. The inspector branches a copy of the body. It cannot change the ongoing trial. The browser’s drawing speed is outside the timing measurements.

We also replayed 27 complete visits, one for each method and control in the three native studies. The sample uses the stored model identities and real physics through the CPU inference path. A separate check recomputes all main scores, budget comparisons with bodies left out and the 640 ms comparisons directly from the saved measurements.

## Reproducibility without the local training data

The [manifest](data/SHA256SUMS) covers all 315 numerical and viewer files. We copied the repository files to an empty directory without the virtual environment or `lab/.cache`, used the existing CPU interpreter, and ran both portable blocks in the [reproduction guide](reproduce.md). The rebuilt offline dashboard was byte-identical to the local export. Every earlier result group in `study.json` stayed unchanged.

The isolated regression run with the training dependencies passed 1,209 Python tests and skipped one older optional test that requires external drive recordings. All 84 JavaScript tests passed. The viewer checks cover the real service and its numerical output. They do not measure browser frame rates or confirm every screen size visually.

## Limits

The experiments measure control in simulation with scalar rewards. The generated training layouts have at most three motors. Native test bodies are excluded from generator training, although they have been studied in earlier rounds. Report noise, motor delays and changing goals cover a small set of possible mismatches. Good behavior on these tests would still leave open questions about physical hardware, vision, sustained learning and unfamiliar tasks.

The direct and hybrid generators are learned. The symmetric starting directions, the number of probes, the numerical refinement and the decision interval remain engineering choices. Each controller carries short-term state through a visit. None updates its neural weights during a test. No result here establishes that a single network has learned how much search to use or how to retain a skill across lifetimes.
