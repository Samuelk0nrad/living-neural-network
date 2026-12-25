# Two tasks hidden from the training team

[Physical practice](coverage-design.md) · [Evaluation controls](anchors-design.md) · [Overview](README.md)

An independent collaborator has agreed to design two deterministic simulated bodies. The training team specifies only the public interface and scoring procedure. The collaborator must not train, inspect or screen our policies on those bodies. The collaborator will commit to the test implementation by providing a file digest. We will record our weights and task identifiers by digest before receiving any details of either body. A separate operator is a procedural blind, not access control. We are using one shared machine and will avoid reading the sealed implementation until then.

## Fixed policy panel and inputs

The panel includes every [coverage arm](coverage-design.md) and its parent from all twelve fits. Include Fit 460 and the twelve matched Rank controllers where their interface is compatible. Score zero commands, uniform random commands and a privileged expert separately. Any later candidate must be specified and frozen by hash before unsealing. Neither reference nor any body-specific quantity enters learning. If new programming is required after unsealing, record why, retain the original bundle, and rerun the entire panel consistently. Do not repair failed methods selectively.

Use starts **1360000 through 1360095** for body 0 and **1370000 through 1370095** for body 1. Group consecutive sets of eight by the twelve independent training blocks. Use the same initial conditions and anonymous signed wires across policies, new bodies per visit and fresh recurrent state. Each visit lasts 20 seconds. The simulator advances at 20 ms. The shared controllers receive every 40 ms packet. A delayed command stays pending for 40 ms, with a zero initial request. The privileged script and random and zero controls use that same schedule. Existing menu controllers retain their ordinary 80 ms schedule. Random commands are independent uniforms on [−1, 1], generated with NumPy from [seed, 1367] and paired across delays.

## Decision rule

Keep each body and delay visible and report both full-visit and last-ten-second reward. Treat events as failures only if the task actually has such a counter. Report the reference scores in the same units. The preselected candidate is Lag. Primary comparisons use the mean reward over both motor delays independently on each hidden task, versus both Long Changing and the zero command. Across those four tests use 20,000 paired block resamples with seed 12009, exact one-sided sign probabilities excluding ties, and Holm adjustment. Require a positive lower endpoint, at least ten positive blocks and adjusted p below 0.05 for every comparison to call it an improvement on both new tasks. Show all policy files even in the event of failure. Other contrasts are exploratory.

The first complete pass is the blind test. After unsealing, those tasks become available for analysis, so future work will need new blind tasks. A gain in two simulated bodies alone establishes no result about a real robot.

## Receipt of the sealed implementation

The collaborator committed to these files at **2026-12-25 13:30:34 UTC**, after the study plan in `96c6fcd`. The training team received the public contract and checked the encrypted file digest. Both task definitions, their interpretation and the author's checks are still sealed at this registration step.

| File | SHA-256 |
| --- | --- |
| Python source and checks | `dbfbea4b86778b87899df76f52839c8ca67ad9ba596667be77e17737a0004ca4` |
| Unencrypted archive | `4d633b79d3b3ea4484940f29713049cba34222b262ff7e6907f00513e24cfd22` |
| Encrypted archive | `4e800edb272323bd8a75e090447cb0765b2183e4675dbb138171008749370f17` |

The author reports successful calibration on both delays without any trained controller. Their calibration starts 770000000–770000255 do not overlap this experiment. They knew our design, and their session contains readable source. We agreed to exchange messages directly and to avoid those records until the panel is frozen. This checks task leakage in one direction. It does not randomly sample the universe of possible robots.

The public contract also supplies a privileged reference that ignores the goal and counts active ticks and their summed reward outside recovery pauses. Add that reference, active reward per tick and failures per minute of active control as **descriptive** measurements. Pool counts before dividing. Preserve each 20-second reward including every pause as the endpoint. Record both sets of reference actions, the initial observations, all issued command histories by digest, and the original visit results. Check that the zero reference is delay invariant and that both delays use identical random requests. Audit each trial by repeating every visit. No training code uses the sealed source.

Also freeze all twelve files for each of the six [refinements](refinement-design.md). These additions bring the full panel to 19 entries per block including references. They are exploratory only. The choice of Lag and the four original comparisons are unchanged.
