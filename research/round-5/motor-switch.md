# Silent motor sign reversal

## Protocol (defined before training)

Does generic pretraining on silent motor-label sign changes improve a shared centered motion model's recovery after a hidden wiring reversal? The comparison is the same 4058-weight `BalancedProbe(init, "motion", True)` trained with ordinary `shifted_examples(examples, init)` versus that exact preparation plus sign relabeling. Both conditions use identical initialized weights, physical data, rewards, train examples, Adam steps and batches. Relabeling uses an independent seeded stream. In half of 32-command episodes it samples one cut uniformly from integers 8 through 24 and negates every motor label from that cut onward. It copies inputs and changes labels only. Recorded observations, physical transitions and rewards stay intact. No event signal reaches the model.

Six paired initialization seeds are 300–305. Train 4096 episodes for 8 passes. Evaluate each trained model frozen on public arm, tracker and the previously used rover. Four evaluation seeds per init start at 40000 and are shared across conditions. Each body and seed uses an identical deterministic command schedule in all conditions. Compare 200 commands with no reversal, true all-motor inversion from command 101, and inversion before command 1. Inversion is applied to the issued action immediately before `body.step`. The learner observes and updates using the original issued action and actual outcome. No body resets or learner notification occur during a trial. Scores are computed for commands 101–120 (first 20 following the change), 121–200 (next 80), and all 200. Crash counts accompany each. The primary endpoint is mean reward over the first 20 post-reversal commands, averaged across the three bodies and four shared seeds within each init.

## Paired decision rule

For each init, calculate the relabeled-minus-baseline primary endpoint averaged over its 12 body/seed trials. Evidence of improvement requires positive differences in at least 5 of 6 inits and positive median difference. Report all init differences and no unpaired significance claims. Cost is reversal score minus unchanged score. Always-reversed cost is always-reversed minus unchanged. Recovery lag is the first command after reversal whose preceding 10-command window is within 0.10 reward of or above the unchanged trial's same-seed/body 10-command window, and the next non-overlapping 10-command window also meets that bound. Trials failing by command 200 are censored. Report counts and command index. Recovery is descriptive because it compares distinct evolving trajectories.

## Saved pair

Retain both fits from the first initialization (300) before looking at
any scores. The live viewer can run the exact same comparison. The
first eligible recovery command is 110, confirmed by commands 111–120.
The final eligible command is 190, confirmed by commands 191–200.
