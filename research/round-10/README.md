# Round 10 · When should the model trust experience?

**The model learned to use recent evidence when the goal changed.** Ranking individual commands improved reward after a hidden goal reversal in all 12 initial fits and all 12 fresh fits. In the repeat, it also beat the same scoring network trained without the extra 16 observations in every fit. Training with noisy reports helped further when feedback became unreliable. Ordinary driving gains were less consistent. **Keep Fit 460 as the live default.**

[Open the dashboard](http://127.0.0.1:8770/dashboard.html#research?group=trust) · [Watch ranking vs Original](http://127.0.0.1:8770/live.html?body=cartpole&model=r10-relative-regret&reference=r10-original&seed=170000&stop=1) · [Ten Live 3D experiments](live.md) · [Reproduce the study](reproduce.md)

## What the network learned

Suppose a command gets an unexpectedly low reward. The target might have moved, or a sensor might have returned one bad reading. Both can look identical for one step. The useful question is how much that evidence should change the **next action**. In the [earlier replay and literature review](../external/when-to-trust-feedback.md), the correction improved absolute reward prediction in 94.6% of the cases where it changed the controller’s choice for the worse.

We compared [three main approaches](confirmation.md). One learns when to switch between two forecasts. A second reads the sequence of recent errors and learns a common blend for every action. The third, **relative ranking**, learns a different blend for each available action. The same 801 fitted weights score every command on every body. The ranker can choose a command that came second in both original forecasts. Those third choices accounted for [80% and 53% of its net advantage](selectivity.md) in the two short-choice studies.

The scorer is trained on alternatives measured in copies of the simulator. Training penalizes reversing the order of two commands in proportion to the true reward lost by doing so. At execution time, the network has only its predictions and completed experience. It receives no target, change type, body identity or unchosen outcome. There is no rule that tells it to trust a particular sensor, ignore the first surprise or wait for a particular number of reports.

## What held up on new fits?

**Original** is the shared 4,073-parameter predictor with its ordinary temporary reward correction. It is the research baseline. **Rank** adds the learned ranking calculation. The second sample used completely new training seeds and starts. Each group had twelve paired fits, each with eight starts. A win is one fit ahead after averaging its assigned starts.

| Comparison | First 12 fits | Fresh 12 fits |
| --- | ---: | ---: |
| Missed reward on 10,752 main choices, Original → Rank | 0.023895 → 0.023462 | 0.023133 → 0.022546 |
| Reduction in missed reward | 1.81% · 11 wins | 2.54% · 11 wins |
| Reward after a reversal, Original → Rank | 0.450555 → 0.517870 | 0.416429 → 0.490131 |
| Wins after a reversal | 12 | 12 |
| Wins on ordinary driving | 6 | 8 |
| Wins with 40 ms motor delay | 7 | 9 |

The two other primary scorers failed the first decision test. All three [replication tests](replication.md) for Rank passed. In particular, the extra records added **0.04263** reward after a reversal compared with Menu, the otherwise matched ranker trained without them. The 95% paired interval was **0.03010 to 0.05566**. Both models kept access to the ordinary correction already in the forecasts.

The [driving criteria](driving.md) require at least ten paired wins at **each** motor timing. On the first group Rank also had eleven more drone crashes and three more pole falls, alongside 25 fewer quadcopter crashes.

Only the simple Recent error comparison reached ten wins at both timings in the first group. It chose the forecast with smaller centered errors on recent actions. It caused 14 more drone crashes than Original, earned less on the reaching arm and made less use of feedback about the ring goal. No challenger met all the requirements.

**Training with noise changed the trade-off.** In the [fresh group](replication.md), Noisy had the highest average reward at ordinary timing (0.07746) and with 40 ms delay (0.00758). It beat Original in only seven and eight fits respectively. Against Rank, its lead at both timings had an interval spanning zero. After a hidden goal reversal, Rank beat Noisy in ten of twelve fits by an average of 0.02847. Training the model to be more cautious about a bad report can cost reward when the change is genuine.

## What will I see in the viewer?

The [installed-file comparison](installed.md) tested the actual three files on 96 further starts. Ranking from fit 1000 beat the default, Fit 460, on 79 starts at ordinary timing and 91 with 40 ms motor delay, averaging the seven main bodies within each start. On the four extra bodies, mean reward rose by 0.04062 at ordinary timing and fell by 0.02171 with delay.

Most of the gain on the seven main bodies came with the newer base network. Comparing the **same fit 1000** with and without ranking isolates the scorer. It added 0.00487 reward at ordinary timing, with a paired interval spanning zero, 0.01739 with delayed motors and 0.06181 after goal reversal. These comparisons describe three fixed files. The two independent training studies above measure how often a new fit improves.

The viewer also has a pair from fit 1020 that share a base and differ in training data. Try [Noisy against Rank with a delayed rover](http://127.0.0.1:8770/live.html?body=rover&model=r10-noisy&reference=r10-rank&seed=180000&delay=40&stop=1) and [Rank against Noisy on cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r10-rank&reference=r10-noisy&seed=180000&stop=1). Both use ordinary reports. These show two individual visits. The controlled corruption tests below ran in the cable simulator.

## Did the model learn to tell good feedback from bad?

- **One surprise is ambiguous.** In [6,144 pairs](twins.md), the bodies made identical movements. In one world the goal reversed. In the other, only one reward report was false. All tested models made the same choice across the two worlds after the first report. By the third, Rank’s choices suited the two different goals better on average than exchanging its commands. This is a population result. There is no three-report threshold in the controller.
- **The reliability of reported rewards changes ranking decisions.** On [4,608 additional paths](reliability.md) we kept each command menu fixed. When the initial and corrected forecasts disagreed, Rank followed the corrected winner 73.40% of the time with clean records and 49.17% with unreliable records. These exchanges can create inconsistent inputs. In a separate check that kept every input intact and restricted comparison to the same two competing winners, the rates were 67.00% and 57.67%. That subset contained 8,552 paired decisions.
- **Ordinary decisions tell a different story.** Shuffling the extra observations between comparable ordinary starts left the ranker’s average cost close to the original value. The [matched reversion test](selectivity.md) also found no clear benefit from the timing of switches back to the prior. Changing a command in the right direction on a controlled path and steering a body over many decisions are separate tests. See [autonomous recovery](recovery.md).
- **Changing the training data matters.** Across generated post-training menus, using the correction gained five times as much reward as it lost. The ratio fell to 0.73 on the main evaluation bodies and 0.31 on transfer. Training with unreliable reports reduced missed reward by 7.91% on the repeat’s main choices. On the new reliability intervention, that model beat the matched version without its extra records, yet averaged slightly higher cost than ordinary Rank. The [data study](diversity.md) explains the trade-off.

Ignoring reward feedback entirely gave even lower cost than Rank on the fixed ordinary choices in both groups. In the first driving study it took reward after a reversal from +0.450555 to −0.043116. A controller that never revises its beliefs can score well on a short test where its initial guess often works.

## What happened when each model steered?

We gave each controller the same start, then let it drive for 64 decisions on [4,608 new cable paths](recovery.md). The simulator sometimes replaced half the reward reports with random values. We scored the true goal. With clean feedback restored, a model could earn more by learning from the new evidence. With feedback still unreliable, the same reaction could make things worse.

| Controller | True reward overall | Clean throughout | Clean → unreliable | Unreliable → clean | Unreliable throughout |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.05963 | 0.24229 | −0.09060 | 0.20212 | −0.11529 |
| Prior only | 0.02195 | 0.02195 | 0.02195 | 0.02195 | 0.02195 |
| Rank | 0.11014 | 0.25301 | −0.01723 | 0.22953 | −0.02475 |
| Rank trained with noisy reports | 0.12353 | 0.25483 | 0.00954 | 0.22523 | 0.00451 |

Both rankers beat their own retrained menu-only control in **12 of 12 fits**. The extra records added 0.04127 reward for Rank and 0.01975 for Noisy. Noisy beat Rank in 11 fits, by 0.01339 on average, with a paired 95% interval of 0.00815 to 0.01874. Its advantage came mainly when the incoming reports were unreliable. These were new paths with the same repeat fits, so the 9.4 million decisions do not count as independent training trials.

When reports became reliable again, Noisy trailed its always-clean counterpart by 0.04902 over the first eight commands. The gap was 0.00162 in the last sixteen, with an interval spanning zero. The controls without the extra records also recovered. This pattern alone cannot tell us how much each form of memory contributed.

Two limitations stand out. On both channels ending in unreliable feedback, even Noisy trailed Prior. At 60 ms motor delay, every controller averaged negative reward. The earlier fixed-path test favored Rank slightly over Noisy. The independent steering result went the other way. This is why the study keeps short choices, autonomous control and the ordinary driving checks separate.

## What changed in training?

1. **Pretraining** fits a shared network to motion and reward together across generated physics and wiring. The current base already includes some goal learning.
2. **Post-training** freezes that base and teaches the scorer which action to select. The study compared 22 controllers on the first group and six on fresh fits. It trained 36 base networks, 252 learned scorers in those two comparisons, and 12 extra matched scorers for the reliability test. The additional pilots and constant searches are separate.
3. **Within a visit** the network consumes recent movement and reported reward. The motion model uses eight steps. The temporary reward fit uses up to 18 outcomes, and the ranker reads up to 16 completed records. The learned weights stay fixed. A restart clears that experience. Persistent learning over a lifetime and performance on real hardware remain open.

The training setup still defines how commands are proposed, how far ahead the predictor looks, which summaries it receives and how old observations leave memory. The model learns how to use those inputs. The strongest result concerns a hidden change in what the controller should do. It does not establish a general solution for arbitrary changes in gravity, body damage or sensor wiring.

**How much time does a decision take?** On one local CPU thread, Rank’s [95th percentile after warm-up](timing.md) was 2.93 ms in the quieter run and 5.00 ms while other experiments ran. Across all 22 methods, zero of 66,000 decisions exceeded the 80 ms interval in the quieter run. Two exceeded it under load. These measurements exclude the simulator, rendering, networking and physical hardware delays.

## Where to look next

I would keep one shared ranker and change **what it experiences during post-training**. Train on visits where the reliability of reports changes repeatedly and motor delays vary independently. Let the model’s own commands determine which states it sees next. Hold out entire combinations of body, delay and reporting process. At the same compute budget, compare against Rank, Noisy, their menu-only controls and the prior. Preserve the ordinary driving and failure checks. The useful test is whether the model can approach the prior when feedback fails and then recover its advantage as soon as the evidence becomes useful again.

### Study index

| Question | Evidence |
| --- | --- |
| What did we decide in advance? | [Protocol](protocol.md) · [Primary tests](confirmation.md) · [Replication plan](replication-plan.md) · [Independent audit](audit.md) |
| What changed in the learning rule? | [Forecast switching](switch.md) · [Ordered histories](sequence.md) · [Relative ranking](relative.md) · [Forecast sharing](share.md) |
| Which actions improved? | [Identical decisions](decisions.md) · [Third choices and reversion](selectivity.md) · [Whole visits](driving.md) · [Independent repeat](replication.md) |
| How did the simulated worlds change? | [Diversity plan](diversity-plan.md) · [Data measurements](diversity.md) · [Reweighting examples](balance-pilot.md) · [Four-tick rewards](integrated.md) · [Training with paired goals](paired-training.md) |
| How did we isolate the use of feedback? | [Stress design](stress-design.md) · [Cable runs](stress.md) · [Paired surprises](twins.md) · [Report quality](reliability.md) · [Autonomous recovery](recovery.md) |
| How can I verify or run it? | [Training costs](training.md) · [Decision timing](timing.md) · [Live examples](live.md) · [Installed files](installed.md) · [Archive and commands](reproduce.md) |

See the [study code](../../lab/continual/trust/) and the [previous round](../round-9/README.md).
