# Which physical experience is missing?

[Overview](README.md) · [Zero and expert controls](anchors-design.md) · [Changing goals](frequency-design.md) · [Long histories](continuity-design.md)

## Why this test changed our priorities

An independent pilot in the same project trained the 101,640-parameter Long file from run 1240 in simulated worlds where turning redirects a force. At zero actuator delay its longest-history variant finished 48 of 96 planar flights without crashing. The starting file finished zero. I replayed all five files against the original per-visit arrays, including a variant with a separate training critic. Every value matched. A second screen at starts 1270000–1270095 found 45 clear flights at zero delay and just four at 40 ms with continued practice. The critic variant managed 33 and two. These are exploratory checks of single fitted files. The pilot closely resembles the test aircraft in measurements, failure geometry and recovery. It also exposed losses on older skills. Both panels informed this design and are excluded from the new comparison.

I am changing the training distribution first. A controller needs practice in which a motor changes a quantity such as angular velocity, which changes orientation, which changes the effect of *both* motors. The original worlds contain rotating forces but much less of this interaction. A hidden goal and a control delay also require the model to use recent history. Learning one family only helps the project if older skills survive and if experience helps on other bodies.

- [Embodiment scaling experiments](https://arxiv.org/abs/2505.05753) varied the number of generated robots and saw stronger locomotion transfer than from more observations on fixed robots. They motivate comparing equal budgets here.
- [LocoFormer](https://arxiv.org/abs/2509.23745) extends context across falls in generated robots. We carry one recurrent tensor and the physical interface across short gradient windows. [RAPTOR](https://arxiv.org/abs/2509.11481) demonstrates adaptation across real quadrotors with a small recurrent student trained from many teachers. A fixed interface and per-vehicle teachers make that an easier identification problem in some respects.
- [Fine-tuning and forgetting](https://arxiv.org/abs/2402.02868) motivates rehearsing the old distribution. [Sandha and colleagues](https://proceedings.mlr.press/v155/sandha21a.html) show that varying timing can still leave failures. They supplied timing observations. We leave actuation delay hidden.

## Locked comparison

Use all twelve Long Changing parents from fits 1240–1251. Each already has long physics, motor and online practice and the same subsequent 60% changing-utility curriculum. These starting weights differ from the pilot. The follow-up asks whether a stronger, more adaptable parent can add coverage while keeping its skills. It is an independent test of the idea, not an exact reproduction of that recipe.

Every continuation gets 1,024 optimizer updates, 80 rows and 64 ticks per update. That gives 5,242,880 ticks per fit. One tick is 40 ms. Keep the same online objective, separate forecast labels inside the shared readout, attention, cost, 80% availability, AdamW and gradient limits. Start a new optimizer with a cosine learning rate from 0.0007 toward 0.00007. Cut derivatives every 64 ticks. A continuing state used after an optimizer step was reached by slightly earlier weights. No gradients cross that boundary. No new controller, critic, teacher, reset rule, planner or body label enters the viewer.

Each group of eight updates starts with four potentially harder windows followed by four ordinary ones. Ordinary replay uses the same eight layouts and randomly changing utility as the starting model. Match the ordinary replay draws across conditions by update and fit. The hard half uses eight anonymous sensor wires and two anonymous motors. Randomize a planar rig's gravity, lift, opposing torque, imbalance, drag, launch, walls, orientation limits, restart time, targets, reward scale, sensor calibration and wire signs. Permute the measurements independently. The agent sees only the usual signal interface. No test simulator, action script or recorded trajectory generates training targets.

| Condition | First four windows | Last four windows |
| --- | --- | --- |
| Parent | Untouched weights | No further updates |
| Familiar | Existing practice with eight inputs and two motors | Ordinary replay |
| Fresh | New rigs with a physical and controller restart each window | Ordinary replay |
| Continuous | Same rigs for 10.24 seconds including recovery, full state carried | Ordinary replay |
| Clear | Same as Continuous except only recurrent state is cleared each boundary | Ordinary replay |
| Lag | As Continuous, with a hidden motor lag drawn for each rig | Ordinary replay |
| Focus | As Lag | A second group of four such windows |

Use the same rig and wiring for all four hard windows even for Fresh. Reuse the same generated alternatives, target-change events, sensor availability, prices and sampling tape. Fresh draws each reset from the same start distribution. On Continuous, world state, pending command, feedback, last observation, clock, and recurrent state survive. On Clear, every one of those other quantities survives. Failure imposes downtime, then the world restarts under the same wiring. The recurrent state survives a failure. The lag draw places probability on both 0 and 40 ms and on intermediate 10 ms increments. In the zero-delay controls the same draw is ignored. Focus doubles hard practice and removes ordinary updates under a fixed total budget. Its difference from Lag includes both changes.

## Decisions recorded before training

Use the [native evaluation](duration-design.md) with eight fresh starts per fit from 1300000, both motor delays, 20 s visits, all eleven bodies, Rank, the 21 protected outcomes and four changing-goal families. All shared-network arms receive fresh readings every 40 ms. Rank uses its existing command schedule. Score zero commands on all seven main bodies and pre-existing privileged scripts where available. Always show delay-specific means, counts and visits without an event on each body with a failure counter. The direct-thrust planar drone is an **in-family** exam, even though its starts and implementation are new. The four-rotor rigid body, other tasks and independent simulator give separate transfer checks. They have been used for past evaluation and are not blind inventions.

Use the twelve paired training blocks as the unit. Bootstrap 20,000 block means with seed 12009. Report 95% intervals and one-sided exact sign tests excluding ties. Apply Holm correction across the following four registered comparisons. Require positive gain, lower endpoint above zero, ten or more winning blocks and adjusted p below 0.05.

1. Does the new training family help? Fresh minus Familiar on planar reward, averaging both delays.
2. Does continuing help? Continuous minus Fresh on the fraction of zero-crash planar visits at zero delay.
3. Does exposing the network to lag help? Lag minus Continuous on planar reward at 40 ms.
4. Does mixing preserve old behavior? Lag minus Focus on mean reward across the six other main bodies and both delays.

Show separately the Continuous minus Clear contrast, all other changes, retained hidden-goal response, old bodies, zero input, and native averages. An easy change in mean reward can hide one body losing all control. For independent transfer, pair every file with zero commands and its parent on the standard 14 and larger six tasks at starts 1310000 and 1320000 respectively. Preserve individual tasks and both task and domain weighting. These outcomes are descriptive. A gain on the planar family alone cannot establish general transfer.

Keep the deployment decision separate. No controller becomes the default from this study. Register any further intervention before its own fresh starts. Do not select training files by the performance of a particular viewer seed.
