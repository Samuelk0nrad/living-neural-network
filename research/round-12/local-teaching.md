# Which motor corrections can become intuition?

[Round 12](README.md) · [Study design](physics-sprint-design.md) · [Motor identity](polarity-probe.md) · [Extra readings](extra-results.md) · [Original hover tests](hover-panel.md)

A teacher that knows the simulated body can choose a much better action. The hard part is getting an anonymous controller to make that decision using only its own experience. We test this by keeping the policy unchanged and replacing part of the learning signal during practice. All comparisons on this page are exploratory.

## Why revisit short sessions?

In the generated four-rotor world, a level drone with its rotors stopped can stay close to its launch point for over a second even under a poor command. A zero electrical command maps to half power. On some starts this looks like a successful launch while the vehicle accelerates toward the ceiling.

On 384 launches with the Online controller from fit 1240, we recorded actions once, then replayed them to isolate how much a local update could improve the flight. The exact action gradients here have access to the simulator. The controller never sees them when it acts.

| Training window | Time | Flights that had already touched a surface |
| ---: | ---: | ---: |
| 16 packets | 0.64 s | 0 |
| 32 | 1.28 s | 0 |
| 40 | 1.60 s | 17 |
| 64 | 2.56 s | 276 |
| 96 | 3.84 s | 371 |
| 128 | 5.12 s | 381 |

The first 40 packets averaged +0.630 reward. The remaining 88 averaged −0.391. A small change in the direction of the 40-packet gradient improved that prefix in 377 of 384 lives. Over the whole sequence it changed mean reward by −0.0027. Zero commands earned +0.681 through 40 packets and eventually crashed every time. After a contact the simulator cuts the gradient through the physical reset. Longer visits expose the failures but cannot by themselves teach how to undo a contact.

This motivated a comparison of 40 and 96 packets. The change also increases simulated transitions per update. It should be read alongside the separate [batch-size and update study](batch-scale.md).

## Three training proposals

1. **Start from a controller that already makes independent commands.** A physics checkpoint can predict the direction of a motor's effect after varied commands. Under its own commands, it often fails to distinguish oppositely wired motors. Reuse an existing controller trained on planar bodies, then compare it with physics alone and shorter control practice under the same generated starts. We judge independent control by tying motor commands together and checking the resulting flight. Simply making commands more different can be harmful.
2. **Change which experiences produce a gradient.** Random prefixes and temporary perturbations to sent commands change the evidence available while learning. A separate comparison reweights gradients that distinguish motors. We keep the original reward comparison, measure the loss of familiar skills and remove all forced inputs before evaluating.
3. **Learn one action from each visited state.** Ask what a better command would have been for the state the learner actually reached. Teach the existing motor output alongside the full control objective. Compare matched targets, targets assigned to the wrong motor, only the part that differs between motors and no label.

## What the simulator supplies

For each question, [the teacher](../../lab/continual/loop/teacher.py) starts at zero and evaluates holding the proposed action over 16 packets, or 640 ms. It follows the gradient of average simulator reward with respect to the action and tries seven step sizes along that direction. It keeps the best command including the original candidate. The same procedure works on arms, the planar drone and the four-rotor practice world. It uses no geometry-specific steering law.

During the initial student experiment, the question comes just before sending actions 4, 8, 12 and so on, whenever a full interval fits. The learner still sends its own command. We recompute its votes on the recorded observation history with physical inputs detached. Squared error updates the shared recurrent weights and action readout. The simulator branches and their labels cannot send gradients through the actions that brought the learner there. Neither the teacher nor the settings for the teacher enter the saved controller.

We first checked whether the labels were worth imitating. A privileged one-step search applied every four packets kept 254 of 256 fresh generated flights contact-free for five seconds. Permuting these commands among motors kept 15 clear. Using the motor mean kept 26 clear. This is a feasibility check on the teacher alone. The stricter test of the student uses the original public simulator with no branch, controller help, pilot, extra action noise or body information.

## Why demonstrations alone are risky

On 384 new starts, a regression from command history alone explained 87.4% of the motor-specific variation in a two-step teacher's next label. It recovered 89.1% of the available short-interval reward gain on teacher trajectories. Moving the same command tapes to other bodies cut that to 0.6%. On the ordinary Online controller's visits, the same regressor recovered about 0.2%. Refitting there recovered 13.1%, increasing to 20.8% with public observations and feedback. These small probes use external regressions, separate from the controller.

This is why the teacher answers questions on learner visits. [Ross, Gordon and Bagnell](https://proceedings.mlr.press/v15/ross11a.html) studied the distribution shift that arises when a student acts on its own. [Fighting Copycat Agents](https://papers.neurips.cc/paper_files/paper/2020/hash/1b113258af3968aaf3969ca67e744ff8-Abstract.html) documents the risk of copying temporally correlated expert actions. [Guided policy search on physical robots](https://arxiv.org/abs/1504.00702) motivates keeping expensive training information separate from deployment. Our student receives online labels and a direct return gradient. It does not implement those papers' algorithms in full.

Adding moving sensor channels also changes the problem. [Efroni and colleagues](https://arxiv.org/abs/2110.08847) studied a setting with exogenous distractors and near-deterministic underlying state transitions. We use that as a reason to compare independently moving, constant and action-dependent readings. A wall range is affected by the controller and may be useful for avoiding contact. We cannot assume the same theory applies or discard those readings at deployment.

## How to read the evidence

The prefix-gradient probe used two batches from one checkpoint. A correction had Euclidean length 0.05 across all motor and time slots before clamping. Only slots able to influence the first flight counted. The corrected trajectory received the rest of the recorded tape even if observations changed. The regression and teacher controls are small development checks. They do not qualify a student for release.

For 3D flight, staying clear of contact, staying near a point and maintaining a stable hover are different outcomes. A reset can yield attractive reward after a crash. Report first-contact time and time stable before contact alongside the full native reward. For retention, score a frozen checkpoint on arms, familiar bodies and the planar drone. A result on the development simulator does not establish safety on hardware or transfer to unknown physics.
