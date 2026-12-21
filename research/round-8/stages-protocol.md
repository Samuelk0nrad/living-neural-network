# Is it better to learn physics first?

Additional experiment registered 21 December 2026, while the
[development study](protocol.md) was running. The idea came from a
discussion about training a general controller in stages. The primary
study, its choice of method and its pass criteria stay unchanged.
This test uses the same twelve fresh seeds and starts. Its results
are related evidence, so they cannot serve as another independent
confirmation or rescue a failed primary test.

## Why these stages?

[Plan2Explore, Sekar et al., ICML 2020](https://proceedings.mlr.press/v119/sekar20a.html)
learned a world model during exploration without task rewards and
then used it to learn behaviors for new rewards. [Walker et al., ICML
2023](https://proceedings.mlr.press/v202/walker23a.html) found that
transferring learned dynamics could improve adaptation, especially
when the dynamics overlapped. They also compared with starting over.
Both papers include a policy and a different way of exploring. Here
we use random paths and branch a simulator. We already have a planner
and can change the losses on one existing network.

- **Pretraining** asks what each available action will change. Learn
  to predict the movement of every sensor at 80 and 160 ms. Use
  only past commands, past changes, validity and the proposed action.
  Keep all rewards and absolute positions out of the computation.
  The reward parameters stay at initialization. Save the network.
- **Post-training** asks which change is desirable under a goal.
  Reload that network. Train every parameter on the selected
  comparison objective with movement and reward labels. Retaining
  movement supervision allows a direct check for lost physics skill.
  The goal information comes through rewards on recent transitions.
  There is no separate policy or instruction input.
- **Continual learning** would retain useful changes learned on a body
  after deployment. It needs separate tests of adaptation, forgetting
  and recovery after a change. The live controller adapts its temporary
  estimates and keeps the file fixed. This experiment stops after
  post-training.

The two forecast steps above describe time in the simulated world.
Each of the two training stages uses both forecast steps.

## Exact comparison

Use the single method and architecture chosen by the development
rule even if it is exploratory. For each training seed 800–811, split
the original 8,192 ordered minibatches into equal halves. Replay the
same proposals in the same order within each half. Keep the existing
optimizer settings. Reset Adam at the stage boundary, including the
step count. Use a matched restart to separate this from changing the
training signal.

| Schedule | First 4,096 updates | Last 4,096 updates |
| --- | --- | --- |
| Physics first | Motion alone | Full selected loss with new optimizer |
| Restart | Full selected loss | Full selected loss with new optimizer |
| Joint | Full selected loss | Same training continued without a restart |
| Cold | No updates | Full selected loss from the same random initialization |
| Physics then zero | Same saved motion file | Same menus, comparisons against zero with new optimizer |

Joint is reused from the [fresh test](fresh.md). The **primary contrast**
is physics first against restart. This isolates withholding goal
supervision early at equal numbers of updates and forecasts. Physics
first against joint asks if changing the complete recipe helps.
Against cold it measures the value of the physics initialization at
equal amounts of goal training. Cold uses half as many updates in
total. Against physics then zero it isolates the decision loss after
the very same pretraining. Also show the prior full-budget controls.

Each half draws from the same pool of procedural visits. The second
half can revisit a prefix used in the first. Halving the number of
reward-supervised updates does not halve the number of unique labels
or establish transfer to entirely new goals. The motion phase sees
physical differences after the same fixed per-visit translations as
the other runs. Take no absolute position or reward as input. Use
exactly the existing absolute movement loss on both paired and
21-command examples during this phase. Keep the optional centered
loss, if selected, for post-training.

## Evidence and limits

Keep the original 96 test starts, eleven bodies, four timing
conditions, goal and motor changes. Compare paired runs over the same
12 training seeds. Use the same seven primary bodies, bootstrap,
failure counts and protected checks as the fresh study. Call a
schedule better than a reference only if it passes those checks
including at least ten paired wins at each main timing. Report the
other comparisons descriptively. Do not select a different schedule
or change the live default based on this study.

On the same sampled histories driven by the original GPU model, also
compare movement errors and decision costs before and after the
switch. The intermediate reward estimator has never seen labels,
so its ranking is only a diagnostic. Check that the driving visits
and original decisions match the fresh test. Retain the intermediate
and final weights of the first designated fit (800) as a reproducible
example, regardless of score. It has no special status as a controller.

## Check where movement and choice transfer

Added during development, before the fresh fits. The first two completed
development seeds showed that error in reward differences could fall
while selection got worse. To separate learning on familiar kinds of
physics from transfer to the eleven new bodies, rerun the [generated
command diagnostic](../round-7/command-audit-protocol.md) using the
fresh fits and world seeds 112000–112011. These choices do not take part
in training, selection or the decision rule. No task-specific information
is supplied to a model.

Reuse both histories, both lengths, both delays and all four goal and
coordinate views. This gives 1,024 new situations per training seed
and four ways of scoring each. Comparisons use twelve paired training
seeds. The multiple views of a situation are dependent. Report
movement, reward differences, winner rates and regret. Include the
pretrained motion checkpoint, the second-stage comparisons and the
fresh controls. A smaller loss than the zero-effect predictor here
cannot establish that another body or physical system would work.
