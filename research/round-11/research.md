# Research behind the proposal experiment

[Round 11](README.md) · [Study design](protocol.md) · [Sampling diagnostic](headroom.md)

A controller that selects the best prediction can fail twice. It can miss promising commands entirely, and it can prefer an optimistic prediction over a more useful command. These failures have different remedies. We measured both before testing new generators on native bodies.

## What we took from the literature

- **Learn where to look.** [Van de Wiele et al., Amortized Q-learning](https://arxiv.org/abs/2001.08116) replace a costly maximization with a smaller set sampled from a learned distribution. We use a related proposal idea with a frozen world model. Our learned distribution gets supervision from the simulator through short paired alternatives. No Bellman update or long-horizon Q-function is involved.
- **Learn an update from a wide search.** [Sacks and Boots, ICRA 2022](https://arxiv.org/abs/2212.02603) train a planner update by imitating a larger-budget expert. [Byravan et al.](https://arxiv.org/abs/2110.03363) study learned proposals, planning and distillation in continuous control. Our hybrid sees nine predictions and learns to use them from training sets with 65 measured actions. Each command is held for only two intervals. These papers evaluate different systems and offer no guarantee on unknown wiring.
- **Share parameters across motors.** [Huang, Mordatch and Pathak, ICML 2020](https://proceedings.mlr.press/v119/huang20d.html) share a controller across limbs and exchange messages. Here, there is no body graph. Each anonymous motor sees the same learned map with a pooled context. Permuting the motor inputs and the corresponding noise must permute the output distribution. This property alone says nothing about whether the resulting choices work on a new body.
- **Check what search is exploiting.** [Arumugam et al.](https://arxiv.org/abs/1812.01129) describe how planning can exploit errors in an imperfect model. [Lin et al.](https://proceedings.mlr.press/v331/lin26a.html) identify a gap between the actions visited by a planner and those assessed by its learned value function. Our Rank model has no comparable terminal value function. We test the related failure directly by evaluating predictions and the real reward in independent copies of each simulator state.
- **Check scaling.** [Hansen, Su and Wang, TD-MPC2](https://arxiv.org/abs/2310.16828) study scaling model-based continuous control over diverse tasks. We vary proposal network size, distinct training states and optimization steps independently in the [direct](direct-scale.md) and [hybrid](hybrid-scale.md) studies. This leaves the world model unchanged, so any conclusion about scaling is limited to the generator.

## How we translated that into tests

The direct model asks whether prior experience can suggest good actions before seeing a current forecast. Numerical refinement asks whether searching along a direction suggested by the current world model helps without any extra training. The hybrid asks whether learning the search update helps. Each uses the existing ranker for its final choice.

A major alternative explanation is that generated training worlds simply reward extreme commands. We include independent draws, saturation at the limits, matched retraining without historical context, and controls using deliberately mismatched records. Each addresses a different question. Comparing the right history to an impossible one can exaggerate its value. Retraining a matched model without that history avoids this problem but can change the learned policy.

The strongest test is independent control. Choosing a good action from a recorded state can leave a body in a state the original driver rarely visited. In the native tests every controller drives for 250 decisions. The [cable study](cable-plan.md) adds switching feedback quality and larger motor counts. The [independent sliders](axes.md) also increase the number of physical degrees of freedom.

## Limits of this round

The generator sees the motor history and summaries already calculated by the world model. It does not get the simulator’s true goal or the results of unchosen actions. No case has access to a physical robot. The trained parameters remain frozen during each visit. The search distribution is learned only in the direct and hybrid variants. The primary models still reserve nine slots for symmetric probes. A separate direct test retains only a zero command. The finite planning budget, motor limits, horizon, observation history length and the structure of the shared motor map remain design choices.
