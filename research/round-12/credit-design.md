# Can a forecast miss teach the network what to remember?

Recorded on 23 December 2026 after the independent decision review, before any of the CM–CT runs. The [action comparison](effect-design.md) and [interaction comparison](coupling-design.md) keep their original definitions.

## A limitation of our earlier learning rule

Imagine a controller that briefly nudged a motor to discover what moved. A second later it needs that mapping to predict a new action. During ordinary training the motor reward can influence every update in the trajectory. The auxiliary forecast error, however, only influences the last update of the actual history and the private calls that answer the question. We detached the earlier state so gradients could never change a motor command to make the future easier to predict. That precaution also prevents the later forecast loss from directly teaching the network to *write* a useful memory at the moment of discovery.

Keep the same restriction on actions, observations, rewards and simulation targets. Replay the received packets and actual motor commands through the **same weights**, retaining the derivatives through the sequence of hidden states. Each prediction loss can now influence the hidden writes back to the beginning of that training life. Use exactly the same state and outcome to supervise it. Do this for the 64 events of the [matched action schedules](effect-design.md). There is no replay or second memory when the controller acts. The additional training cost funds a different gradient.

[Tallec and Ollivier](https://arxiv.org/abs/1705.08209) show how truncation can systematically bias learning toward shorter dependencies. We can afford the whole training history here. This still conditions on a fixed sequence of inputs. It does not differentiate the forecast loss through actions or their environmental consequences. [Yang and Nguyen, page 8](https://arxiv.org/pdf/2110.12628#page=8) studied shared recurrent representations with different sources of training gradients and reported both savings and instability on some tasks. We use a single recurrent controller, with the original motor objective in every condition.

## Matched pilot comparisons

Use the same W parent, draws, schedules, 3,072 updates and continuous real motor response. As in the original [derivative test](slope-design.md), each replay teaching a motor direction uses that motor estimate on its own copy of the history. When history gradients are enabled this can change earlier writes as well.

| Forecast query and supervision | Only latest write | All preceding writes |
| --- | --- | --- |
| Single call, relative effect | BO | CN |
| Two calls, relative effect | CO | CP |
| Two calls, derivative of the relative effect | CG | CQ |
| Same, with the predicted derivative teaching the motor | CI | CR |
| Same, with motor teaching exchanged between lives | CT | CS |

CM gets the same real practice with **only the return objective**. It consumes the same random tape including unused alternatives. It performs no private simulations and receives no predictive supervision. Its forecast columns are inherited from W and can drift with the shared representation. W is the unchanged parent. Comparing only to W would confound a new objective with having more time to practice.

The [tests](../../lab/tests/test_loop_history.py) check equality of the forward states, random draws and physical and predictive losses. A later forecast must have a nonzero derivative with respect to the earlier replay state in each full-history case, no such path in the short case, and no path to the commands of the physical trajectory in either case. The [matched practice test](../../lab/tests/test_loop_effects.py) checks for zero forecast-row gradients and no counterfactual simulation in CM.

## How to tell what worked

Use starts 332000–332015 for common histories and native control, and 333000–333015 for each network's own small action changes. Use the same [measurements](coupling-design.md) and report both delays. Examine paired action order on W's histories, physical reward over the whole visit, response on the four additional bodies, and failures. Compare each row across history lengths, and the teaching row with the derivative-only and exchanged controls. Treat errors on commands with no possibility of affecting an outcome as a separate case. A corrected forecast that only helps a hypothetical external action selector cannot establish that the trained network makes better decisions.

All these pilots share one initialization. A choice for a new independent study must be written down before evaluating that study.
