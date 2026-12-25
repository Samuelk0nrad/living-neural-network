# Which prediction errors most affect a decision?

Recorded 23 December 2026 after the first seven action pilots on native bodies and a first test of BX on **newly generated practice worlds**. We had not run CU–DD, measured their native starts or compared the derivative pilots on native bodies. This is a new development comparison. The [earlier tests](effect-design.md) keep their original definitions.

## What prompted this comparison?

Under the same parent W, training to estimate relative 160 ms effects (BO) raised gap-weighted action order on W's histories to 56.9% in fresh practice worlds. Increasing the weight on the squared difference error 64 times (BX) raised it to 71.1%. On no-lag and delayed native visits the earlier BO was at 46.9% and 53.1%. The six uniform alternatives often performed worse than the model's immediate command. Even BX would have lost 0.00064 in mean 160 ms reward on its own practice histories if it had followed the highest forecast. This measured one suspect component. It did not establish that the controller could use its forecasts.

We want to separate the amount of pressure to predict differences, the type of error, memory, motor communication and the way we weight information from the sensors. The motor interface and the number of learned parameters stay fixed. No policy is trained from the native test bodies. Each pilot continues W for the same 3,072 updates on the same full-rate stream as BO.

## What the network learns

Each training probe has three query commands. The first is the actual action. The other two are uniform draws. We already measure the real outcomes of all three, plus three separate references. Let **d** be the observed difference in mean reward over four 40 ms events between two queries and **z** be the forecast of the same difference. Both quantities use units of five times the reward. Average the losses over the three unordered pairs and all lives.

| Loss | Per-pair contribution |
| --- | --- |
| Standard | (z − d)² |
| Amplified | 64 × (z − d)² |
| Strong | 512 × (z − d)² |
| Order | 25.6 × abs(d) × log(1 + exp(−sign(d) × z / 0.1)) |

The fourth line asks for the correct order. The larger the measured cost of a wrong choice, the more it matters. At a tied forecast the derivative with respect to z equals −128d for both Amplified and Order. Order applies no pressure on an actual tie. It rewards getting a direction right without requiring the same precision in its magnitude. We retain the separate regression on each return and the other original losses. An increase in ordering accuracy may still come with bad calibration.

[Microsoft Research's RankNet](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/) uses a probabilistic pairwise objective. [Lazaric, Ghavamzadeh and Munos](https://www.jmlr.org/papers/volume17/10-364/10-364.pdf) study weighting policy errors by regret. [Farahmand](https://proceedings.neurips.cc/paper_files/paper/2011/hash/013d407166ec4fa56eb1e1f8cbe183b9-Abstract.html) analyzes how action gaps affect performance under finite actions. These motivate a controlled loss comparison. Their guarantees do not transfer to sampled continuous commands and a changing policy in partially observed worlds.

| History receiving forecast gradients | Private calls | Standard | Amplified | Strong | Order |
| --- | --- | --- | --- | --- | --- |
| Latest update | One | BO | BX | DD | DC |
| Latest update | Two | CO | CE | CY | CW |
| Full training history | One | CN in the [credit test](credit-design.md) | CU | — | — |
| Full training history | Two | CP | CV | CZ | CX |

DA and DB combine CV with [sensitivity-weighted sensing](effect-design.md). DA pairs the weights with their own life. DB gives each life another life's weights. W measures the start and CM gives the effect of practicing solely for motor reward. The second call lets the motors' proposed values interact on the private state, as in the [coupling experiment](coupling-design.md). There is no second network, decision gate or extra inference step in the actual controller.

## Measurements

On the seven primary bodies and four additional ones use 16 new starts beginning at 334000, real readings every 40 ms, 20 s visits and both lags. Use the same starts for questions on W’s histories, including whether the forecasts would outperform W’s direct motor decisions. Use separate starts 335000–335015 for small changes to each model’s own command. Examine 160 ms ordering, mean error in predicted advantage, actual reward, additional bodies, failures, sensor substitution, motor interactions and the largest-forecast diagnostic. A change to the loss has to help the network itself act better to count as a control improvement.

### Does the problem arise during learning or transfer?

Use a fresh CPU draw for each of the eight layout slots in the training curriculum, seeds 745100–745107. Keep duplicate slots with separate draws, the same horizon of 64 physical events and 48 lives per layout. Test every eight events including the initial decision, giving 3,072 questions per method. Preserve the full price, body, delay, motor-noise and command distributions. Add one independent command after drawing all five alternatives to match the seven-way native test.

For each query re-close the next four physical events with genuine readings and common random numbers. Verify the branch for the command actually sent against the real continuation. All computation here uses float32 on CPU. Record the results when the reader drives and again on the exact W trajectories. Keep those histories identical across all readers. Report pre-action order separately from later order. Use the same models when checking new bodies and include 40, 80, 120 and 160 ms cumulative outcomes. The practice and native tests have **different** histories, mechanics, lag distributions and episode lengths. A drop in performance between them does not by itself identify which distributional difference caused the drop.

The first exploratory look included W and BM–BX on these practice seeds. Subsequent comparisons reuse those seeds to preserve pairing. They are development evidence. No private selection procedure is deployed.
