# Which mistakes cost the most reward?

Recorded on 23 December after the [single-parent comparison](selection.md), the first of twelve [independent action runs](consequence-design.md) and a review of [AD-WM](https://arxiv.org/abs/2609.30264). The first run of Amplified had improved gap-weighted action order but lost reward by following the highest forecast. This follow-up uses the existing seven-command measurements. It is exploratory and has no effect on training, eligibility or the live command.

## What makes the final decision difficult?

The motor output and six random alternatives yield 21 unordered pairs. Fifteen pairs compare two random commands. Getting many of these right can coexist with a mistake on the most valuable switch. For each of the three action series and each delay, evaluate all methods on the same Parent histories, then on their own histories. Use the realized reward over 160 ms with the corresponding actor back in control after the first command.

* Score **all pairs** by accuracy weighted by absolute reward differences. Then compare only the **actual best and runner-up** on each question, using the same weighting. A tied best result has zero weight. For several equally good runners-up, average across them before weighting the question. A tied forecast scores half. If all best results tie, report that there was no informative order.
* On every question keep just the two highest forecasts. If a forecast tie crosses the boundary, average uniformly over eligible pairs. The **shortlist loss** is the actual best of seven minus the best realized outcome among those two. The **final choice loss** is the latter outcome minus the outcome of taking the single highest forecast. Split any predicted tie for first evenly. Both losses are nonnegative in expectation and sum to the [original regret](breadth.md) against the best measured action. Give the normalized shortlist loss as well, dividing per question by its actual reward range with a floor of 10⁻⁸.
* Compare the best realized result among the two highest forecasts with retaining the initial direct action and a uniformly drawn alternative. The evaluator knows the outcomes on **both** sides of this comparison. Positive values mean the forecasts helped narrow the set even with that strong reference. A genuine gain from a decision still requires the separate comparison of the forecast's actual choice with the immediate command.

The two highest forecasts form an artificial shortlist for evaluation. This does not train inverse dynamics, change the amount of time allocated to any action or introduce a decision rule. The AD-WM study used many candidate **sequences** and a sampling planner. Our question concerns only a first command, and both the number of candidates and the distribution of alternatives differ. See [research notes](research.md).

Average over starts, measurement times and bodies for losses. For ordering, retain the planned gap weights in each training run and delay. Give the two delays equal weight for paired 95% descriptive intervals over twelve independent training blocks. No inferential test promotes a controller using these numbers. Rows share original training seeds.

[Measurements](shortlist.md) · [Questions about confidence](assessment.md) · [Full study](README.md)
