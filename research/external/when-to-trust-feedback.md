# When should a controller trust recent feedback?

Research note, 22 December 2026 · [Round 9 results](../round-9/README.md) · [Frozen comparison](../round-9/deployment.md)

**Teach the model to estimate whether a correction will improve the next decision.** A surprising reward sometimes contains useful evidence. It can also be an outlier, a consequence of an incorrectly predicted movement, or a change that affects every command equally. Those cases call for different responses.

In a [replay of 16,896 decisions](#how-much-can-better-judgment-recover), a more accurate reward forecast accompanied 95% of the harmful action changes on the seven main bodies. Comparing recent errors reduced missed reward, but the benefit survived shuffling the decisions about when to adapt. The crucial question is whether the evidence changes **which action is worth taking**, and by how much. The best next test is to train this judgment in the existing model, then evaluate it on both misleading feedback and real changes.

[Human evidence](#surprise-can-call-for-opposite-responses) · [Learning to adapt](#the-response-can-be-learned) · [Test using past observations](#what-can-the-controller-infer-from-its-own-experience) · [Experiment design](#the-next-experiment-i-recommend)

## What the literature adds

### Surprise can call for opposite responses

In [Nassar, Bruckner and Frank, eLife 2019](https://ski.clps.brown.edu/papers/NassarP3_eLife.pdf), people predicted where a hidden cannon would fire. In one condition the aim occasionally jumped. In another the cannon occasionally fired a stray shot. Participants generally shifted their next prediction **more** after surprising evidence of a jump and **less** after a likely stray shot. They had experience with the two conditions. A controller facing an unknown mixture has a harder problem.

[Piray and Daw, Nature Communications 2024](https://www.princeton.edu/~ndaw/pd24.pdf) varied both changes in the hidden signal and noise in individual observations. Both can increase prediction error. Their time patterns differed, and participants showed some ability to distinguish them, with considerable individual variation.

**Implication.** Include pairs of simulated histories with the same initial surprise. In one, only the reported reward is corrupted once. In the other, the goal changes and stays changed. If everything observable is identical, the controller should have the same belief at that point. Measure how it responds as distinguishing evidence arrives. Never give it the event type or a countdown.

### The response can be learned

[Wang and colleagues, Nature Neuroscience 2018, Fig. 3](https://www.nature.com/articles/s41593-018-0147-8) trained a recurrent network on reward schedules with differing rates of change. With its weights fixed at evaluation, it learned faster during more volatile periods. This is a useful example of **meta-learning**. Training shapes the way a network uses new experience. The experiment involved two choices and offers no direct proof of generalization to robots.

[Nagabandi and colleagues, ICLR 2019](https://arxiv.org/abs/1803.11347) used recent transitions for adaptation and subsequent transitions to judge it. They tested the method on a real legged robot under changes including a missing leg and a payload. Their adaptation addressed dynamics. For our question, the transferable part is the **order of evidence**. Fit using the past, then judge the update on what happens next.

### Some observations tell us very little about a change

[Harrison, Sharma and Pavone, ALPaCA 2018](https://arxiv.org/abs/1807.08912) learned features and a distribution over regression weights offline. Online observations refined that distribution. Our shared features and temporary regression have a similar shape. Our current score is a point estimate, so its correction size cannot be read as a calibrated probability.

[Harrison and colleagues, MOCA, NeurIPS 2020, Fig. 3](https://proceedings.neurips.cc/paper/2020/file/cc3f5463bc4d26bc38eadc8bcffbc654-Paper.pdf) kept several possible lengths of relevant history and updated their weights as observations arrived. Their switching reward experiment is especially useful here. Only some states revealed a change. The method beat sliding windows when changes were infrequent. As changes became frequent, the advantage disappeared.

**Implication.** Track time since the first *informative* observation as well as time since the actual switch. For example, a goal can move to the opposite side while the body sits at the center. A reward based only on distance can be identical until the body moves. Switching sooner in every case would be a poor objective.

### Evaluate the action the update causes

[Lambert and colleagues, L4DC 2020](https://proceedings.mlr.press/v120/lambert20a.html) found that better next-state prediction likelihood did not consistently imply better control. Their study concerned dynamics. Our archived reward forecasts below give a related example in the scorer.

[Lazaric, Ghavamzadeh and Munos, JMLR 2016](https://jmlr.org/papers/v17/10-364.html) analyzed policy improvement that charges a mistake according to the value lost by making it. For our simulator, a tiny loss from swapping nearly equivalent commands deserves less weight than a switch that triggers a fall. We can measure conditional differences with copies of the world during training. A short simulated return remains an approximation to long-term value.

[Mao and Zhang, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/85db52cc08c5e00cfb1d216b1c85ba35-Paper-Conference.pdf) used estimated returns to choose between a policy trained on recent experience and a slower policy trained across tasks. Their simulated control experiments support testing the value of adaptation. They used separate policies, replay and resets. Their results cannot establish that the selector alone will help us. We can first compare two scores the existing network already computes.

A recent [December 2026 preprint by Jiuqi Wang and colleagues, Fig. 2](https://arxiv.org/abs/2612.16519) separated missed changes from interference by old observations. They compared raw history, history with accurate change cues, and a fresh history after a change. They tested language models in small decision problems. The useful idea for us is the diagnostic comparison. An evaluation-only reset of reward history could reveal how much damage stale evidence causes while leaving movement history intact.

## What our evidence changes

The [current estimator](../../lab/continual/adaptive_reward.py) already uses two temporarily withheld outcomes to compare eight recent rewards with sixteen. It also [scales the correction](../../lab/continual/context_learning.py) using agreement between the initial prediction and observed rewards. Both estimates can be poor even if one beats the other.

- [Round 6](../round-6/pilots/README.md) already tried learning a correction weight from summaries of the history, including losses on pairs of commands. [Its feedback audit](../round-6/feedback-audit.md) showed that the timing of the 8/16 mix mattered, while the shorter estimate was more accurate immediately after a reversal.
- [Round 7](../round-7/memory.md) learned weights for individual historical observations. Attention over eighteen observations lost to the adaptive baseline in all six paired fits at each of the two motor timings.
- [Round 9](../round-9/deployment.md) held twelve sets of weights fixed. Dropping the correction reduced missed reward by 9.6% on 10,752 common choices. Those histories came from the live rule. When each model drove independently, dropping the correction lowered ordinary reward, raised reward with a 40 ms delay, and took reward after a target reversal from +0.38281 to −0.11578. No single setting won across conditions.

### A revealing pair of decisions

I re-read the [saved inspector records](../../lab/watch/static/study.json) for Original, fit 900, rover start 140000 with 40 ms motor delay. Each row uses the same past, the same movement forecasts and the same 21 commands for both estimates. The simulator measured the outcome of holding each command for 160 ms. Command numbers start at one.

| Decision | Reward forecast RMSE, prior → corrected | Chosen command | Best measured | Missed reward, prior → corrected |
| --- | ---: | ---: | ---: | ---: |
| 64 | 0.2641 → 0.0127 | 2 → 5 | 17 | 0.01574 → 0.00273 |
| 128 | 0.2571 → 0.0495 | 2 → 20 | 15 | 0.00942 → 0.01920 |

The correction made both sets of predicted rewards closer to their measured values. At 128 it also persuaded the controller to take a worse action. An offset common to every command can reduce prediction error substantially while leaving all their rankings unchanged.

**A single mixing weight has a limit.** At decision 128, command 2 outranked 15 both before correction (0.06890 versus 0.06078) and after correction (0.28296 versus 0.26919). Every blend between those two rankings keeps 2 above 15. At decision 64, command 5 similarly rules out 17. An intermediate blend can still select a third action. At decision 64, half the correction selects 21.

These examples were selected to show opposite outcomes. Across all 32 archived inspector situations for Original, the correction left the chosen command unchanged in 25, helped once and hurt six times. These situations reuse a few visits from two different studies. They cannot estimate how often feedback helps across the full population. They are separate from the 10,752-choice comparison.

**Reproduction.** For each entry in `research.rewardExamples`, use both `trials` and `delayed` and select the observer named by `driver`. Average its `adaptation.prior` and `rewards` over the two predicted steps for each command. Average the outer `rewards` in the same way for measured values. Pick the largest predicted mean, using the first command on a tie. Missed reward is the best measured mean minus the chosen command's measured mean. The RMSE above uses absolute command means. The [standard action-effect metric](../../lab/continual/attention/command_audit.py) subtracts the zero command first and answers a different question.

## How much can better judgment recover?

I replayed the [frozen deployment comparison](../round-9/deployment-protocol.md) using the twelve Original networks, seeds 980–991, at commit `5f5a2d7`. This is a retrospective analysis. The networks, ordinary goals, starts, and histories already appeared in Round 9. These are research models. Fit 460 remains the viewer default.

The current rule drove 2,112 visits across eleven bodies and two motor timings. At each of eight checkpoints per visit, both estimates had the same history, motion forecasts and 19 or 21 candidate commands. The replay matched the stored visit fingerprints and all ten archived measures for both estimates at every reported checkpoint, averaged over the same eight starts per fit, body and timing. The 16,896 decisions share histories and weights. The study has twelve independent training seeds.

### What went wrong

On the seven main bodies, feedback left 7,289 commands unchanged and switched 495 to an equally good alternative. It helped 1,496 times and hurt 1,472 times. **A loss averaged 0.05481 reward and a gain averaged 0.03705.** An average harmful switch cost 48% more than an average helpful switch saved.

The raw reward forecast improved on **1,392 of the 1,472 harmful switches** (94.6%). It also improved on 1,428 of the 1,496 helpful switches (95.5%). A reduction in raw mean squared error distinguished helpful and harmful switches poorly here.

### What hindsight can tell us

The table shows mean missed reward over the next 160 ms, relative to the best command in each menu. Lower is better. The four extra mechanisms were excluded from training and have a different reward scale. Compare within each column.

| Which command to take | Seven bodies, 10,752 choices | Four extra, 6,144 choices |
| --- | ---: | ---: |
| Current corrected score (Live) | 0.024564 | 0.005921 |
| Initial score (prior) | 0.022216 | 0.004290 |
| Hindsight · prefer the forecast with lower raw error | 0.024397 | 0.005872 |
| Hindsight · prefer the forecast with lower centered error | 0.018948 | 0.004188 |
| Hindsight · pick the better of the two proposed commands | 0.017060 | 0.003842 |
| Hindsight · pick the best command reachable by any blend | 0.015874 | 0.003708 |

Each hindsight row uses simulator outcomes that are unavailable during a live decision. The two error rules use mean squared error over the commands' two-step means and take the winning forecast's favorite command. Centering first subtracts each vector’s own average across commands, removing the offset that all actions share. On the main bodies the two rules reduced missed reward relative to Live by **0.7% and 22.9%** respectively. This shows the importance of relative values when outcomes are known. It does not show that they can be reliably inferred from the past.

For the last row, let each command score be `(1 − w) × prior + w × Live` for one common weight between 0 and 1. Find every command that can beat all the others for at least one such weight, with ties going to the first command. Of these, pick the one with the highest measured reward. Exact comparisons of the binary floating-point inputs and an independent calculation of the upper envelope agreed on all 16,896 menus.

- Perfectly choosing between just the two proposed commands would reduce missed reward by **30.55% relative to Live**, or 23.2% relative to the stronger prior baseline. That captures 86% of the possible improvement over Live from any such blend on the main bodies and 94% on the four extra mechanisms.
- A perfect blend would reduce missed reward by at most **35.4% relative to Live** on the main bodies. Even then, 5,723 of 10,752 menus have no weight that selects a best command. The reaching arm accounts for 81.5% of the potential gain over the prior, so a pooled result can exaggerate the breadth of an improvement.
- This ceiling only covers the same two score vectors and fixed histories. Different training can change which commands are reachable. These forks say nothing definitive about a hidden reversal or about the reward a policy would accumulate by steering itself.

### What can the controller infer from its own experience?

At each checkpoint I reconstructed forecasts for the last eight **completed** commands. This uses the controller's existing eight-step motion window as a simple baseline. For each completed command, I restored only its preceding history and held the reward fit fixed. I compared the prior and correction in two ways. The first scored the predicted next sensor readings. The second scored the actual next readings under that same frozen fit, which removes movement forecast error from this comparison. Both used the observed reward as the label. Neither saw the outcome of the pending decision.

For each rule, choose whichever forecast had lower mean squared error over those eight observations. Break ties in favor of the prior. Centering now subtracts each forecast's average error **over time**. This differs from centering across alternative commands from a single state. Only the latter requires hidden outcomes.

| Evidence from earlier actions | Seven bodies | Four extra |
| --- | ---: | ---: |
| Predicted readings, raw error | 0.024552 | 0.005910 |
| Actual readings, raw error | 0.024446 | 0.005895 |
| Predicted readings, centered error | 0.023320 | 0.004901 |
| Actual readings, centered error | 0.023293 | 0.004899 |

On the main bodies the first rule used the correction on 84% of decisions and reduced missed reward by only 0.05% relative to Live. Centering lowered use of the correction to 52% and reduced missed reward by 5.1%. The same centered rule still missed 5.0% more reward than the prior on those bodies and 14.2% more on the four extra mechanisms. Using measured readings in place of predicted readings made little difference here.

**Did the timing add value?** I calculated the exact mean over all ways to reassign each rule's trust decisions among eight starts at the same checkpoint, holding the body, training seed and motor delay fixed. This preserves how often the correction is used in each group while breaking its link to the current visit. For example, when a rule used the correction on two of eight starts, the shuffled result on each start is one quarter of its corrected cost plus three quarters of its prior cost.

For the centered rule using predicted readings, this control missed **0.023088** reward on the main bodies. The real assignment missed **0.023320**. It beat the shuffle on only 4 of 12 training seeds. On the extra mechanisms the sign reversed slightly, with 0.004920 shuffled versus 0.004901 real and 8 of 12 seeds favoring the real assignment. Even the shuffled rule beat Live on average in both groups. These descriptive results provide little evidence that the recent error comparison consistently identified which visits needed feedback. The reassignment is an evaluation control that uses other visits.

This comparison uses past information for each actual choice, but the original driver still determined those histories. The rules have yet to steer themselves in a full visit. A rapid response to a changed goal could still be valuable, as the [separate reversal test](../round-9/deployment.md#whole-visits-and-response-to-feedback) illustrates. Test this directly before changing the live controller.

## The next experiment I recommend

The recommendation below predates training. See [Round 10](../round-10/README.md) for what happened, including the [indistinguishable histories](../round-10/twins.md) and [independent repeat](../round-10/replication.md).

1. **Start with the two commands.** Train the shared estimator to predict the expected reward difference between following its correction and keeping its initial choice. When they agree, the immediate value of switching is zero. When they disagree, copy the same simulator state, execute both and measure the difference. Compare a loss on this signed difference with a binary win or loss label. A very costly mistake should count more than changing between near ties. Use only simulated training data for these labels.
2. **Use information available at decision time.** Keep the base model fixed in the first test. Use the past sequence of errors, how much the scores disagree about the current actions, and the margin separating the leading commands. Compare with time-shuffled evidence. Use one rule across bodies. An estimate of recent accuracy is an input to test, never a label for which action to take. In a joint follow-up, protect the original learning signal. In the [Round 9 calibration study](../round-9/calibration.md), stopping gradients through two calibration values removed 88% of the extra error caused by training through the full live rule.
3. **Match the decision horizon.** Compare holding each command for 160 ms with taking it for 80 ms and then replanning under the same continuation policy in each copy. Include longer follow-ups. A command that reveals which goal changed could lose immediate reward and win over several steps. At deployment the model observes only its own action's outcome.
4. **Try to falsify the idea.** Pair steady goals, single bad rewards, noisy stretches, persistent reversals at unpredictable times, gradual drift, and motor changes with a fixed goal. Reserve new bodies and combinations of changes. Include histories visited by each policy. An [offline meta-RL study](https://proceedings.neurips.cc/paper_files/paper/2021/file/248024541dbda1d3fd75fe49d1a4df4d-Paper.pdf) shows why the visited states and actions determine what can be inferred. Measure false reactions, recovery after informative evidence, missed reward, 20-second return, transfer and failures independently.

Compare against the unchanged live rule, the initial prediction alone, Fit cross, the best fixed blend selected on separate development data and a running comparison of both forecasts on completed observations. [Herbster and Warmuth’s fixed-share approach](https://mwarmuth.bitbucket.io/pubs/J39.pdf) motivates a further control that smoothly reweights predictors over time. Its prediction guarantees do not establish closed-loop driving performance. Use the same history and compute budgets. Report results per body, by training seed and with the reaching arm excluded.

A useful rule should beat both a fixed mixture and a shuffle that preserves its average use of feedback. If it cannot, check which changes were observable. If both forecasts repeatedly rank the best action below another, improve **relative command scores** within the same network. Preserve the [decision and full-visit requirements](../round-9/protocol.md). At the time of this recommendation no new model had been trained or selected.

## Reproduce the replay

The computation uses only the CPU with the twelve trained Original files under `lab/.cache/r9/replication/original/`. These caches are local. A fresh checkout needs the [Round 9 setup and training environment](../round-9/reproduce.md#train-one-pair) to regenerate them. After that setup, the relevant training command is `"$gpu" -W error -m lab.continual.adaptation.study train --cohort replication --cases original --resume`. Exact agreement with the saved weights and replay requires matching numerical results. The [archived comparison](../round-9/deployment.md) remains readable without the caches.

From the repository root, extract the listing below into a temporary directory and run it using the project environment. The script checks the archived fingerprints and measurements before printing the aggregates. It never writes model files.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
folder=$(mktemp -d)
sed -n '/^```python$/,/^```$/p' research/external/when-to-trust-feedback.md | sed '1d;$d' > "$folder/reproduce.py"
.venv/bin/python -W error "$folder/reproduce.py"
```

<details>
<summary>Show the Python replay and scoring code</summary>

```python
"""Read the two frozen score vectors at each of the original Round 9 forks."""

from __future__ import annotations

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import numpy as np

from lab.continual import motion_check, screen
from lab.continual.adaptation import deployment as D
from lab.continual.attention import command_audit
from lab.continual.attention import transfer_audit as ta
from lab.continual.decisions import audit

NAMES = ("original", "prior")


def previous(net, seen, actions):
    """Compare past errors using only the actual command stream."""
    assert len(actions) >= 8
    errors = []
    for t in range(len(actions) - 8, len(actions)):
        obj = ta._restore(net, seen[: t + 1], actions[:t])
        fit = net.adjust(obj.memory[-net.reward_window :], obj.past)
        valid = obj.memory[-net.history :, -1]
        forecast = seen[t, :-1] + net.dynamics.predict(obj.past, actions[t : t + 1], valid=valid)[0]
        # The second row evaluates the frozen fit at the next actual sensors.
        readings = np.stack((forecast, seen[t + 1, :-1]))
        prior = net._features(readings, fit[2])[0]
        live = net.score(readings, fit)
        errors.append(np.stack((prior, live)) - seen[t + 1, -1])
    err = np.array(errors)
    raw = (err**2).mean(axis=0)
    centered = ((err - err.mean(axis=0)) ** 2).mean(axis=0)
    return dict(
        zip(
            ("past_forecast", "past_sensor", "past_forecast_centered", "past_sensor_centered"),
            [*(raw[1] < raw[0]), *(centered[1] < centered[0])],
            strict=True,
        )
    )


def inspect(models, owner, body, seen, actions, menus, targets, recent_failure, actual_command):
    menu, before = menus[0], seen[-1]
    obs = {}
    for name in NAMES:
        net = models[name]
        obj = ta._restore(net, seen, actions)
        x, fit = ta.forecast(obj, before, menu)
        reward = ta.score(net, fit, x)
        obs[name] = (x, reward, fit)
    assert np.array_equal(obs["original"][0], obs["prior"][0])
    x, live, fit = obs["original"]
    p = models["original"]._features(x, fit[2])[0]
    np.testing.assert_allclose(p, obs["prior"][1], rtol=0, atol=1e-14)
    p = obs["prior"][1]
    move = int(live.mean(1).argmax())
    assert np.array_equal(menu[move], actual_command)
    decisions = previous(models[owner], seen, actions)
    # From here on only the offline evaluator sees the outcomes.
    end, rewards, fails = ta.branches(body, menu)
    y = rewards.mean(1)
    regret = y.max() - y
    meas = []
    for key in NAMES:
        x, score, fit = obs[key]
        j = score.mean(1).argmax()
        ideal = ta.score(models[key], fit, end)
        row = command_audit.metrics(x - before[:-1], score, end - before[:-1], rewards)
        row.update(
            realized=y[j],
            endpoint_regret=regret[ideal.mean(1).argmax()],
            optimism=score[j].mean() - y[j],
            no_failure_regret=0 if fails.any() else regret[j],
        )
        meas.append([row[k] for k in audit.SCORES])
    return meas, (np.stack((p.mean(1), live.mean(1), y)), decisions), end[move, 0], rewards[move, 0]


def extract(run, indices):
    init, b = run["init"], run["body"]
    models = {}
    for case in NAMES:
        models[case], finger = D.controller(D.P, D.CACHE, init, case)
        assert finger == run["sha256"][case]
    factory = screen.body if b in screen.BODIES else motion_check.body
    results = []
    for di, delay in enumerate(audit.DELAYS):
        visits = []
        full = []
        start = len(results)
        for seed in run["seeds"]:
            visit, _, cells = ta.visit(
                models,
                "original",
                b,
                seed,
                delay,
                inspect=inspect,
                checks=audit.CHECKS,
                factory=factory,
            )
            visits.append(visit)
            full.append([c[0] for c in cells])
            for ci, (_, (arr, decisions)) in enumerate(cells):
                assert arr.shape == (3, 19 + (audit.CHECKS[ci] % 2) * 2)
                row = compare(*arr)
                for key, use_live in decisions.items():
                    row[key] = row["live" if use_live else "prior"]
                    row[key + "_uses_live"] = int(use_live)
                results.append(row)
        # Expected loss over uniform permutations of the eight starts.
        # Hold the checkpoint, training seed, body and timing fixed.
        for ci in range(len(audit.CHECKS)):
            group = results[start + ci :: len(audit.CHECKS)]
            assert len(group) == len(run["seeds"]) == 8
            for key in decisions:
                p = np.mean([r[key + "_uses_live"] for r in group])
                for r in group:
                    r[key + "_shuffled"] = p * r["live"] + (1 - p) * r["prior"]
        assert audit.fingerprint(visits) == run["rows"][di][0], (init, b, delay)
        measured = np.mean(full, axis=0)
        expected = np.asarray(run["rows"][di][2])[:, indices]
        np.testing.assert_array_equal(measured, expected)
    return init, b, results


def winners(p, q):
    # For 0 < w < 1 an affine predictor can win exactly when it beats every rival
    # at a common w. Require strict inequalities against lower indices.
    a, b = int(np.argmax(p)), int(np.argmax(q))
    if a == b:
        return {a}
    result = {a, b}
    vals = [float(v).as_integer_ratio() for v in itertools.chain(p, q)]
    scale = max(d for n, d in vals)
    z = [n * (scale // d) for n, d in vals]
    first, second = z[: len(p)], z[len(p) :]
    for i, (p_i, q_i) in enumerate(zip(first, second)):
        if i in result:
            continue
        lo, hi = 0, 1
        strict_lo = strict_hi = True
        for j, (p_j, q_j) in enumerate(zip(first, second)):
            if j == i:
                continue
            u, v = p_i - p_j, q_i - q_j
            if u <= 0 and v <= 0 and (u or v or j < i):
                break
            if u < 0 < v:
                left = Fraction(-u, v - u)
                if left > lo:
                    lo, strict_lo = left, j < i
                elif left == lo:
                    strict_lo |= j < i
            if v < 0 < u:
                right = Fraction(u, u - v)
                if right < hi:
                    hi, strict_hi = right, j < i
                elif right == hi:
                    strict_hi |= j < i
            if lo > hi or (lo == hi and (strict_lo or strict_hi)):
                break
        else:
            result.add(i)
    return result


def compare(p, q, y):
    i, j = int(np.argmax(p)), int(np.argmax(q))
    gap = y.max() - y
    delta = gap[j] - gap[i]

    def error(prediction, center):
        diff = prediction - y
        if center:
            diff = diff - diff.mean()
        return np.mean(diff**2)

    raw = error(q, False) < error(p, False)
    centered = error(q, True) < error(p, True)
    options = winners(p, q)
    return dict(
        prior=gap[i],
        live=gap[j],
        lower_raw_error=gap[j if raw else i],
        lower_centered_error=gap[j if centered else i],
        best_endpoint=min(gap[i], gap[j]),
        best_blend=min(gap[m] for m in options),
        reachable=int(min(gap[m] for m in options) == 0),
        same=int(i == j),
        unequal_tie=int(i != j and delta == 0),
        helped=int(delta < 0),
        hurt=int(delta > 0),
        helped_and_raw_better=int(delta < 0 and raw),
        hurt_and_raw_better=int(delta > 0 and raw),
        benefit=max(0.0, -delta),
        harm=max(0.0, delta),
    )


def main():
    archive = json.loads(D.SOURCE.read_text())
    D.measurements(archive)
    choices = archive["choices"]
    indices = [choices["observers"].index(name) for name in NAMES]
    batches = {"main": [], "transfer": []}
    arm = []
    per_fit = {"main": {}, "transfer": {}}
    with ProcessPoolExecutor(max_workers=12) as pool:
        for init, body, rows in pool.map(extract, choices["runs"], itertools.repeat(indices)):
            if body == "arm":
                arm.extend(rows)
            split = "main" if body in screen.BODIES else "transfer"
            batches[split].extend(rows)
            per_fit[split].setdefault(init, []).extend(rows)
    print(
        "Arm share of prior to best blend improvement",
        sum(x["prior"] - x["best_blend"] for x in arm)
        / sum(x["prior"] - x["best_blend"] for x in batches["main"]),
    )
    for name, batch in batches.items():
        assert len(batch) == (10752 if name == "main" else 6144)
        print(name, len(batch))
        assert len(per_fit[name]) == 12
        for key in batch[0]:
            values = [row[key] for row in batch]
            if key in ("benefit", "harm"):
                print(key, "when nonzero", np.mean([x for x in values if x > 0]))
            elif isinstance(values[0], int):
                print(key, sum(values))
            else:
                print(key, np.mean(values))
                if key.endswith("_shuffled"):
                    original = key.removesuffix("_shuffled")
                    for other in (key, "live", "prior"):
                        gains = [
                            np.mean([r[other] - r[original] for r in group])
                            for group in per_fit[name].values()
                        ]
                        print(original, "wins vs", other, sum(v > 0 for v in gains), "of 12")


if __name__ == "__main__":
    main()
```

</details>
