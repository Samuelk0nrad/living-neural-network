# Reproduce the Round 6 studies

Run from the repository root with the locked environment. The studies
use CPU NumPy. They need no downloads of training data. The simulator
generates the training and test visits locally. The commands below use
four worker processes. Choose a suitable value for `workers`.

```sh
uv sync --locked
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
workers=4
out=lab/.cache/round6-repeat
mkdir -p "$out"
data=research/round-6/data
```

Python 3.13 and NumPy 2.5.5 were used here. Deterministic seeds and
a fixed ordering make exact local comparisons possible. A different
numerical library or hardware can change a near-tied decision and all
subsequent observations. The stored JSONs include the NumPy version.
The [feedback audit](feedback-audit.md) checks its 312 second-half goal
scores against the original adaptive development records.

## Verify the published measurements without retraining

```sh
for report in transfer_results practice_results timing_results latency_results \
  control_choice control_results checkpoint_results motion_choice motion_results \
  file_results refinement_choice window_choice adaptive_choice adaptive_results \
  history_results replanning_results experience_choice pair_results branch_choice report
do
  .venv/bin/python -W error -m "lab.continual.$report" --check || exit 1
done
.venv/bin/python -W error -m unittest discover -s lab/tests
node --test lab/tests/*.mjs
.venv/bin/python -W error -m lab.continual.offline
```

The tests compare the [immediate planning table](planning.md) with its
[calculation](../../lab/continual/planning_check.py). The report check
reads the original trial files and rebuilds the combined dashboard
in memory. The final command creates `lab/.cache/living-lab.html`,
a standalone copy of the charts and notes. Live simulations need the
[local Python server](../round-5/live.md).

## Retrain and replay the primary tests

The first seven study commands train from scratch and write named checkpoints
under the scratch directory. The old fixed live comparison in the first
study reads the [Round 5 model](../round-5/reproduce.md). Practice uses
the previously chosen coefficient in [the saved scale study](./data/scale-selection.json).
No command below chooses new hyperparameters on the test trials.

```sh
repeat_study() {
  module="$1"
  name="$2"
  shift 2
  .venv/bin/python -W error -m "lab.continual.$module" --jobs "$workers" \
    --output "$out/$name.json" "$@" &&
    cmp "$out/$name.json" "$data/$name.json"
}
repeat_study transfer_check confirmation --archives "$out/transfer"
repeat_study planning_check planning-check --archives "$out/planning"
repeat_study practice_check practice-check --archives "$out/practice"
repeat_study timing_check timing-check --archives "$out/timing"
repeat_study latency_check latency-check --archives "$out/latency"
repeat_study control_check control-check --archives "$out/control"
repeat_study motion_check motion-check --archives "$out/motion"
repeat_study wheel_balance wheel-balance --archives "$out/motion"
repeat_study checkpoint_trials checkpoint-trials
repeat_study file_trials file-confirmation --confirm
repeat_study adaptive_check adaptive-check
repeat_study history_check history-check --archives "$out/history"
```

The seven training comparisons reserve a fresh group of 12 initializations each.
We independently regenerated all 252 training files and all seven sets
of visits on this machine. Every file matched byte for byte.
Separate commands count time upright on the wheel and evaluate
the released files without retraining. We independently reproduced the
wheel, both fixed-file comparisons and the adaptive reward record.
The final `history_check` command trains a further twelve files once
and applies both reward estimators to the same file within each pair.
All twelve of these networks and the full comparison matched on
repeating the experiment. That brings the total to 264 regenerated
training files in the eight comparisons.
Each training comparison uses eight starts per body per initialization. Evaluation
uses the same start for every controller within that group. Treat
results from different groups as separate comparisons. The seven
main bodies have equal weight. Additional mechanisms are always
reported separately.

| Test | Training seeds | Visit seeds | Trained files | What the live example uses |
| --- | --- | --- | ---: | --- |
| [Transfer](protocol.md) | 360–371 | 46000–46095 | 60 | reach-zero-360, scheduled exploration |
| [Planning](planning-protocol.md) | 380–391 | 48000–48095 | 12 | reach-zero-380, immediate or scheduled |
| [Practice](practice-protocol.md) | 400–411 | 50000–50095 | 48 | base, practice, matched or random at 400 |
| [Timing](timing-protocol.md) | 420–431 | 52000–52095 | 24 | four or five ticks at 420 |
| [Motor delay](latency-protocol.md) | 440–451 | 54000–54095 | 60 | five timing distributions at 440 |
| [Control](control-protocol.md) | 460–471 | 56000–56095 | 24 | scaled and uniform at 80 ms, immediate at 100 ms |
| [Live files](checkpoints-protocol.md) | 460 and 380 | 58000–58095 | 0 | released 80 ms and 100 ms files |
| [Motion](motion-protocol.md) | 480–491 | 60000–60095 | 24 | two versions of the 80 ms model at 480 |
| [Choosing a file](selection-protocol.md) | 340–345 and 460 | 61000–61015 | 0 | common starts for selection only |
| [Testing the file](file-results.md) | 341, 460 and 380 | 62000–62095 | 0 | 341 paired with 460 or 380 |
| [Adaptive reward fit](adaptive-protocol.md) | 341 and 460 | 66000–66095 | 0 | adaptive 341 paired with fixed 341 or 460 |
| [Feedback after retraining](history-protocol.md) | 520–531 | 68000–68095 | 12 | no model selected from this test |

The examples for the first seven training comparisons use the first
fit and first start. The example for the selected file uses the chosen
fit and first independent start.
The same numeric weights can serve several policies. For example, the
two planning policies differ only in which steps the exploration
schedule overrides. The [viewer registry](../../lab/watch/experiment.py)
restores calibration and scheduling separately from the arrays.
A file is never silently selected for having the best test reward.

The timing, latency and control runners can split training from
evaluation with `--train-only` followed by `--reuse`. Use them only
with your own archive from that exact training run. Start with a
new folder for an independent reproduction. The commands above
always retrain and remeasure.

## Recorded checksums

Run `sha256sum` on the files in `research/round-6/data`. The primary
JSON files contain complete visit summaries, including crashes and
negative results. They do not store every rendered pose.

```text
8adcecdab76e0b1afa1b1ee88b6936f28f61e04b6b3a72be6f8093f9c6650b00  confirmation.json
8ca17a206195accdb85a5a311f6df45bb7f861dfb9bb79f49d5d91a15d7fea96  planning-check.json
03db1faa524c9dcd51dc68c19acdd3a6760f6027322beec64c21f317faeb773f  practice-check.json
32018f3cdc57107c182d3cc0711138f527373f9a7f51f088d9f90d41a20af6b7  timing-check.json
29155c6099c3e837a93f0e3a4be8a9add7a3bfbca77604cfe8d36d10464d15b9  latency-check.json
8144c0150bdb5c19a4e11425eb77ee78873b723015965123f79f927930fd09b5  control-check.json
233a3a9f2b8e87f6c8f0bb2b20eb8b3b413939b28316fc0db7a51303ac57aa0a  checkpoint-trials.json
542c4f2da5a2c2c95abdfb8e35182bcf2cef8354d708454d395b446647f242d6  motion-check.json
b235342db35a52b9d117588bdbb7adc4bd66940282167e90631cbd30447fba91  wheel-balance.json
a562518ff6dc8bb05895ce94c9bf34a5c545203b2ff6e0c2be263ae0656aaa1e  file-selection.json
b452823d9a8bb1176167b0629ca131b24c43f4575886e940616d4680fdd32c75  file-confirmation.json
bc96ffa6453253a08854d05a6189cb2285cb09fcfc54a055b0e44908277decbd  adaptive-check.json
b69884d0d9eb19cba3e1935e4045b50c57bb3bcfa42663cccbcdb1643ed902db  history-check.json
8f4c61414493d4ae070f08a3e6c34935e24166caf08076091254d676e74b9fe6  replanning.json
51037732a4358924606cdef6fd1b6268695fdf3aa2e94aebc1551d7ff01ffc30  averaged.json
fffa0963276f1289988ca2abf94799cad512a3ec1c1c8703ede043dbbe71e299  disturbance-training.json
0497476780bce6d845bdd985ecbbef1200babe9658d168127b1fb0ffe15f4239  reward-shape.json
4ce70650392961fa21ac58d0b126caf1e218987cb9bde7f00eedc5f3eb20f38f  second-action.json
1ac851507d9d0b68f54a0f24b8dc317410e6368f4e4c542c57f490849e0c8014  pair-audit.json
60ee3b732b0918bff3064d65a431a2e5c4e2725bc01106b9f3e3467856c72d67  branch-training.json
```

## Rerun model selection

The following commands use the same `repeat_study` helper. They use
the development or selection trials. None of these trials goes into
the confirmation averages. The [search record](search.md) lists the
unsuccessful alternatives too.

```sh
repeat_study screen reference
repeat_study horizon_search training-horizon
repeat_study horizon_search planning-horizon --planning
repeat_study selection selection
repeat_study selection extra --extra --archives "$out/extra"
repeat_study selection mix --mix
repeat_study selection penalties --penalties
repeat_study planning_schedule planning-schedule --archives "$out/extra"
repeat_study delayed_effect delayed --archives "$out/delayed"
repeat_study delayed_effect delayed-selection --selection
repeat_study adaptation_selection adaptation-selection --source "$out/extra" --archives "$out/adapt"
repeat_study command_scale scale-middle --middle --from-cache "$out/delayed"
repeat_study adaptation_selection scale-selection --source "$out/extra" --archives "$out/adapt" --scales "$out/scale-middle.json"
repeat_study refreshed_training refreshed-training --source "$out/extra" --archives "$out/refresh"
repeat_study command_interval command-interval --archives "$out/delayed"
repeat_study interval_training interval-training
repeat_study interval_training interval-selection --selection
repeat_study latency_training latency-training
repeat_study latency_selection latency-selection --archives "$out/latency-selection"
repeat_study delay_calibration delay-calibration --archives "$out/latency-selection"
repeat_study proposal_sampling proposal-sampling --archives "$out/latency-selection"
repeat_study control_selection control-selection --archives "$out/latency-selection"
repeat_study motion_study motor-geometry --geometry
repeat_study motion_study motion-development
repeat_study motion_study motion-selection --select
repeat_study averaged_training averaging --verify-against "$out/latency-selection"
repeat_study forecast_feedback forecast-feedback --archives "$out/forecast-feedback" --verify-against "$out/latency-selection"
repeat_study scale_current current-budget --archives "$out/current-budget" --reference "$out/latency-selection"
repeat_study file_trials file-selection --archives "$out/latency-selection"
repeat_study command_history command-history --archives "$out/command-history"
repeat_study unstable_training unstable-training --archives "$out/instability"
repeat_study train_penalty train-penalty --archives "$out/train-penalty" --reference "$out/latency-selection"
repeat_study reward_window reward-window --archives "$out/latency-selection"
repeat_study adaptive_reward adaptive-reward --archives "$out/latency-selection"
repeat_study feedback_audit feedback-audit --archives "$out/latency-selection"
repeat_study replanning_audit replanning
repeat_study replanning_audit averaged --averaged
repeat_study disturbance_training disturbance-training --archives "$out/disturbance"
repeat_study reward_shape reward-shape --archives "$out/reward-shape"
repeat_study second_action second-action --archives "$out/second-action"
repeat_study pair_audit pair-audit
repeat_study branch_training branch-training --archives "$out/teacher"
```

The [one-command audit](replanning.md) and [averaging test](averaged.md)
each use 1,408 recorded states at ordinary timing. These use the two
released files, with no fitting. Use the same version of NumPy for
exact comparisons. They are separate diagnostics on starts 61000–61015
and 70000–70015 and have no influence on checkpoint choice. Both
sets of complete records were rerun and matched byte for byte.
The [command versus zero study](pair-audit.md) uses 74000–74063 at
two timings and reports the comparison on different future menus.
All 1,408 visits and 11,264 paired comparisons matched in a second
run. The [training study](branch-choice.md) generates its own
examples with the frozen 460 file on separate synthetic worlds.
The `--archives` folder stores 24 sets of generated examples, an
`examples.json` manifest and the resulting weights. To repeat training
without recollecting observations, keep those files and add
`--reuse-examples` to the last command. It verifies all digests.
Each of the 48 trials here is a separate fit. An independent rerun
matched the bytes of all 24 sets of generated examples, all 48 weight
archives and the complete saved trial records. The six baseline fits
reproduced the earlier weights and scores. The six fits with four
times as many short episodes also matched a separate implementation.
The [experience comparison](experience-choice.md) checks all nine
training changes against the same matched reference. All three groups
of six reference files had the same digests as the earlier runs.

Selection groups 340–345 are reused across ideas. The first four
selection files cover 23, 16, 10 and 14 complete training and
calibration configurations. A changed average on these visits only
nominates a candidate. The [original choice](choice.md) describes the
tradeoff between nominal reward and responding to changed goals.

## Verify recorded weights and timings

The [capacity study](capacity.md) also records CPU times. Compare all
inputs and all outcomes after excluding elapsed times. With six
initializations this compares 48 complete evaluations.

```sh
.venv/bin/python -W error -m lab.continual.capacity --jobs "$workers" \
  --archives "$out/capacity" --verify-against "$out/latency-selection" \
  --output "$out/capacity.json"
.venv/bin/python - "$data/capacity.json" "$out/capacity.json" <<'PY'
import json
import sys
from pathlib import Path

def measurements(path):
    data = json.loads(Path(path).read_text())
    for row in data["runs"]:
        del row["fit_cpu_s"], row["assessment_cpu_s"]
    for entry in data["choice_cost"]:
        del entry["us_per_choice"]
    return data

assert measurements(sys.argv[1]) == measurements(sys.argv[2])
PY
```

Run the comparison below after running both sections. In particular,
fit 341 is generated by `latency_selection`. Its two live configurations
use the same arrays. We also independently reran the [42 motor-history
models](command-history.md) and matched all 42 files and measurements.

For each saved file, locate the corresponding regenerated weights
and compare them. This is separate from checking the visit summaries.

```sh
for file in research/round-6/*.npz
do
  copy=$(find "$out" -name "$(basename "$file")" -print -quit)
  cmp "$file" "$copy" || exit 1
done
```

## Other development records

The [pilot runner](./pilots/README.md) rebuilds 44 checkpoints and
compares 221 archived pilot rows to eight decimal places. The full
experiment data use unrounded visit summaries. Separate notes include
commands for [goal generation](diverse-training.md),
[alternative futures](rank-training.md), [recent feedback](context-learning.md),
[command rankings](decision-horizon.md), [averaged commands](soft-planning.md),
[ensembles](ensemble-planning.md), [action cost](command-scale.md),
[self-directed practice](closed-loop-training.md) and
[refitting the action cost at 80 ms](timed-cost.md). The [rover
diagnostic](rover.md) reuses the latency selection checkpoints.
The [recorded motor forecasts](recordings.md) use three fixed
live files and an external archive. Only that optional check
requires the motor recordings.
