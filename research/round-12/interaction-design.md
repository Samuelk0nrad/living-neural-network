# Does the best move on one motor depend on another?

Recorded before collecting this diagnostic. For a fixed incoming history the single-call forecast receives each proposed motor value only in that motor's column. It averages the columns' reward estimates. In exact arithmetic its forecast is a sum of independent motor terms even though each term can depend on the entire previous history. One more call with the same weights lets the new values mix. The open question is how often the missing interaction changes an actual preference.

## Test on the same histories

Use the [direction study's](direction-design.md) read-only setup. W drives for 20 seconds, updates every 40 ms and receives no alternative outcomes. Each reader follows W's actual readings, feedback, sent commands and motor noise. Use all six multi-motor bodies among the seven primary bodies at delays of 0 and 40 ms, fresh starts 330000–330015 and the eight original checks at cycles 0, 3, 8, 16, 32, 63, 125 and 224. That gives 768 checks per delay. Repeated checks within a visit share its history.

At each check draw two distinct motor ports without replacement from an independent tape keyed by start and cycle. Keep the remaining motors at W's values. Test all four sign pairs twice.

* **Wide** sets each of the two ports to +0.7 or −0.7.
* **Local** adds or subtracts 0.1 from each port's original command and clips to [−1, 1]. Saturation can make one step smaller or zero. The two sides are still distinct.

Obtain all nine forecasts from every reader before any private trajectory. Run each first command from an independent copy including W's memory, pending action and noise stream. W responds to that copy's subsequent readings. Its unmodified command must reproduce all four rewards exactly. With delayed motors, every command must have the same first reward. None of these test choices enters the main visit.

## Two ways to detect a limitation

For each timing and range, compare the same forecast with mean reward through 40 and 160 ms. Write the four outcomes in order `++`, `+-`, `-+`, `--`. The **mixed difference** is `Q(++) − Q(+-) − Q(-+) + Q(--)`. It measures the change in one motor's advantage when the other motor changes. Compare the mean absolute forecast error with that of always predicting zero interaction. Report the largest absolute prediction and the fraction of cases where the absolute measured interaction exceeds 0.00001.

A nonzero interaction can change the size of an advantage while preserving the choice. For each motor separately compare the positive and negative commands while fixing the other motor first high and then low. A **flip** requires opposite signs and both absolute reward gaps greater than 0.00001. Report counts and fractions over the 1,536 motor comparisons and over the 768 checks where either motor can flip. Also count predicted flips under the same rule.

On measured flips report mean accuracy across the two edges and mean credit for getting both right. A tied forecast receives half credit per edge. Multiply those two credits for the joint measure. A stricter measure requires both predicted directions to be correct with both absolute forecast gaps above 0.00001. Report ordinary and absolute-gap-weighted ordering across all four edges, excluding exact physical ties. Empty subsets have undefined accuracy.

The [implementation](../../lab/continual/loop/interaction.py) uses the deployed single-precision forecast interface, then computes differences in double precision. Tiny nonzero interactions or apparent sign changes can arise from rounding. The threshold is a diagnostic convention, never a controller rule. These are finite effects over W's later reactions, including physical motion and changes in feedback. They cannot establish that the reader itself would choose a better sequence of actions.

## Quick check on separate starts

Run from the repository root with the portable NumPy environment. All three readers below use the original W weights. The preparation control sees zero on its first private call. The joint query sees the proposed command twice. W received no training for either extra call. This checks what the readout can represent and whether the physical tests detect real interactions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -W error - <<'PY'
from dataclasses import replace
from lab.continual.loop import cohort, interaction, policy

w = policy.load(cohort.FOLDER / "development/pilot-w/step-3072.npz")[0]
readers = {"w3072": w, "prepare": replace(w, query="prepare"), "joint": replace(w, query="joint")}
starts = (908410, 908411)
data = interaction.collect(readers, 1, starts=starts)
report = interaction.summary(data, starts=starts)
for delay in ("0", "40"):
    for kind in ("wide", "local"):
        row = report["w3072"][delay][kind]["160"]
        sizes = [report[k][delay][kind]["160"]["max_abs_prediction"] for k in readers]
        print(delay, kind, row["cases"], row["active_count"], row["case_flip_count"], sizes)
PY
```

In this two-start check, at 160 ms with ordinary motors, at least one preference flipped on 20 of 96 wide checks and 2 of 96 local checks. With 40 ms delay those counts were 10 and 3. Every delayed first reward was invariant across the nine commands. The maximum absolute predicted interaction stayed below 0.00000012 for W and the preparation control. It reached 0.06362 on wide and 0.00226 on local changes with the repeated proposal. A large mixed difference alone says nothing about its accuracy.
