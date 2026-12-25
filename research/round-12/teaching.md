# Can later control teach us which predictions matter?

[Design and limits](teaching-design.md) · [Prediction and action](consequences.md) · [Overview](README.md)

Each of twelve trained parents starts five matched training schedules. Each schedule has 256 updates. Learned adjusts three multipliers using returns on the next batch of generated worlds. The 255 observed effects reach back one optimizer step each. The deployed recurrent model has the same size and inputs in every condition.

## Real control

One action every 40 ms, two motor delays, 96 fresh starts per body and delay. The seven primary bodies and four additional bodies receive separate averages. Motion is the error on the same parent histories. Lower error is better.

| Training | Primary | Additional | Motion error |
| --- | ---: | ---: | ---: |
| Parent | 0.2550 | 0.0213 | 0.034458 |
| Learned | 0.2605 | -0.0082 | 0.035467 |
| Equal | 0.2470 | -0.0085 | 0.035545 |
| Motor | 0.2530 | -0.0223 | 0.037103 |
| Mean | 0.2589 | -0.0145 | 0.035517 |
| Shuffled | 0.2461 | -0.0096 | 0.035488 |

### Learned minus each comparison

Brackets show descriptive 95% paired bootstrap intervals over training runs. Positive counts refer to primary reward only. The original parent gives a reference before any further training.

| Comparison | Primary difference | Positive | Additional difference | Motion error difference |
| --- | ---: | ---: | ---: | ---: |
| Equal | 0.0135 [-0.0023, 0.0293] | 7/12 | 0.0003 [-0.0370, 0.0331] | -0.000078 [-0.000504, 0.000354] |
| Motor | 0.0075 [-0.0051, 0.0236] | 7/12 | 0.0141 [-0.0177, 0.0476] | -0.001636 [-0.002526, -0.000820] |
| Mean | 0.0016 [-0.0112, 0.0132] | 7/12 | 0.0063 [-0.0138, 0.0299] | -0.000049 [-0.000253, 0.000189] |
| Shuffled | 0.0144 [-0.0008, 0.0306] | 9/12 | 0.0013 [-0.0243, 0.0266] | -0.000020 [-0.000335, 0.000287] |
| Parent | 0.0055 [-0.0069, 0.0169] | 8/12 | -0.0295 [-0.0609, -0.0038] | 0.001009 [0.000715, 0.001334] |

## How training changed

Every row reports an applied multiplier. Gap already multiplies the explicit gap loss by 64. Other includes the squared level error, which also teaches action differences. The range covers the twelve run means. The last column measures the size of the next batch's gradient with respect to the corresponding logit.

| Prediction | First 64 | Last 64 | Overall | Smallest run mean | Largest run mean | Mean absolute gradient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion | 1.0389 | 1.0796 | 1.0618 | 0.8663 | 1.3532 | 0.00028001 |
| Gap | 0.9721 | 0.9236 | 0.9326 | 0.7421 | 1.1935 | 0.00039912 |
| Other | 0.9890 | 0.9968 | 1.0055 | 0.7713 | 1.3916 | 0.00024343 |

## Which actions appear best?

Each probe starts seven actions at the same state and measures four successive rewards. Order weights pairs by the size of their reward difference. Top two restricts that calculation to the best actual pair. Change is the reward difference from following the highest forecast instead of the direct command at that decision. These diagnostic substitutions never choose the live command.

### Same histories and continuation under the parent

| Training | Order | Top two | Lost before final pair | Lost at final choice | Change | Available |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.506283 | 0.539161 | 0.006647 | 0.003655 | -0.004851 | 0.005452 |
| Learned | 0.607093 | 0.595990 | 0.005143 | 0.003105 | -0.002796 | 0.005452 |
| Equal | 0.616801 | 0.605563 | 0.004955 | 0.003154 | -0.002657 | 0.005452 |
| Motor | 0.513728 | 0.535209 | 0.006590 | 0.003624 | -0.004763 | 0.005452 |
| Mean | 0.611359 | 0.599437 | 0.004990 | 0.003138 | -0.002677 | 0.005452 |
| Shuffled | 0.610321 | 0.593726 | 0.005104 | 0.003105 | -0.002758 | 0.005452 |

### Each controller on its own visits

| Training | Order | Top two | Lost before final pair | Lost at final choice | Change | Available |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.506283 | 0.539161 | 0.006647 | 0.003655 | -0.004851 | 0.005452 |
| Learned | 0.599892 | 0.561715 | 0.005193 | 0.003081 | -0.003043 | 0.005231 |
| Equal | 0.607200 | 0.573461 | 0.005060 | 0.002870 | -0.002791 | 0.005140 |
| Motor | 0.505039 | 0.505571 | 0.006634 | 0.003700 | -0.005207 | 0.005127 |
| Mean | 0.601993 | 0.567522 | 0.005211 | 0.003165 | -0.003176 | 0.005200 |
| Shuffled | 0.585908 | 0.548644 | 0.005305 | 0.003148 | -0.003137 | 0.005316 |

## Does the model know when its command will win?

Win compares the direct command with a uniformly sampled alternative at the training horizon. The parent and Motor use the earlier 40 ms question, with Motor receiving no further forecast supervision. The other rows use 160 ms. Brier is squared error on probabilities. Lower is better. The body baseline estimates a constant on other starts. Reassigned minus actual tests whether a prediction contains information specific to that visit.

| Training | Horizon in ms | Predicted | Observed | Brier | Body baseline | Reassigned minus actual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 40 | 0.581009 | 0.559516 | 0.106706 | 0.101991 | 0.000395 |
| Learned | 160 | 0.649825 | 0.627503 | 0.203381 | 0.201739 | 0.000645 |
| Equal | 160 | 0.648352 | 0.627356 | 0.203909 | 0.202481 | 0.000670 |
| Motor | 40 | 0.581461 | 0.563430 | 0.105391 | 0.100587 | 0.000397 |
| Mean | 160 | 0.649191 | 0.630828 | 0.203513 | 0.202001 | 0.000718 |
| Shuffled | 160 | 0.648906 | 0.628015 | 0.203870 | 0.202858 | 0.000914 |

The training weights are a choice among existing questions. They do not establish that the controller can invent useful questions or decide when it should think longer. Mean and Shuffled reuse the learned schedule retrospectively. See the [complete paired measurements](data/evidence.json) for differences by delay and training run.
