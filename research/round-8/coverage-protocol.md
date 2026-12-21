# Is it better to try fewer commands in more states?

Additional diagnosis specified after three complete development seeds,
before the independent fits. It cannot change the [original selection](protocol.md),
serve as a second independent confirmation or replace the live default.

## Motivation

The first three seeds suggested that predicting smaller reward errors
could coincide with worse choices. The fixed budget has an important
cost. Each update devotes 252 forecasts to just twelve different sets
of actions. An entire set shares one history, reward function, motor
configuration and state. A few large mistakes can dominate an update.

Two research precedents point in different directions. [Wu, 2019,
sections 3.1 and 5.2](https://arxiv.org/abs/1902.10565) found that
spreading search effort unevenly across positions could improve
learning in Go. [Hubert et al., ICML 2021, section 5](https://arxiv.org/abs/2104.06303)
showed how to learn with subsets of actions. In one of their tests,
sampling more actions brought performance closer to evaluating them
all. Both use search and policy learning. Our model makes a two-step
forecast for each command. The useful number of training alternatives
is an empirical question here.

## What changes?

Keep all three original paired forks per visit, including the original
two-step zero branch at each. Use the same frozen development choice of
architecture and loss, same 32,768 random trajectories per fit, same
goals, 130 ordinary pair examples and 252 other action forecasts per
update. Keep the 19 and 21 options during deployment. Test the chosen
loss and its Zero control on each of the following allocations.

| Training allocation | Full sets per 8 visits | Commands per set | Sets per update | Simulated commands per visit |
| --- | ---: | ---: | ---: | ---: |
| Original allocation in the fresh study | 3 | 21 | 12 | 56 |
| Wider coverage at fixed budget | 10 | 7 | 36 | 56 |
| Wider coverage with more simulation | 10 | 21 | 12 | 91 |

Every visit now has one set. One visit in four also gets a second
set at a different paired fork. Balance by time, body family and delay.
Preserve the previous states and actions as a subset of the larger
21-command dataset. Draw ten independent directions and their negatives
as before. The seven-command version uses just the first three
directions, their negatives and zero. Simulate only its own commands.
Reuse the existing zero endpoints in each set. No controller sees a
future observation. For the seven-command case, the extra simulator work
per visit is `1.25 × 6 × 2 = 15` commands, the same as `0.375 × 20 × 2`.
For 21 commands at higher coverage it is `1.25 × 20 × 2 = 50`.

## Comparisons

- **Primary.** Seven against 21 at equal total simulation and forecast
  counts, with the selected loss. This changes the number of different
  histories, frequency of zero drive, repetitions and alternatives per
  set. It cannot isolate these factors individually.
- **More data.** Compare 21 with higher coverage to the original 21.
  Only the number of sets and how often the optimizer reuses them
  change. It costs 62.5% more simulated commands.
- Compare each method with its matching Zero reference to separate the
  extra data from the loss. Include previous GPU training and CPU
  controls for context.

Use the same twelve fresh training seeds, 96 paired starts and all
body, timing, goal and motor tests as the [primary experiment](protocol.md).
Report paired gains, wins, protected losses and failure changes under
the same rules. Measure decision regret on the same histories as the
fresh study. This comparison shares controls with the primary test.
Do not promote a recipe from this analysis.
