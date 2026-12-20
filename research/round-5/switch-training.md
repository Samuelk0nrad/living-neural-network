# Switching context during GRU pretraining

This development follow-up tests whether the existing width-32 GRU learns more
useful state from training sequences that change context partway through. It
adds no model components or parameters and uses the same generated episodes,
six epochs and optimizer as the ordinary gated comparison.

The transform partitions episodes into groups of 32. For each group it draws
one cut from decisions 8 through 24 and permutes complete suffixes of
`(action, observed delta)` pairs among the episodes. Pairing is kept intact,
so the transform introduces no motor consequence that was absent from the
generated data. Each transformed episode starts its reconstructed observations
at zero. The GRU's existing fitter consumes observation differences, so these
reconstructed paths retain the transformed deltas without a physical jump.
Groups smaller than 32 are handled as their own group.

The return study trains initializations 0 through 2 on 4,096 episodes each.
It evaluates four paired lives per initialization, seeds 3000 through 3011,
with frozen and slow updates. The arrival study trains initializations 10
through 15 and evaluates seeds 7000 through 7047 with frozen and slow switch
GRUs, alongside the original frozen GRU trained on the unmodified episodes.
All life schedules, progression settings and evaluation code come from the
existing continual-learning modules.

To rerun the return study, use the following command.

```bash
.venv/bin/python -m lab.continual.switch_training --study returns --jobs 1 --output research/round-5/data/switch-returns.json
```

To rerun the arrival study, use the following command.

```bash
.venv/bin/python -m lab.continual.switch_training --study arrivals --jobs 1 --output research/round-5/data/switch-arrivals.json
```

Use `--jobs` to set the worker count. `--episodes` defaults to 4,096 and is
exposed for small development runs. Output records preserve the existing
return and progression schemas. These trials are for development. They do not form part of the
confirmation on a reserved family.
