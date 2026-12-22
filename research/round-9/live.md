# Watch the reward experiments in Live 3D

Each link runs two saved networks in separate copies of the same
body. Every example uses the **first scheduled fit and first start**
in its own study. The first twelve use training seed 900 and start
140000. Each model sees only the consequences
of its own actions. All weights stay frozen. Both models update a
temporary estimate of reward from the same kind of recent feedback.

Select **Matched vs original** to see how changing the training
calculation affects behavior. Select **Cross-sensor vs single sensor**
to give the two models the same number of weights. The latter pair
differs in which sensors supply the input to the learned change.

The two paths can diverge after one action. For a comparison that
holds the situation fixed, use the [identical decisions](decisions.md).
For the overall verdict see [the full visits](visits.md). A single
animation cannot tell which training method is more reliable.

## Training through adaptation

| Live model | Comparison | Body | Motor lag |
| --- | --- | --- | ---: |
| [Original](http://127.0.0.1:8770/live.html?body=rover&model=r9-original&reference=r9-matched&seed=140000&stop=1) | Fully matched | rover | 0 ms |
| [Ridge](http://127.0.0.1:8770/live.html?body=tracker&model=r9-ridge&reference=r9-original&seed=140000&stop=1&delay=40) | Original | tracker | 40 ms |
| [Window](http://127.0.0.1:8770/live.html?body=arm&model=r9-window&reference=r9-original&seed=140000&stop=1) | Original | arm | 0 ms |
| [Window and ridge](http://127.0.0.1:8770/live.html?body=tracker&model=r9-ridge-window&reference=r9-original&seed=140000&stop=1&delay=40) | Original | tracker | 40 ms |
| [Slope](http://127.0.0.1:8770/live.html?body=quad&model=r9-slope&reference=r9-original&seed=140000&stop=1) | Original | quad | 0 ms |
| [Slope and ridge](http://127.0.0.1:8770/live.html?body=arm&model=r9-ridge-slope&reference=r9-ridge&seed=140000&stop=1&delay=40) | Ridge | arm | 40 ms |
| [Window and slope](http://127.0.0.1:8770/live.html?body=polar&model=r9-window-slope&reference=r9-window&seed=140000&stop=1) | Window | polar | 0 ms |
| [Fully matched](http://127.0.0.1:8770/live.html?body=rover&model=r9-matched&reference=r9-original&seed=140000&stop=1) | Original | rover | 0 ms |

## Learning sensor interactions

| Live model | Comparison | Body | Motor lag |
| --- | --- | --- | ---: |
| [Local](http://127.0.0.1:8770/live.html?body=rover&model=r9-local&reference=r9-original&seed=140000&stop=1) | Original | rover | 0 ms |
| [Cross](http://127.0.0.1:8770/live.html?body=rover&model=r9-cross&reference=r9-local&seed=140000&stop=1) | Local | rover | 0 ms |
| [Matched local](http://127.0.0.1:8770/live.html?body=tracker&model=r9-matched-local&reference=r9-matched&seed=140000&stop=1) | Fully matched | tracker | 0 ms |
| [Matched cross](http://127.0.0.1:8770/live.html?body=polar&model=r9-matched-cross&reference=r9-matched-local&seed=140000&stop=1&delay=40) | Matched local | polar | 40 ms |

## Repeat on new seeds

These three networks are the first scheduled fits of the
[correction repeat](replication.md). On shared choices the correction
features reduced missed reward on the reaching arm and increased it on
the connected tanks, on average. Each link starts the first scheduled
visit. Both controllers drive for themselves.

| Live model | Comparison | Body | Motor lag |
| --- | --- | --- | ---: |
| [Fit cross](http://127.0.0.1:8770/live.html?body=arm&model=r9-980-fit-cross&reference=r9-980-original&seed=156000&stop=1) | Original · 980 | Reaching arm | 0 ms |
| [Original · 980](http://127.0.0.1:8770/live.html?body=tanks&model=r9-980-original&reference=r9-980-fit-cross&seed=156000&stop=1) | Fit cross | Connected tanks | 0 ms |
| [Fit local](http://127.0.0.1:8770/live.html?body=tracker&model=r9-980-fit-local&reference=r9-980-fit-cross&seed=156000&stop=1&delay=40) | Fit cross | Tracker | 40 ms |

To see all three score the very same situation, inspect the
[arm at decision 32](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives&round=9&moment=arm-32&timing=late)
or [tanks at decision 224](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives&round=9&moment=tanks-224).
We picked these two examples to show opposite outcomes.
The driver is always Original. The inspector includes all scheduled
21-action decisions in both timings for these first two visits.

## Learned weighting in the correction

These four [sensor weighting](selection.md) files use the first
training seed 960. Fit select learns a different influence for
each other reading. Fit uniform gives those readings equal weight.
Fit self uses only the local value. These three have the same size.

| Live model | Comparison | Body | Motor lag |
| --- | --- | --- | ---: |
| [Fit select](http://127.0.0.1:8770/live.html?body=arm&model=r9-960-fit-select&reference=r9-960-fit-uniform&seed=152000&stop=1) | Fit uniform | Reaching arm | 0 ms |
| [Fit uniform](http://127.0.0.1:8770/live.html?body=tracker&model=r9-960-fit-uniform&reference=r9-960-original&seed=152000&stop=1&delay=40) | Original · 960 | Tracker | 40 ms |
| [Fit self](http://127.0.0.1:8770/live.html?body=rover&model=r9-960-fit-self&reference=r9-960-fit-uniform&seed=152000&stop=1) | Fit uniform | Rover | 0 ms |
| [Original · 960](http://127.0.0.1:8770/live.html?body=arm&model=r9-960-original&reference=r9-960-fit-select&seed=152000&stop=1&delay=40) | Fit select | Reaching arm | 40 ms |

We added these follow-up examples after reading the aggregate
decision results. We used the first file for each method and the
first start in its study. No individual trajectory determined
which file to display. The selected bodies illustrate the question
that led to each follow-up.

These links use port 8770 with the [local viewer](reproduce.md).
When a different port is in use, choose the same pair in the model
and comparison lists. All nineteen are available under Round 9. The
first model menu still defaults to Fit 460. A replay of a particular
fit is separate from changing the recommended controller.

[Study overview](README.md) · [Study design](protocol.md) · [Model sizes](training.md)
