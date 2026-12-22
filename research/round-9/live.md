# Watch the reward experiments in Live 3D

Each link runs two saved networks in separate copies of the same
body. Every network here is the **first scheduled fit, seed 900**.
The first start is 140000. Each model sees only the consequences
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

These links use port 8770 with the [local viewer](reproduce.md).
When a different port is in use, choose the same pair in the model
and comparison lists. All twelve are available under Round 9. The
first model menu still defaults to Fit 460. A replay of a particular
fit is separate from changing the recommended controller.

[Study overview](README.md) · [Study design](protocol.md) · [Model sizes](training.md)
