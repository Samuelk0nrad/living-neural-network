# Learned online update strengths

`lab.continual.meta.MetaPlasticity` exposes two choices in `META_METHODS`:
`hyper` and `gate`. Both receive only a real `(past, action, change)` after the
action has happened. They never receive reward, a body identifier, a schedule,
or a counterfactual. Predictor weights and Adam state persist when port counts
change. A recent transition enters a 32-row window; only rows with the current
input/action/target shapes enter a minibatch, so an incompatible port count does
not cause padding or a reset.

## Shared update

For a compatible window, the predictor returns loss `L_t` and gradient `g_t`.
Adam maintains elementwise moments

```text
m_t = 0.9 m_(t-1) + 0.1 g_t
v_t = 0.999 v_(t-1) + 0.001 g_t^2
d_t = (m_t / (1 - 0.9^t)) / (sqrt(v_t / (1 - 0.999^t)) + 1e-8)
w <- w - rate * gate * d_t
```

The saved `d_t` is the direction before multiplication by the learned strength.
On the next observed transition, its gradient `q_(t+1)` is evaluated alone at
the then-current weights. This transition was not in the window that selected
`d_t`. Delayed directional feedback is

```text
a_(t+1) = clip(sum(q_(t+1) * d_t) / max(||q_(t+1)|| ||d_t||, 1e-12), -1, 1)
```

Positive alignment means the prior descent direction would locally decrease
the newly observed loss; negative alignment predicts an increase. This is a
first-order proxy, since weights have already changed and subsequent optimizer
state also affects the comparison.

## `hyper`: scalar hypergradient proxy

The scalar rate starts at `0.001` unless supplied, and is bounded to
`[1e-6, 0.01]`. After the delayed feedback arrives:

```text
rate <- clip(rate * exp(0.08 * a), 1e-6, 0.01)
```

This is a multiplicative ascent step on expected directional improvement in
log-rate space. It uses no learned context and has one meta-parameter.

## `gate`: learned context gate

The gate starts at `0.5`, with `theta = [0, 0, 0]`. Its features for update `t`
are `[1, tanh(L_t), a_t]`, where `a_t` is the most recently available delayed
alignment (zero before feedback exists). The applied strength is
`sigmoid(clip(theta dot features, -20, 20))`. Once the next transition arrives,
the prior features receive the delayed update

```text
theta <- clip(theta + 0.02 * a_(t+1) * gate_t * (1 - gate_t) * features_t, -8, 8)
```

This is a one-step logistic policy-gradient-style update using alignment as a
surrogate utility. It lets the scalar strength depend on observed prediction
surprise and the preceding directional feedback. It does not learn a separate
predictor or a port-specific rule.

## Cost and limits

Each observation computes the normal minibatch gradient and Adam update. After
the first update it also computes one single-row validation gradient, so the
extra work is one predictor forward/backward pass per transition. Stored data
is at most 32 copied rows plus moment arrays already proportional to predictor
weights; there is no growing history. Shape changes retain optimizer/meta
state, but the row window filters incompatible shapes and the predictor must
itself support the new port count. The directional proxy can be noisy under
nonstationary dynamics, large updates, changing Adam moments or highly curved
losses. The logistic gate's three coarse features cannot express richer
context. Small synthetic tests establish deterministic operation and the
feedback sign, not improved control or transfer; comparisons must use the
round-5 protocol and held-out cases. Run the synthetic checks with
`.venv/bin/python -W error -m unittest lab.tests.test_continual_meta`.
