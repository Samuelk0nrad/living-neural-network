# Branch 2: reinforcer (streaming actor-critic on a sparse random expansion)

Code: `lab/brains/reinforcer.py`. Final run: `research/results/reinforcer.json`.

## Idea

A critic learns to predict how good the next couple of seconds will feel, and an actor turns
the same features into motor commands plus smooth exploration noise. When the critic is
surprised (the TD error, a dopamine-like signal), the actor moves its choice towards or away
from the noise it recently made, in the situations where it made it (eligibility trace:
pre × post × dopamine). Everything learns on every tick, with no model of the body, no replay
and no episodes. The features are a fixed sparse random expansion (a fly mushroom body) plus
plain linear features.

## What was built

**Inputs.** Every sensor channel is normalised by a running mean and spread (`plugs.Scaler`,
rate 1e-3) and clipped to ±5: z. For every channel the input vector holds z, its normalised
change Δz, and two exponential traces of z (τ = 0.1 s and 1 s). Every motor channel adds its
previous command. **Valence is also an input**: an internal sensor port carries the valence of
the current tick. Input positions are handed out when a port first appears and never move.

**Features** φ (one vector, positions also fixed on arrival):
- bias = 1;
- for every input u: `g·u` and `g·(|u| − 0.80)`, with `g = 3 / sqrt(2 · n_live_inputs)`
  (`linear_gain = 3`). The |u| feature lets a linear readout see distances ("how far off").
- one pool of cells per sensor port, made when the port first appears: `clip(128 × size, 256, 1024)`
  cells, each summing 4 inputs with weights N(0, 1/4) plus a bias N(0, 0.25); at least one input
  comes from the pool's own port, the others from anything plugged in at that moment. The top
  5 % of a pool fire with value `1 / sqrt(total firing cells)`, the rest are 0. Pools never change.

Tracker ends up with 813 features, cartpole 947, arm 1,357, drone 1,485, forager 1,941.

**Critic.** V = w·φ. Reward scaling as in Elsayed et al. 2024: r̃ = valence / max(std(G), 1),
where G ← 0.99 G + valence is a running discounted return (the floor of 1 keeps the first bite
of a life that has felt nothing yet from being amplified 10⁴ times). TD error
`δ = r̃ + γ V(φ_t) − V(φ_{t−1})`, γ = 0.99 (about 2 s). Trace `z ← γλ z + φ`, λ = 0.98.
Update `w ← w + α δ z` with the overshoot bound (ObGD)
`α = 0.003 / max(1, 0.003 · κ · max(|δ|, 1) · ‖z‖₁)`, κ = 2.

**Actor.** Mean `μ = tanh(W φ)`, one row of W per motor channel. Noise: an Ornstein-Uhlenbeck
process n (τ = 0.2 s, unit variance) minus its own 5 s running average, rescaled to unit
variance (band-pass "jitter" j). Command `a = clip(μ + 0.3 j, −1, 1)`.
The actor credits only the **innovation** of the noise, the part that was not already
predictable from last tick's noise: `p = (a − clip(μ + 0.3 ĵ)) / 0.3`, where ĵ is the jitter
expected from the previous noise state. Trace `E ← γλ E + p φᵀ`, update `W ← W + α δ E` with
the same overshoot bound (α = 0.003, κ = 3).

**Plugs.** A new sensor gets new inputs, new linear features and a new pool; old features are
untouched. A new actuator gets a zero row in W, its own noise, and a previous-command input.
An unplugged port's inputs read 0 and its pool goes silent; its weights stay. An unplugged
actuator's trace row is cleared.

Speed: 0.12–0.24 ms per tick.

## Results

Final full-suite run, `uv run -m lab.bench reinforcer --jobs 9`, seeds 0–2:

```
reinforcer   (seeds [0, 1, 2], scale 1.0)
  tracker      learn +0.41  final +0.83  [0.12 ms/tick]
  cartpole     learn -0.08  final -0.05  [0.17 ms/tick]
  drone        learn +0.05  final +0.11  [0.21 ms/tick]
  forager      learn +0.03  final +0.05  [0.24 ms/tick]
  arm          learn +0.10  final +0.10  [0.20 ms/tick]
  motor_flip   before +0.61  after -0.35  after_final -0.36  back -0.04  kept +0.34  [0.14 ms/tick]
  arm_flip     before +0.08  after +0.06  after_final +0.08  [0.21 ms/tick]
  rule_swap    before +0.06  after -0.09  after_final -0.04  [0.20 ms/tick]
  plug_sensor  before -0.24  after +0.41  gain +0.41  [0.13 ms/tick]
  lose_sensor  before +0.30  after +0.12  [0.18 ms/tick]
  plug_motor   before +0.73  after +0.57  after_final +0.78  [0.21 ms/tick]
  junk         final +0.52  [0.22 ms/tick]
  two_bodies   a_trained +0.68  a_back +0.76  a_kept +1.00  b_trained +0.08  b_back +0.04  b_kept +0.00  [0.13 ms/tick]
  blink        visible +0.16  hidden +0.11  [0.17 ms/tick]
  competence 0.22  speed 0.12  adaptation 0.02  plug 0.45  memory 0.45  state 0.11  overall 0.23
```

Learning curves (performance, mean of tenths of the life: 2 minutes for 20-minute lives):

```
tracker     -0.39 -0.28 -0.01 +0.32 +0.60 +0.63 +0.75 +0.78 +0.84 +0.84
cartpole    -0.15 -0.13 -0.10 -0.04 -0.12 -0.04 -0.04 -0.03 -0.05 -0.07
drone       +0.00 +0.02 +0.04 +0.01 +0.05 +0.03 +0.03 +0.10 +0.08 +0.12
forager     +0.00 +0.01 +0.03 +0.02 +0.02 +0.05 +0.04 +0.05 +0.04 +0.06
arm         +0.09 +0.09 +0.08 +0.15 +0.11 +0.18 +0.04 +0.11 +0.08 +0.11
motor_flip  -0.44 -0.26 +0.16 +0.55 -0.36 -0.33 -0.37 -0.35 +0.10 +0.08
plug_sensor -0.48 -0.49 -0.41 -0.29 -0.24 -0.05 +0.10 +0.24 +0.35 +0.52
lose_sensor -0.43 -0.23 -0.04 +0.18 +0.34 -0.16 -0.11 +0.05 +0.06 +0.19
plug_motor  -0.88 -0.32 +0.25 +0.74 +0.75 +0.11 +0.47 +0.68 +0.77 +0.81
junk        -0.37 -0.35 -0.22 -0.10 +0.07 +0.10 +0.30 +0.40 +0.48 +0.61
two_bodies  -0.42 -0.10 +0.44 +0.27 +0.03 +0.05 +0.30 +0.73 +0.31 +0.04   (tracker, arm, tracker, arm)
blink       -0.43 -0.41 -0.35 -0.15 -0.03 +0.04 +0.12 +0.14 +0.23 +0.25
```

The overall score depends on details more than I would like: the same code with a 1 s drift
window and no reward floor scored 0.19 overall (tracker +0.80, but forager actor weights
exactly 0, see below); adding only the floor dropped tracker to +0.36.

## What worked and what did not

All tracker numbers below are full 20-minute lives, 3 seeds, unless marked otherwise. The
sweeps in points 1–5 and the dead-ends table were run before the last two changes (5 s drift
window, reward floor), with a 1 s window and no floor.

1. **Crediting the noise innovation, not the noise value, fixed the sign of learning.** With the
   OU noise value as the "post" factor (the textbook rule with smooth noise), the actor learned
   to push *away* from the target and parked the puck in a corner (tracker −0.51 at every step
   size tried). Measured with the actor frozen for 3 minutes: the correlation between the
   critic's δ-trace and "noise × target offset" had t ≈ −2 to −4 (wrong sign) for every critic
   step size, while the raw signal was there (future 0.2 s valence minus past 0.2 s valence
   against the same product: t ≈ +7). The reason: smooth noise of this tick is mostly last
   tick's noise, which also put the body where it is, so the noise is correlated with the
   state and the rule is biased. Crediting the fresh part only gave the right sign (t ≈ +1 to
   +2.6 in 3 minutes). This is the main conceptual finding of this branch.
2. **Valence as an input to the critic** turned "no learning" into learning: same settings,
   tracker final −0.41 without it, +0.14 with it. The critic can then predict "the feeling will
   stay about as it is", and the TD error becomes roughly the change of valence. Without it the
   TD error was as large as the scaled valence itself (std 0.04–0.05): the critic added noise
   instead of removing it.
3. **Band-pass exploration noise** (OU minus its slow average): pure OU noise of 0.3 drives the
   puck into a wall within 30 s (valence −0.93 with the actor frozen), where valence is flat
   and nothing can be learned; band-pass noise with a 1 s window keeps it near "still"
   (valence −0.5, distance 0.6). With learning: OU −0.39 vs band-pass −0.01 (γ = 0.97), and
   −0.39 vs −0.12 (σ = 0.6). But a 1 s window also stops the forager from ever going anywhere:
   in the 20-minute forager life of seed 0 the valence was 0 on every tick, δ was exactly 0
   and the actor's weights stayed exactly 0. A 5 s window is the compromise: tracker +0.83,
   drone +0.11, forager +0.05 (1 s: +0.36, +0.00, +0.09; 3 s: +0.81, +0.07, +0.01, all with the
   reward floor). The right window depends on the body, which is a weak spot of fixed noise.
4. **The weight of the plain features** is the knob that matters most, and it is fragile:
   `linear_gain` 1 → tracker +0.14, 3 → +0.80, 6 → −0.40, 10 → −0.37. With gain 1 the
   ~1,000 cells dominate the update and the linear controller (which is what tracker needs)
   learns slowly; with 6 the actor steps are too large and it runs into the walls.
5. **The cells help, a little.** Without cells: tracker −0.25 vs −0.01 with them (γ 0.97),
   and −0.23 vs −0.40 at linear gain 6 (there the cells made things worse). At linear gain 6
   arm was +0.11 without cells and +0.04 with them: the cells do not yet supply the
   posture-dependent gains the arm needs. More, sparser cells (256 per channel, up to 2,048
   per port, 2 % active) were worse: tracker −0.09 vs +0.14.
6. **Plugs work as designed.** New sensor: plug_sensor goes from −0.24 (sonar only) to +0.41
   with the camera, still rising (+0.52 in the last 2 minutes). New motor: plug_motor drops
   from +0.73 (one thruster) to +0.11 right after the second arrives and is back at +0.78
   after 5 minutes. Separate weights per port mean a body the brain returns to is untouched:
   two_bodies tracker leaves at +0.68 and comes back at +0.76 after 10 minutes of arm.
   Junk: +0.52 vs +0.83 clean, still rising at the end (+0.61).
7. **Stability over a life**: no blow-ups in any life; weights stay bounded. The overshoot
   bound rarely decides anything at these step sizes: κ = 1 instead of 2/3 gave tracker +0.16
   vs +0.14.

## Dead ends

| tried | result | why dropped |
|---|---|---|
| Elsayed defaults (α = 1, κ = 2/3, OU noise, λ = 0.9) | tracker −0.54 (5-min lives); policy random-walks into saturation | the bound alone is too permissive for a linear actor with a noisy δ |
| step-size grid, critic 0.001–0.01 × actor 1e-4–3e-3, OU noise | tracker −0.38 to −0.51 everywhere | wrong-sign bias (finding 1), not the step size |
| previous commands removed from the features | still the wrong sign (tested before the fix) | not the cause; kept them |
| scale-only normalisation (keep the sensor's zero) | still the wrong sign (tested before the fix) | not retested after the fixes; kept centring |
| σ = 0.6 | tracker −0.12 (band-pass, before feel) | best before feel, worse than 0.3 after |
| σ = 0.2 | tracker −0.48, cartpole −0.04 | too little signal |
| σ = 0.4 (γ 0.97) | tracker +0.12 vs −0.01 at 0.3, but cartpole −0.12 vs −0.08 | no clear gain |
| λ = 0.9 instead of 0.98 | tracker −0.23 vs −0.12 (σ 0.6) | credit must reach past the body's inertia |
| γ = 0.97 instead of 0.99 | tracker −0.01 vs +0.14 | |
| actor rate 0.01 | tracker −0.51 (runs into walls); 0.001: −0.24 | 0.003 is a narrow optimum |
| `linear_gain` 6 or 10 | tracker −0.40 / −0.37, but forager +0.10, drone +0.10 (6 with σ 0.4) | no single setting serves all worlds |
| `cell_gain` 0.5 with linear gain 3 | tracker +0.40 vs +0.80; forager +0.11 vs +0.04 | same trade-off |
| band-pass window 1 s (first full run, overall 0.19) | forager valence 0 on every tick, actor weights exactly 0 | the body never travels; 5 s chosen |
| reward scaling without a floor (`/ sqrt(var + 1e-8)`) | var collapses to 0 while valence is 0; first bite ×10⁴ | floor of 1 added |

## Weak spots and why

- **cartpole (−0.05):** the exploration noise alone (0.3 of full force, 3 N) knocks the pole
  over, so the brain is worse than standing still. Balancing needs a fast reflex learned from a
  few hundred falls, and the policy-gradient signal per fall is far too weak. Smaller noise
  (0.2) hurts less but learns nothing either.
- **arm (+0.10), drone (+0.11), forager (+0.05):** almost no learning in 20 minutes. Arm needs
  a different gain in every posture (the Jacobian); forager gets valence only on the rare bite
  and band-pass noise limits how far it travels. Larger linear gain helps forager and drone a
  little (+0.10 to +0.14) but breaks tracker, so with one set of numbers they stay near zero.
- **Learning speed in general:** even tracker spends its first 4 minutes doing nothing useful
  (−0.39, −0.28), and results move a lot with small changes (finding 4, the reward floor). The
  measured gradient signal is about t ≈ 2 per 3 minutes of life: a perturbation learner at
  50 Hz with inertial bodies needs tens of minutes to see anything.
- **motor_flip (after −0.35):** the learned policy pushes the wrong way on the reversed axis,
  so it is worse than still, and 10 minutes are not enough to relearn (−0.36 at the end).
  Relearning destroys the old wiring, so only 34 % is kept when it is put back.
- **arm_flip, rule_swap:** almost nothing was learned before the change, so there is nothing
  to adapt.
- **lose_sensor (+0.12 after vs +0.30 before):** while the camera works, the actor barely uses
  the sonar; when the camera dies it has to learn the sonar from scratch. The score counts 0
  because sonar-only tracker (plug_sensor before) is −0.24.
- **blink (visible +0.16, hidden +0.11):** learns about as fast as tracker for the first 8
  minutes and then much slower; "target invisible" reads as offset 0, which looks like "on
  target" to a linear policy. The only memory is a 1 s trace of the senses. Hidden performance
  is close to visible, so the traces carry some of it.
- **two_bodies:** a_kept = 1.00 is real here (+0.68 → +0.76) because the tracker and arm use
  different ports, so arm learning cannot touch tracker weights. Arm never learned
  (b_trained +0.08), so b_kept is 0.

## Next ideas

Ranked by what I expect to gain inside this root:

1. **Per-group (or per-weight) adaptive step sizes**, e.g. a separate overshoot bound for the
   linear features and for the cells, or IDBD/Autostep. The `linear_gain` sweep (+0.14 / +0.80
   / −0.40 for 1 / 3 / 6, and the opposite preference in forager and drone) shows the step-size
   balance is the crux and is not the same in every body. This should fix most of the rule-2
   fragility.
2. **Learn the exploration size and its time scale per motor** (policy gradient on log σ and
   on the drift window, or shrink σ when the TD error is small). Tracker wants σ 0.3 and no
   slow drift, cartpole much less noise, forager slow drift so it travels. Fixed noise also
   costs final performance in every world.
3. **More valence in the critic's inputs**: a trace of valence and its change, and a second
   critic with a shorter horizon (γ 0.9). Valence as an input was the largest single gain.
4. **Advantage regression (natural actor-critic with compatible features)**: average the
   δ × trace evidence on its own slower timescale before moving the actor, for lower variance
   than raw stochastic steps.
5. **Credit the innovation in other branches too.** Any branch that explores with smooth
   noise and credits the noise value has the same bias.

Outside this root (written down, not built, as instructed):
- A forward model would give the action gradient directly (∂V/∂state × ∂state/∂command)
  instead of the t ≈ 2-per-3-minutes perturbation estimate. That is the fix for learning speed
  in cartpole, arm and drone.
- motor_flip memory and the wrong-way push after the flip are what context switching and
  motor dithering would address.
- blink needs real inner state (a recurrent memory), not 1 s traces.
