# Branch 3: spiker, the living spiking network as the core of the brain

Code: `lab/brains/spiker.py`. Results: `research/results/spiker.json` (full brain, final code),
`spiker-plastic.json` (`plastic=False`) and `spiker-nocore.json` (`core=False`), each on the five
single-body lives and `blink` with 3 seeds.

## Idea

The owner's spiking network (`network.py`) runs unchanged, with STDP, inhibitory STDP and
homeostasis switched on, as a "liquid": a living, drifting, fading memory of what the
senses did (Maass, Natschläger & Markram 2002). The senses go in as input currents. A
critic and an actor read the low-pass filtered spike trains linearly. The critic's TD
error acts as dopamine, and the actor learns with a three-factor rule: weight change =
dopamine × eligibility (Frémaux, Sprekeler & Gerstner 2013; Frémaux & Gerstner 2016), with
exploration noise on the output (Hoerzer, Legenstein & Maass 2014). Two switches measure
what the core adds: `core=False` (no network, the readouts see the sense channels) and
`plastic=False` (network present, internal learning frozen).

## What was built

All numbers are the defaults in `spiker.py`. One tick is 20 ms. The same values apply to every world and every life.

**Sense channels.** All sensors are laid out in one vector (`Plugboard`). Each element is
normalised by a running `Scaler` (mean 0, spread 1) and clipped to ±4; unplugged slots are
0. Each element `x` gives four channels:

- `ON = max(x, 0)`, `OFF = max(-x, 0)`
- `dON`, `dOFF`: the tick-to-tick change of ON and OFF, normalised by a second `Scaler` and clipped to ±4 (signed).

The change channels are what transient ON/OFF cells would carry. The reason they are there
(see below): `dON + dOFF = d|x|`, so a *linear* critic can see "the offset is shrinking".

**Core** (`core=True`). `Network(Config(N=500, dt=1.0, delay_steps=2))`, with every other
owner default kept (80/20 E/I, distance-dependent wiring, noise `mu = 1, sigma = 2.5`, STDP,
inhibitory STDP, adaptive thresholds, synaptic scaling). The network draws its seed from the
brain's `self.rng`. Each input channel projects to 20 random excitatory neurons with 1 nA
per unit of channel activity. Per tick: `I_stim = channels @ P`, then 20 network steps of
1 ms. A trace per neuron follows `tr ← tr·exp(-1 ms / 50 ms)`, plus 1 per spike. A new
sensor gets new rows in `P` and existing rows are untouched. `plastic=False` sets
`plastic = False, eta = 0, eta_s = 0` (STDP, iSTDP, threshold adaptation and scaling all frozen).
Measured: the core fires at 13–20 Hz in every life. One 1-s stimulus of 1 nA on a 20-neuron
group raises its rate from 18 to 39 Hz (2 nA: 61 Hz), and afterwards the group is almost
silent for over a second (adaptive-threshold afterimage: θ −42.6 mV against −49 mV mean).

**Features.** `φ = [clip(Scaler(traces), ±5), 1]`, which has 501 dimensions. With `core=False`,
`φ = [clip(Scaler(channels), ±5), 1]`, which has 4·(sense elements) + 1 dimensions and grows when a sensor is plugged in.

**Critic (dopamine).** `V = c·φ`. Differential, discounted TD:

    r̄ ← r̄ + (r − r̄)/1500                       (usual valence, 30 s average)
    δ  = (r − r̄) + γ·V(φ_t) − V(φ_{t−1}),       γ = 0.98 (about 1 s horizon)
    z  ← γ·0.8·z + φ_t
    c  ← c + 0.1 · δ · z / max(z·φ_{t−1}, φ_{t−1}·φ_{t−1})

The denominator makes one update move `V(φ_{t−1})` by at most `0.1·δ`, however large or correlated the features are.

**Actor (three-factor).** Per motor element:

    μ = tanh(W φ)
    n ← ρ n + sqrt(1−ρ²)·0.6·ξ,                 ρ = exp(−dt / 0.3 s)   (slow exploration wiggle)
    a = clip(μ + n, −1, 1)                       (the command)
    e ← γ·0.98·e + (n/0.6) φᵀ                    (eligibility: wiggle × presynaptic activity)
    W ← W + 0.003/P̄ · clip(δ, ±2) · e           (plugged motors only; P̄ = running mean of φ·φ)
    W ← W·(1 − dt/100 s)                         (plugged motors only: slow forgetting)

**Plugs.** A new actuator gets a zero row. An unplugged actuator is masked: it gets no output,
no learning and no forgetting, and keeps its weights in case it returns. A returning port gets back its old slots and weights.

**Cost.** 5.0–5.7 ms per tick with the core in my test runs (4–6 lives in parallel). The
500-neuron network alone takes 3.6–3.9 ms. Without the core it is 0.1–0.2 ms. That is slightly over
the 5 ms guideline, and more when the machine is busy (see Results).

**Not built.** The fully spiking actor (dedicated stochastic motor neurons, TD-LTP) and
dopamine-gated STDP inside the core. The brief made the spiking actor conditional on the linear
readout working, and with the core it never did (see below). There was no time left for the
optional reward-modulated core plasticity.

## Results

Final full-suite run, `uv run -m lab.bench spiker --jobs 9`, seeds 0–2, final code
(`research/results/spiker.json`). The ms/tick figures are inflated: this run shared the machine
with my ablation run and the planner's full run (load 13–24 on 28 threads). In my test runs with
4–6 lives in parallel the brain cost 5.0–5.7 ms per tick.

```
spiker   (seeds [0, 1, 2], scale 1.0)
  tracker      learn -0.44  final -0.43  [9.47 ms/tick]
  cartpole     learn -0.22  final -0.24  [8.30 ms/tick]
  drone        learn +0.00  final -0.00  [7.15 ms/tick]
  forager      learn -0.02  final -0.03  [7.10 ms/tick]
  arm          learn -0.04  final -0.05  [5.67 ms/tick]
  motor_flip   before -0.50  after -0.38  after_final -0.38  back -0.37  kept +0.00  [13.14 ms/tick]
  arm_flip     before -0.07  after -0.02  after_final +0.00  [5.34 ms/tick]
  rule_swap    before -0.04  after -0.05  after_final -0.03  [13.05 ms/tick]
  plug_sensor  before -0.49  after -0.36  gain +0.00  [6.10 ms/tick]
  lose_sensor  before -0.47  after -0.37  [5.64 ms/tick]
  plug_motor   before -1.20  after -0.39  after_final -0.39  [5.41 ms/tick]
  junk         final -0.45  [4.75 ms/tick]
  two_bodies   a_trained -0.49  a_back -0.40  a_kept +0.00  b_trained +0.00  b_back -0.04  b_kept +0.00  [11.77 ms/tick]
  blink        visible -0.43  hidden -0.44  [4.55 ms/tick]
  competence 0.00  speed 0.00  adaptation 0.00  plug 0.00  memory 0.00  state 0.00  overall 0.00
```

No crashes and no bad commands. The core's population rate stayed between 13.3 and 20.1 Hz in every life.

**Ablation** (3 seeds each, full-length lives; `learn` / `final` for single-body lives, `visible` /
`hidden` for blink; `research/results/spiker-plastic.json`, `spiker-nocore.json`):

| life | full brain (living core) | `plastic=False` (frozen core) | `core=False` (no core) |
|---|---|---|---|
| tracker | −0.44 / −0.43 | −0.43 / −0.41 | −0.22 / **−0.17** |
| cartpole | −0.22 / −0.24 | −0.21 / −0.24 | −0.13 / **−0.13** |
| drone | +0.00 / −0.00 | +0.00 / −0.01 | +0.01 / **+0.02** |
| forager | −0.02 / −0.03 | −0.03 / −0.04 | −0.02 / −0.02 |
| arm | −0.04 / −0.05 | −0.01 / −0.00 | −0.01 / −0.01 |
| blink | −0.43 / −0.44 | −0.40 / −0.42 | −0.31 / **−0.34** |
| competence / speed / state | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| core rate (Hz) | 14.0–17.4 | 22.1–28.2, forager 74.7 | – |
| ms/tick (shared machine) | 4.6–9.5 | 2.9–4.7 | 0.11–0.18 |

All three are at or below the floor. Within that, the order is the same in every world except arm:
no core ≥ frozen core ≈ living core. The differences are the size of the exploration damage, not of learning.

## What worked and what did not

**The three-factor rule points the right way, but its signal is weak.** With the actor frozen
on the tracker (no core), the update summed over 10 minutes gave every thrust element a
negative weight on its own axis's velocity and offset channels, matching the expert's
`thrust = −12·camera − 6·motion` in that seed's wiring. Cross-axis weights were small. Applied
online, the signal is weak and noisy. In the no-core ablation (3 seeds) the tracker score per
minute climbs from −0.47 (minute 1) to −0.05 (minute 10), hovers near −0.1 until minute 18,
then falls back to −0.28. Learning reaches about the "stand still" level after 6–10 minutes and
does not hold.

**Four learner fixes were each needed before anything learned (all measured without a core;
details under Dead ends).**
1. The wiggle is the pre-clip noise. Using `a − μ` after clipping drove the policy into
   saturation (tracker −0.58, V pinned at −1/(1−γ)).
2. The critic step is normalised by `max(z·φ, φ·φ)`. Without it, |δ| reached 5 whenever the body sat still.
3. Differential TD (valence minus its 30-s average). Without it the critic's bias needed
   many minutes (−13 of −46 after 3 minutes), and the actor learned from that bias.
4. Forgetting of the actor (τ = 100 s), against the "pinned in a corner where the valence is
   flat" trap. Plus the `dON/dOFF` change channels, which let a linear critic see approach.

**The spiking core: the information gets in, but the readouts cannot learn from it.**
- *Encoding is fine for a batch decoder.* A ridge regression fitted on 1.5 minutes of tracker
  data recovers the current ON/OFF channels from the 500 traces with R² 0.77 (plastic core)
  and 0.97 (frozen core). The change channels give R² 0.66 / 0.73.
- *Nothing is mixed.* 225 of 500 neurons receive direct input. Their traces are explained by
  the senses (last 5 ticks) with median R² 0.60 (plastic) / 0.72 (frozen). The other 275
  neurons carry no sense information (median R² −0.01 to −0.02). With the owner's default
  wiring and noise, the recurrent network spreads noise, not signal. The liquid is a noisy copy
  of its input plus 275 pure-noise features.
- *Dense noisy features stop the three-factor rule.* The same no-core brain with 484 extra
  white-noise features (the core's feature count) lost all tracker learning: mean raw valence in
  the last 5 minutes −0.89/−0.92/−0.92 instead of −0.54/−0.55/−0.68 (seeds 0/1/2). This is
  the failure seen with the core, reproduced without spikes. Branch 2 learns the tracker with
  800–2000 features that are sparse and deterministic, so the problem is not the number of
  features. It is that every feature is always active and mostly noise.
- *With the core, the actor weights stay tiny.* Summed |W| was 2.5–3.9 over 500–1000 weights
  (0.003–0.005 per weight; scale-0.5 test runs). Without the core it was 0.09–0.44 per weight
  (tracker 0.12, cartpole 0.44, drone 0.09, arm 0.12), except forager (0.003).

**What the living plasticity costs.** Homeostasis (adaptive thresholds, synaptic scaling) adapts away
sustained input. A 1-s, 2-nA stimulus leaves its neurons nearly silent for more than a second
afterwards (θ −42.6 mV against −49 mV mean). The sustained camera channels are decoded with
R² 0.60–0.68 against 0.96–0.97 frozen, and the neurons with R² > 0.5 drop from 206 to 144.
In return, homeostasis keeps the core in the same working range in every body. The living core
fired at 13–20 Hz in all 14 lives. The frozen core fired at 22–28 Hz, and at 75 Hz in forager,
whose 49 sense elements (196 channels) drive it hard. For "any body with any sensors" that matters,
even though it did not show up in the scores here.

**What the living core adds.** Nothing measurable in this configuration: the readout does not
learn from it in any world, so its fading memory never gets a chance on `blink` (see Results).
The adaptive-threshold afterimage is a seconds-long memory, but it is a negative image of the
input and the readout never learned to use it.

## Dead ends

All rows are full-length lives with 2 seeds unless marked; the numbers are the bench's
`final` score (last 5 minutes; 0 = better of still/random, 1 = expert). Rows marked
"no core" ran with `core=False`, which is fast (0.1 ms/tick) and was where the learner got
debugged.

| what I tried | measurement | why dropped / what it taught |
|---|---|---|
| First version (no core): wiggle = `a − μ` after clipping, critic and actor step `0.1/P̄`, λ = 0.9 | tracker −0.58, cartpole −0.38 (scale 0.25); critic V = −50 = −1/(1−γ): the puck sat pinned at a wall with saturated commands | Clipped wiggles are lopsided near ±1. Together with the early critic bias they drove the policy into saturation. Switched to the pre-clip noise as the wiggle (zero mean). |
| Smaller rates (critic 0.003–0.01, actor 0.002–0.01), no core | tracker −0.43 to −0.51, cartpole −0.02 to −0.42 | Nothing learned in 20 minutes. |
| λ ∈ {0.9, 0.98, 1.0} × noise time {0.2, 0.5 s} × actor rate {0.001, 0.004}, no core | tracker −0.45 to −0.51 | Nothing learned. |
| Diagnostic: actor frozen, three-factor update summed over 10 minutes of tracker | correct sign on all four weights that matter (each thrust ← own-axis velocity and offset) in seed 0's wiring | The rule's *direction* is right. The problem was magnitude and stability. |
| Watching the critic (λ 0.98, rate 0.01) | \|δ\| 0.5 → 5 on a valence range of ±1; V jumping between −10 and −48 | Critic unstable whenever the body sat still (features constant and far from their means, ‖φ‖² ≫ P̄). Replaced by the normalised step (`reach`). |
| Normalised critic, plain discounted TD | critic bias only at −13 after 3 min (true value ≈ −46) | Too slow. Switched to the differential TD error with r̄ (30 s); V then stays near 0 and \|δ\| fell to 0.25. |
| Differential TD, rate sweep (no core) | tracker mostly −0.4 to −0.5; best −0.13 (one setting) | Puck ended up pinned in a far corner where the valence is flat (≈ −1 beyond d ≈ 1.5), δ died and the saturated policy kept it there. |
| Actor forgetting τ ∈ {30, 100, 300 s} × actor rate {0.001, 0.003, 0.01} (no core) | tracker −0.21 to −0.43, best at τ = 100 s, rate 0.003; cartpole −0.06 to −0.19 | Kept (τ = 100 s): it gets the policy out of the corner trap. |
| ON/OFF of the change (`max(±dx, 0)`) → change of ON and of OFF (`dON`, `dOFF`) (no core) | tracker −0.13 (σ 0.6); in one 10-minute seed-0 run the raw valence rose from −0.95 to −0.06 between minutes 4 and 10 | Kept. The first visible learning curve: `dON + dOFF = d\|x\|` lets the linear critic reward approach at once. |
| Variants on top (3 seeds, no core): actor rate 0.002 / 0.005 with τ 300 s; noise time 0.5 s; λ_actor 0.9 | tracker final −0.40, −0.13, −0.25, −0.39 | No clear winner over the defaults. Variance between seeds is as large as the effects. |
| Core with the learner above (gain 1 nA, traces 50 ms) | scale 0.5: tracker −0.55, cartpole −0.17, arm −0.06; actor \|W\| summed over 1000 weights ≈ 3 | Nothing learned. |
| Core, gain 3 nA, traces 100 ms, actor rate 0.01 / 0.03 | scale 0.5: tracker −0.55 / −0.56, cartpole −0.21 / −0.28 | Nothing learned. Stronger input and smoother traces did not rescue it. |

## Weak spots and why

In short: the readout learns nothing from the core in any body, so every life measures what
exploration noise with σ = 0.6 does to that body.

- **tracker and every tracker life** (`motor_flip`, `plug_sensor`, `lose_sensor`, `plug_motor`,
  `junk`, `blink`, `two_bodies` body a): −0.36 to −0.50. The "still" reference is the floor (the
  target wanders around the centre). The exploration noise alone drifts the puck to the walls, where
  the valence is ≈ −1 and flat, so there is nothing to learn from. Even without a core, learning is
  slow and seed-dependent (−0.17).
- **cartpole**: −0.24. The noise knocks the pole over more often than doing nothing. The fall gives a
  strong TD error (|δ| ≈ 1.6), but the actor does not turn it into a balancing policy within 20
  minutes, with or without a core (−0.13).
- **drone**: ≈ 0. The flight controller keeps the body upright whatever the stick does, so noise
  costs little. Hovering needs a learned throttle bias (+0.375) and offset-to-tilt mapping. Neither
  was learned.
- **forager**: ≈ 0. Rewards come only from bites, so the TD error is mostly silent (|δ| 0.08) and
  the actor weights stay near zero (summed |W| 0.58). `rule_swap` is the same story: there is
  nothing to swap.
- **arm** (and `arm_flip`, `two_bodies` body b): ≈ 0. The needed command is the offset rotated by
  the arm's current Jacobian, a product of the senses. A linear readout of the channels cannot
  express it, and the core does not provide the products (its non-input neurons carry no sense
  information).
- **adaptation, plug, memory**: 0 by construction. They measure changes relative to a learned
  level (e.g. `kept` needs `before − shock > 0.15`), and there was none.
- **state (blink)**: −0.44 while hidden. The core's only seconds-long memory is the adaptive-threshold
  afterimage, and the readout never learned to use even the visible target.
- **cost**: 5.0–5.7 ms per tick measured alone, above the 5 ms guideline, and up to 13 ms when the
  machine is busy. The network itself takes 3.6–3.9 ms of that.

## Next ideas

Ranked by how much I expect each to change the score, with what it should fix.

1. **Make the core mix, or stop asking it to.** In the measured configuration, neurons without
   direct input carry no sense information (median R² −0.01). The recurrent network spreads
   noise, not signal. Options inside this root: (a) stronger recurrent excitation or clustered
   (assembly) wiring, so input-driven activity spreads and mixes; (b) read out pooled assemblies
   (the mean trace of the neurons a channel feeds, or random pools of 10–20) instead of 500
   single neurons. Should fix: the 275 pure-noise features and the per-neuron noise that, per the
   noise-feature test, stop the three-factor rule from learning at all.
2. **A direct path next to the core** (readout sees the sense channels *and* the traces). Then the
   core becomes an addition instead of a bottleneck, and the ablation measures what its features
   add on top (expected place: blink, arm). Should fix: the core version scoring below the
   no-core version. Its cost is that it changes the root's "readout from spikes only" design.
3. **A better learner, shared by both arms.** Even without a core, the learner only beats the floor on drone and is
   slow and seed-dependent on tracker. Branch 2 (reinforcer) reaches tracker +0.83 with the same
   actor-critic skeleton. Ideas to port that fit a spiking story: credit only the noise
   *innovation* (what was not predictable from the previous wiggle), a bounded step
   (overshoot-bounded, Elsayed et al. 2024 as used in branch 2), sparse k-winner features
   (a few active cells at a time instead of dense noisy traces), and |x|-type features.
   Should fix: no-core tracker −0.17, cartpole −0.13, arm ≈ 0.
4. **Protect the input stage from homeostasis.** With plasticity on, sustained channels (the
   camera offset) are decoded with R² 0.60–0.68 against 0.96–0.97 frozen, and the number of
   informative neurons drops from 206 to 144. Freezing threshold adaptation on input-receiving
   neurons (or slowing it 10×) should keep the "living" recurrent plasticity without eroding the
   input code. Should fix: the measured cost of `plastic=True`.
5. **Fully spiking actor (TD-LTP, Frémaux et al. 2013) and dopamine-gated STDP in the core.** Not
   tried. Only worth it once 1–3 make the linear readout learn from the core; with the dense-noise
   problem a spiking actor would add more noise, not less.
6. **Out of scope for this root, noted for the others.** A forward model would give a much
   stronger learning signal than the TD error. The frozen-actor test showed the right direction
   arriving very slowly. Replay could reuse the scarce reward events in `forager`.
