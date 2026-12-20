# Round 1 — architecture ideas (Fable 5.2)

Focus area: unconventional and cross-disciplinary approaches. Written 2026-12-18.

## How to read this

- Citations were checked by web search today, except a few textbook-level classics cited from memory (Kanerva 1988 and 2009, Sussillo & Abbott 2009, Yu & Dayan 2005, Benna & Fusi 2016).
- Idea 1 was sanity-checked with a throwaway simulation, run in memory with nothing saved to the repository. The appendix has the numbers. Nothing else here has been run; all costs and run times are estimates.
- Ideas 1–8 come from my focus area. Ideas 9 and 10 are what I believe has the best chance, from any field. Ideas 1 and 2 are `[WILD]`.
- Every idea is held to 350 words, so each is terse. Terms used throughout:
  - **z**: the brain's state for this tick: normalised sensor values, a few leaky averages of them, and the previous action.
  - **Body map**: a learned model of "state + action → next state".
  - **Want map**: a learned model of "state → valence now" and "state → valence to come" (the value V).
  - **TD**: temporal-difference learning. **RLS**: recursive least squares, which is exact online linear regression.
  - **Tag**: a small known wiggle added to a motor command.
  - **Innate / learned**: unless an idea says otherwise, the rules and random wiring are innate and every weight is learned.

---

# Part 1: 10 ideas

### Idea 1 — Humming Motors `[WILD]`

**Pitch.** Every motor hums its own quiet note: a tiny wiggle at its own frequency, added to its command. A sensor that "sings along" is moved by that motor; the echo's sign and loudness say how. The brain always knows its current wiring.

**Mechanism.** Actuator j: tag frequency ω_j (distinct, 3–12 Hz), amplitude a_j. G: gain map from actuators to state. V: critic.

```
u_j   = clip(π_j + a_j·sin(ω_j·t))
G_ij += β·(Δz_i·sin(ω_j·(t−dt))·2/a_j − G_ij)    # lock-in: fast, noisy
Δz    ≈ A·[z,1] + G·u                            # regression: slower, robust
π     = clip((ρ + GᵀHG)⁻¹·Gᵀ∇V)                  # Newton step on V; H = −∇²V
δ     = valence − r̄ + V(z′) − V(z)               # TD trains V
```

- Without the hum, commands depend only on z, so G cannot be identified.
- Sign disagreement between lock-in and regression means "body changed": regression uncertainty is reset (untested).
- Innate: tags. Learned: G, V.

**Fit.**
- Live: probing never stops.
- Always learning: G every tick, V by TD.
- Sensors: new row of G in seconds.
- Actuators: new tone, new column; a reversal flips one sign.
- General: assumes only that motors move sensors quickly.

**Evidence.** Krstić & Wang 2000 (Automatica): stability proof for extremum seeking (sinusoidal probing plus demodulation acting as gradient descent). Doya 2000 (Neural Computation): a value-gradient policy with learned input gain swung up a cart-pole. Fiete, Fee & Seung 2007 (J. Neurophysiology): birdsong learning as perturbation-based gradient estimation. Closest known: multivariable extremum seeking; untried as a brain's port layer, to my knowledge.

**Risks.** My check (appendix): with clean sensors the lock-in fixed a reversed cart-pole motor in 0.2 s; with noisy velocity sensors the same quiet hum failed, and regression needed 5 s and 7 falls. Only 5–20 distinct tones fit at 50 Hz. Swaps untested.

**Minimal prototype.** 250 lines; tracking, then cart-pole. First sign: after a reversal the score recovers within 5 s, V untouched.

**Combines / conflicts.** Port layer for 10 and 9; alarm for 6; trader type for 2. Filter the hum from 4's inputs.

### Idea 2 — Brain Bazaar `[WILD]`

**Pitch.** The brain is a marketplace. Small specialist models ("traders") bet on each sensor's next reading. Good predictors get rich and steer the body; bad ones fall silent but keep savings. Back in an old body, the old specialist leads again within a second.

**Mechanism.** Trader k: a small complete learner (body map, want map, policy) with wealth w_km and savings s_km in market m (one per sensor channel, plus valence).

```
price_m = Σ_k w_km·p_km(y_m)            # brain's prediction
w_km   ← w_km·p_km(y_m) / price_m       # settle bets (Bayes' rule)
s_km   ← (1−ρ)·s_km + ρ·w_km            # savings, ρ ≈ 10⁻⁴
w_km   ← (1−α)·w_km + α·s_km/Σ_k s_km   # refund, α ≈ 10⁻³
```

- Responsibility r_k ∝ exp(mean_m log w_km). The richest trader steers. Learning rates scale with r_k, so poor traders hibernate unchanged.
- Birth: when reality stays badly priced for T ticks, copy the richest trader with plasticity re-opened and learning settings mutated.
- `attach` sensor: a new market with equal stakes.

**Fit.**
- Live: bets settle every tick; wealth persists.
- Always learning: only responsible traders learn.
- Sensors: one new market.
- Actuators: traders that model the new motor win.
- General: any learner can be a trader.

**Evidence.** Bousquet & Warmuth 2002 (JMLR): mixing past posteriors gives regret bounds for returning to earlier-good experts. Beygelzimer et al. 2012 (AAMAS): Kelly-betting markets perform Bayesian updating. Doya et al. 2002 (Neural Computation): predictor-plus-controller modules, gated by prediction error, controlled a nonstationary pendulum. Closest known: that paper and Forget-me-not (Milan et al. 2016, NIPS); per-port markets with savings are untried, to my knowledge.

**Risks.** Worlds differing only in valence rule separate slowly. The outgoing trader is polluted for a few ticks before its wealth collapses. The birth threshold is delicate: too low fragments, too high overwrites.

**Minimal prototype.** 200 lines around 16 copies of idea 10's simplest learner. First sign: after bodies A→B→A, the old trader leads within 2 s at its pre-switch score.

**Combines / conflicts.** Wraps 10, 1, 4, 9; uses 6's surprise; competes with 5.

### Idea 3 — Hypervector Port Bus

**Pitch.** Every sensor gets a random "address" in a space of thousands of dimensions. All readings are added into one fixed-width vector, like voices on one radio band that can still be told apart. Sensors come and go; the core is never rewired.

**Mechanism.** Bus b ∈ ℝ^D, D = 4096. Port element i has a random key k_i ∈ {±1}^D/√D, a normalised value x̃_i and a trust gate g_i ∈ [0,1].

```
b   = Σ_i g_i·x̃_i·k_i        # bind and bundle
x̂_i = Σ_{j≠i} β_ij·x̃_j      # "gossip" between sensors
a   = top 1% of A·b          # 20 000 sparse units; A fixed random
```

- Failure: a flat sensor, or one far from its gossip prediction, gets g_i → 0; its key then carries x̂_i (a phantom sensor).
- `attach`: g = 0 for 3 s, then ramps to 1.
- Outputs: linear readouts of a; delta rule on active units only.
- Actuator j: u_j = tanh(k_j·o) for output hypervector o.

**Fit.**
- Live: only with a recurrent core (idea 5).
- Always learning: sparse local updates.
- Sensors: a new key; failures become phantoms.
- Actuators: a new key on the output vector.
- General: a frozen encoder's embedding is just more elements.

**Evidence.** Kanerva 1988 (MIT Press), 2009 (Cognitive Computation): random high-dimensional codes tolerate noise and component loss. Bricken et al. 2023 (ICLR): a network derived from sparse distributed memory learns continually without replay or task labels. Mitrokhin et al. 2019 (Science Robotics): percepts and motion bound in hypervectors for drone ego-motion.

**Risks.** This is random features plus sparse coding; gains over a plain random-feature network may be small. Crosstalk grows as √(elements/D). A new port shifts some sparse codes: small disruption, not zero.

**Minimal prototype.** 200 lines; TD actor-critic on a, against the same on raw inputs. First sign: silently killing one of two redundant sensors costs under 10% and needs no relearning.

**Combines / conflicts.** Front end for 5, 10, 4; fills 9's missing dimensions. Idea 1's hum must be filtered first.

### Idea 4 — Compression Neurons

**Pitch.** Every neuron tries to compress (predict) the sensor stream. Each predicts the target itself and is corrected on the spot, without backpropagation. The situation selects which weights a neuron uses, so new situations train different weights than old ones.

**Mechanism.** One Gaussian Gated Linear Network per sensor channel, and one for valence, predicts the next change from s = [z, action]. Each neuron receives Gaussian predictions (μ_i, σ_i²) from the layer below; 4 fixed random hyperplanes on s select one of its 16 weight vectors, w_c.

```
σ⁻² = Σ_i w_ci/σ_i²,   μ = σ²·Σ_i w_ci·μ_i/σ_i²     # product of Gaussians
w_c ← project(w_c − η·∇[−log N(y; μ, σ²)])          # local, convex; only the active w_c
```

- Acting: plan as in idea 10; σ gives uncertainty for free.
- Curiosity = compression progress: slow-average loss − fast-average loss.
- `attach`: a new network for the channel. Old neurons ignore the new input (hyperplane coefficient zero), so nothing changes; neurons added at weight zero use it.

**Fit.**
- Live: weak alone; add idea 5.
- Always learning: built for single-pass online learning.
- Sensors: zero-disruption attach.
- Actuators: a new input, same trick.
- General: predicts any stream.

**Evidence.** Veness et al. 2021 (AAAI): locally trained Gated Linear Networks nearly matched elastic weight consolidation against forgetting on permuted MNIST. Budden et al. 2020 (NeurIPS): the Gaussian version is competitive on regression (over many passes) and contextual bandits. Wang et al. 2020 (NeurIPS): adding Forget-me-not removed forgetting without task boundaries. Veness et al. 2011 (JAIR): compressor plus planner learned small discrete worlds.

**Risks.** Random hyperplanes carve retina-sized inputs poorly. A reversed motor is the same situation with a new answer: overwritten unless idea 2 separates it. No closed-loop control result known to me.

**Minimal prototype.** 3 layers × 32 neurons per channel, 300 lines. First sign: cart-pole one-step prediction beats linear RLS within 60 s; world-A error does not rise after learning world B.

**Combines / conflicts.** Drop-in maps for 10; trader type for 2. Overlaps 9: both learn locally.

### Idea 5 — Conceptor Reservoir

**Pitch.** A pool of randomly wired recurrent units, never reset, holds the recent past like ripples on a pond. Only the read-out wires learn. A "conceptor" marks which ripple directions an old skill uses; new learning may only use the free ones, and the brain can report how full it is.

**Mechanism.** N = 1000 units; W fixed, spectral radius near 1; readouts trained by RLS.

```
x   ← (1−a)·x + a·tanh(W·x + W_in·b + bias)     # b = bus or z
C_c = R_c·(R_c + α⁻²·I)⁻¹                        # conceptor of context c; R_c = average of x·xᵀ
F   = I − (C_1 ∨ C_2 ∨ …)                        # free space (∨ = conceptor OR)
ΔW_out ← ΔW_out·F                                # old contexts' outputs stay fixed
```

- Memory in use: trace(I − F)/N.
- Context detection: evidence e_c = xᵀ·C_c·x. All low while prediction error is high: start a new conceptor.
- Variant: the existing spiking network as reservoir (spikes low-pass filtered; 200 network steps per tick). It already carries the past; it lacks a trained readout.

**Fit.**
- Live: this is the persistent recurrent state.
- Always learning: readouts every tick, shielded by F.
- Sensors: through W_in.
- Actuators: one new readout row.
- General: generic temporal features.

**Evidence.** Jaeger 2014 (arXiv:1403.3369), 2017 (JMLR): conceptors store many patterns in one reservoir and measure remaining capacity. He & Jaeger 2018 (ICLR): conceptor-shielded training beat two anti-forgetting methods on permuted MNIST. Sussillo & Abbott 2009 (Neuron); Nicola & Clopath 2017 (Nature Communications): chaotic rate and spiking networks get useful readouts from online RLS.

**Risks.** Not shown in closed-loop reinforcement learning, to my knowledge. A reversed motor stays in the same subspace, so conceptors miss it. Memory fills up. Generic features make precise control sample-hungry.

**Minimal prototype.** N = 500, 250 lines; tracking → cart-pole → tracking. First sign: world-1 prediction error is unchanged after learning world 2 with F, worse without.

**Combines / conflicts.** Live core for 10, 1, 3. Competes with 2: conceptors separate sensory statistics, markets separate dynamics.

### Idea 6 — Glial Tide

**Pitch.** Beside its fast neurons the brain gets slow "chemical weather": signals such as "things are surprising", "this motor stopped obeying" or "all is well, set this in stone". They never compute actions; they decide when, where and how fast everything else learns.

**Mechanism.** Wraps any learner; e_i is port i's normalised prediction error.

```
surprise   S   = avg_1s(|e|) / avg_5min(|e|) − 1
precision  p_i = 1 / avg_30s(e_i²)
futility   Ȧ_j = |effect error of motor j| − θ − A_j/τ                  # τ ≈ 10 s
stiffness  Ω̇_w = |Δw|·[valence above average, S ≈ 0] − Ω_w/τ_Ω         # τ_Ω ≈ hours
```

- S > 0: learning rates and exploration × (1 + κ·S); S high for 2 s requests a new specialist (idea 2).
- p_i weights port i everywhere; a dead sensor fades out unannounced.
- A_j > 1: motor j's policy gain → 0 for 1 s; its tag and body-map plasticity are boosted.
- Each weight learns at rate η/(1 + Ω_w); surprise overrides stiffness.

**Fit.**
- Live: slow state outlasting everything else.
- Always learning: fast when surprised, stable when calm.
- Sensors: precision handles noisy, dead and new ports.
- Actuators: futility detects reversed or dead motors.
- General: needs only error and valence statistics.

**Evidence.** Mu et al. 2019 (Cell): zebrafish astrocytes accumulate evidence that swimming is futile over many seconds, then suppress it. Yu & Dayan 2005 (Neuron), a theory: acetylcholine signals expected, noradrenaline unexpected uncertainty. Kaplanis et al. 2018 (ICML): the multi-timescale synapses of Benna & Fusi 2016 (Nature Neuroscience) reduce forgetting in RL without task boundaries.

**Risks.** A plasticity burst at a context switch erases what should be kept, unless idea 2 catches it. Eight constants must hold in every world. Stiffness can freeze a habit that later turns harmful.

**Minimal prototype.** 80 lines around any learner; A/B test on motor reversal and food→poison. First sign: recovery time halves at equal steady-state score.

**Combines / conflicts.** Modulates every idea; alarms for 2, probe strength for 1. Adds hyperparameters.

### Idea 7 — Keep-Options-Open Drive

**Pitch.** Before any reward arrives, the brain already prefers situations where its actions make the most difference to what happens next: where it has the most "say". A fallen pole or a crashed drone offers none; a balanced pole offers the most. That gives sensible behaviour before, and beside, valence.

**Mechanism.** Needs a local linear body map, z′ ≈ A·z + B·u, with noise covariance Σ (from idea 10, 9 or 1).

```
J_n     = [A^(n−1)·B, …, A·B, B]              # effect of the next n ≈ 10–25 actions on the state
E(z)    = Σ_i ½·log(1 + λ_i·p_i)              # λ_i: squared singular values of Σ^(−½)·J_n
                                              # p_i: action power shared by water-filling
r_total = valence + β·(E − mean_E)/std_E
```

- E is "empowerment": the channel capacity from my next n actions to my future sensors.
- r_total replaces valence in the planner and the critic.
- Take the minimum E over the model ensemble, so the planner does not chase model errors.

**Fit.**
- Live: recomputed every tick.
- Always learning: follows the body map.
- Sensors: new rows of J_n; Σ discounts noisy ones.
- Actuators: new columns raise E, drawing the brain to use them.
- General: defined for any body.

**Evidence.** Klyubin, Polani & Nehaniv 2005 (IEEE CEC): defined empowerment. Jung, Polani & Stone 2011 (Adaptive Behavior): with a learned model it balanced a pole without any reward. Wissner-Gross & Freer 2013 (Physical Review Letters): a related "causal entropic force" stabilised a cart-pole; broader claims drew published criticism.

**Risks.** Empowerment measures control, not goodness: it can pull away from a target at the workspace edge. One β must suit all worlds. Useless until the body map is decent; neutral for the forager.

**Minimal prototype.** 80 lines on idea 10; cart-pole with the valence wire cut. First sign: balance time far above random, and E peaks at upright.

**Combines / conflicts.** Needs 10 or 9; pairs with 4's curiosity. Can oppose valence, so β stays small.

### Idea 8 — Evolved Learning Rule

**Pitch.** Nobody hand-designed the brain's learning rules; evolution searched for them. Do the same: search for a local learning rule on thousands of random toy bodies, scoring each candidate by how fast a randomly wired brain learns and re-learns with it. The winner becomes the fixed "genome".

**Mechanism.** One identical recurrent module per port element (shared weights: any number and order of ports), plus a core. Every synapse is plastic:

```
Δw_ij = η·m·(A·pre_j·post_i + B·pre_j + C·post_i + D)     # with an eligibility trace
m     = tiny network of valence, its change, local activity
```

- Genome, 10²–10³ numbers: A–D and η per synapse class, modulator weights, time constants. Weights are random at birth, never inherited.
- Search at design time: evolution strategy, population 256. Fitness: lifetime valence in generated bodies (random plants, 1–4 motors, scrambled sensors) with mid-life reversals and sensor loss, minus late-life instability.
- On the bench the genome is frozen.

**Fit.**
- Live: recurrent; plasticity never off.
- Always learning: yes, but the rule itself was trained by evolution.
- Sensors, actuators: shared modules ignore count and order.
- General: as general as the training bodies.

**Evidence.** Najarro & Risi 2020 (NeurIPS): evolved Hebbian rules taught a randomly initialised network quadruped walking within 100 steps, despite unseen leg damage. Floreano & Urzelai 2000 (Neural Networks): evolving plasticity rules instead of weights made robots more robust to change. Yaman et al. 2021 (Evolutionary Computation): the same for a forager under changing conditions. Tang & Ha 2021 (NeurIPS): shared per-sensor modules survive re-shuffled inputs.

**Risks.** Meta-overfitting: bench worlds must be held out. Rules found on short lifetimes often go unstable on long ones. Days of compute; opaque result. A strict reader counts evolution as training.

**Minimal prototype.** Two layers, random 1–2-D tracking plants with sign flips; 400 lines, hours on 28 threads. First sign: faster recovery from an unseen reversal type than a hand-set reward-modulated Hebbian rule.

**Combines / conflicts.** Cheaper: evolve only 6's constants or 2's settings. Conflicts with a strict "no training phase".

### Idea 9 — Lifelong Diary

**Pitch.** Write everything down and forget nothing. Every moment is stored as "situation, action, what happened next, how it felt". To act, the brain looks up the most similar moments, fits a tiny model to them, and plans with it. Nothing old is overwritten, so nothing old is forgotten.

**Mechanism.** Each tick appends (time, z, u, z′, valence, ports present): about 1 GB per day.

```
neighbours     = 50–200 records nearest to z          # absent or failed dimensions left out
weight(record) = kernel(distance) × trust(era)
trust(era)     = how well that era's records predict the last second
local fit:       z′ ≈ A·z + B·u + c;  valence ≈ quadratic(z)
```

- Distance uses a learned relevance per dimension.
- Motor reversed: the old era mispredicts and loses trust within a fraction of a second. Old body back: trusted again at once.
- Act by short-horizon planning on the local fit.
- Each record stores its valence-to-come, improved by backups in spare compute: replay beside life, never instead of it.

**Fit.**
- Live: weak alone; add idea 5.
- Always learning: every tick stored; no forgetting by construction.
- Sensors: masking handles new and lost ports.
- Actuators: local fits use recent records.
- General: assumes nothing; suffers in high dimensions.

**Evidence.** Atkeson, Moore & Schaal 1997 (Artificial Intelligence Review): locally weighted "lazy" learning for robot control, without interference between regions. Schaal & Atkeson 1994 (IEEE Control Systems): a robot learned juggling in 40–100 trials from memory-based models. Blundell et al. 2016 (arXiv:1606.04460): episodic control learns much faster than deep RL early on.

**Risks.** Nearest neighbours degrade with dimension (retina, embeddings). Cost grows with age. No extrapolation beyond visited states. Trust can flicker between eras.

**Minimal prototype.** Brute-force NumPy search to 10⁶ records, 250 lines, an estimated 10–30 ms per tick. First sign: cart-pole balanced within 60 s of life; after A→B→A, no relearning.

**Combines / conflicts.** Memory for 2, data for 10. The control arm: if this plain brain matches the others, the bench is not testing generalisation.

### Idea 10 — Two-Map Brain

**Pitch.** Learn two maps: a body map ("if I do this, my sensors change like that") and a want map ("this feels good"). To act, imagine many short futures with the first and start the one the second likes best. A reversed motor breaks only the body map; a changed rule only the want map.

**Mechanism.**
- Body map: 5 online regressors, Δz = W_m·φ(z, u), on 300 random Fourier features (control-affine), updated by Kalman/RLS. Their disagreement is the uncertainty.
- Want map: valence model r̂(z) by RLS; value V(z) by TD.

```
δ     = valence − r̄ + V(z′) − V(z);   w += α·δ·trace;   r̄ += α_r·δ
score = Σ r̂(ẑ) + V(ẑ_H) + c₁·disagreement − c₂·|u|²      # one imagined future
```

- Each tick: 512 futures of 20 ticks, pink-noise variations of the last plan; reweight by score; execute the first action.
- `attach`: a sensor adds an output and zero-weight features; an actuator adds an action dimension that curiosity makes the planner try.

**Fit.**
- Live: weakly; state is z plus the running plan.
- Always learning: every tick; retention needs idea 2 or 9.
- Sensors: benefit shows as lower model error.
- Actuators: explored through curiosity.
- General: nothing task-specific.

**Evidence.** Deisenroth, Fox & Rasmussen 2015 (IEEE PAMI), PILCO: cart-pole swing-up from 17.5 s of experience. Chua et al. 2018 (NeurIPS): model ensemble plus sampling planner matched model-free results with 8–125× fewer samples. Wu et al. 2022 (CoRL): a real quadruped learned to walk in 1 hour with a world model.

**Risks.** The planner exploits model errors. Sparse or delayed valence leans on V, the slowest part. Random features stall on retina-sized inputs. One setting must suit all worlds.

**Minimal prototype.** 500 lines of NumPy, an estimated 10–40 ms per tick; tracking, cart-pole, drone. First sign: cart-pole balanced within 60 s; after a reversal, body-map error recovers in seconds, V untouched.

**Combines / conflicts.** The hub. Plug in 1 (action column), 2 or 9 (retention), 4 or 5 (maps), 6 (modulation), 7 (drive), 3 (bus).

### Left out on purpose

- **Valence as noise in the existing spiking network** (pain = unpredictable stimulation, relief = silence, plain STDP does the rest). Sinapayen, Masumori & Ikegami 2017 (PLoS ONE) showed it for wall avoidance with small networks. I dropped it because the evidence stops at toy tasks and it has no answer to scrambled multi-motor bodies. It remains the cheapest experiment on the existing code, at roughly 40 lines.
- **Plain STDP as the learner.** The measured negative result already answers this. In this list, spikes are useful as a reservoir (idea 5 variant), not as the learning rule.

---

# Part 2: my top 3

1. **Two-Map Brain (idea 10).** It has the highest chance of real scores within days. The same recipe, a learned model plus short-horizon planning, has repeatedly learned cart-pole-class tasks from seconds to minutes of data, and the bench's sensory-prediction score is its native output. Its split matches the bench's events one to one: motor events hit only the body map, rule changes only the want map. It needs idea 2 or 9 for retention. If it fails, the failure can be located, because body-map error, want-map error and planning loss can each be measured.

2. **Brain Bazaar (idea 2).** "Always learning without forgetting" is the hardest of the five properties, and no single online learner has it. The bazaar adds it to any learner in about 200 lines and rests on proven online-learning theory. Its central claim is one clean experiment (A → B → A). The nearest robot result I know is Nagabandi, Finn & Levine 2019 (ICLR): a growing mixture of dynamics models handled motor failures, but it started from a meta-learned prior, which this brain does not have. If the bazaar fails, we learn that prediction error alone cannot carve experience into contexts, which would redirect the whole project towards other context signals.

3. **Humming Motors (idea 1).** It is the cheapest test of a strong claim: that a body's wiring can be kept current by probing instead of relearning. It targets three bench events directly (reversal, swap, new actuator). My check already shows the promise (about 0.2 s recovery with clean sensors) and the weak point (sensor noise), so the experiment is well aimed. It works as a small complete brain with a critic, and as the port layer of idea 10.

Runner-up: **Lifelong Diary (idea 9)**. If only the bench score counted, I would rank it third, because it carries the least design risk for retention. I rank it lower because it scales worst to rich sensors and is the least "live". It should be built anyway as the bar the others must beat.

---

# Part 3: one complete system

A two-map brain with humming ports, a bazaar of specialists and a diary.

```
 sensors ─► PORT ADAPTERS ─► BUS (fixed width) ─► LIVE CORE (reservoir, never reset) ─► state z
            normalise, trust gate,                                                        │
            gossip / phantom values                                                       ▼
                               ┌─────────── BAZAAR: specialists 1…K ───────────┐
                               │ body map: (z, u) → z′                         │──► predictions
                               │ want map: z → valence, value V                │    (exposed to the bench)
                               │ wealth and savings in one market per port     │
                               └──────────────────────┬────────────────────────┘
 DIARY (append-only) ◄── every tick                   ▼
   └─ background replay: audit and         PLANNER: 512 imagined futures of 0.4 s
      repair specialists                              │ first action
                                                      ▼
 motors ◄─ ACTUATOR ADAPTERS: add hum, check echo (gain map G) ◄─┘

 GLIAL TIDE (slow): surprise, precision, futility, stiffness
   └─► gates learning rates, probing strength and the birth of specialists
```

**What learns, and how**

| Module | Learns | Rule |
|---|---|---|
| Port adapters | scale, trust, gossip | running statistics, RLS |
| Live core | nothing (fixed random wiring) | none, so it cannot forget |
| Body map | next state | Kalman/RLS on random features; the hum keeps it identifiable |
| Want map | valence, value | RLS; average-reward TD(λ) |
| Bazaar | who is responsible | settlement of bets, savings, births |
| Diary | everything, verbatim | append; replay in spare compute |
| Glial tide | when and where to learn | slow averages and thresholds |

**A new sensor at runtime**

1. `attach` creates an adapter with a fresh key. Trust gate at 0.
2. Probation, about 3 s: the normaliser settles and the gossip model learns to predict the new sensor from the old ones and the reverse.
3. A new market opens. Every specialist gets inputs for the sensor with zero weights, so nothing changes yet.
4. The gate ramps up over about 10 s. The tide grants a local critical period: 10× learning rate on weights from this port only. Stiffness protects the rest.
5. The port must pay rent. If it does not lower the prediction error of valence or of other ports, its precision stays low and it is ignored.

A new actuator gets a free tag frequency. Within seconds the echo fills its column of G, the planner gains a dimension, and curiosity pulls the brain to try it. A failed sensor loses precision and is replaced by its phantom value.

**The first minute of life**

- 0–5 s, listen. No commands. Normalisers settle and each sensor's noise floor is measured, so later the brain can tell its own effects from the world's.
- 5–20 s, hum. Each motor starts its tag quietly and raises it until some sensor echoes. G fills in: which sensors each motor moves, which way, how strongly.
- 20–60 s, play. Pink-noise movements, scaled down whenever valence falls fast. The body map learns from every tick. The want map starts as a plain regression of valence on z. The first specialist is born. Planning switches on with a 0.1 s horizon, growing to 0.4 s as one-step error drops below the "nothing changes" guess.

**How it avoids forgetting**

1. The recurrent core and the keys are fixed, so they have nothing to forget.
2. Only the responsible specialist learns. The others hibernate, and their savings bring them back within a second when their world returns.
3. The diary is the ground truth. Replay checks that each old specialist still predicts its own era, repairs pollution from context switches, and can rebuild a deleted specialist.
4. Inside one context, stiffness consolidates what has worked for hours.

Cost (estimated, not measured): 20–50 ms per tick in NumPy, around real time on the CPU. Replay uses spare threads.

---

# Part 4: critique of the test bench

**What would score well without being live, general and always learning**

- **Recognising the world.** There are five known worlds. A brain can identify each from port counts and signal statistics and switch between five built-in controllers. Scrambling the element order does not prevent this, and tuning hyperparameters on these same worlds is a milder form of the same thing.
- **No memory needed.** All five worlds can probably be solved by a memoryless mapping from the current senses to actions. "Live with recurrent loops" is then never required and never measured.
- **Checkpoint switching.** Save the weights per body, keyed by port names, and reload them on return. This passes the retention test with no integration of knowledge at all.
- **Hill climbing.** If valence is a smooth function of distance to the goal, a brain that only follows the valence gradient scores well without prediction or memory. Idea 1 alone would do this.
- **Learned early, then frozen.** Nothing checks that the brain can still learn after a long life, or that its ongoing learning is what produces the score.
- **Free crashes.** Falls and crashes cost only valence, so reckless exploration looks like fast learning. A real robot breaks.

**Three additions**

1. **Held-out worlds, a freeze test and late-life novelty.**
   - Generate final worlds from seeds that no brain builder sees: random masses, link lengths, motor gains, sensor nonlinearities, and at least one body of a new kind.
   - Re-run each event with learning frozen just before it. If the score does not drop, the brain was not using lifelong learning.
   - Introduce a new world after at least 10 simulated hours and compare its learning curve with the same world at birth. Late learning must not be slower.

2. **Variants that demand state and realism.**
   - Hide velocities, so only positions are sensed.
   - Black out sensors for 0.5–2 s and score the brain's free-running predictions.
   - Add a cue that predicts where food will appear seconds later.
   - Add sensor noise and 1–3 ticks of random delay. In my check of idea 1, clean versus noisy sensors changed the outcome completely, so the noise level should be a stated part of the bench.
   - Make sensors fail silently (stuck or noisy value, no `detach` call).

3. **Harder retention and harder valence.**
   - On return to an earlier body, re-scramble the element order and rename the ports. The brain must recognise its body by behaviour, not by labels.
   - Add a partial return: the old body with one sensor changed.
   - Measure forward transfer: a second arm with different link lengths must be learned faster than the first.
   - Make one world's valence sparse and delayed, for example poison that hurts 2 s after eating.
   - Report a damage count (falls, crashes) beside each score.

---

# Appendix: sanity check of idea 1

Not part of the idea list. A simulation of about 80 lines, run in memory.

Setup: standard cart-pole, 50 Hz, force limit 10 N, 2% random force disturbance. The value function was given (the quadratic one from linear-quadratic control), so only the port mechanism was tested, not the learning of V. The gain map started at zero. The world put the pole back upright after each fall; the brain was never reset. The motor was reversed after 90 s. "Noisy" means sensor noise of 0.002 on positions and 0.02 on velocities per reading; "very noisy" is 2.5 times that. Medians over 12–16 seeds.

| Estimator of G | Probe | Sensors | Falls in first 90 s | After reversal |
|---|---|---|---|---|
| Lock-in (0.5 s average) | 5 Hz tone, 5% | clean | 0 | sign found in 0.2 s; 0 falls (worst seed 2) |
| Lock-in (0.5 s average) | white noise, 5% | clean | 0 | 1 fall, recovered in 0.9 s (worst seed 3.9 s) |
| Lock-in (0.5 s average) | 5 Hz tone, 5% | noisy | 24 | never stable |
| Lock-in (2 s average) | 5 Hz tone, 15% | noisy | 0 | 2 falls, recovered in 1.1 s (worst seed 4.1 s) |
| Lock-in (2 s average) | 5 Hz tone, 15% | very noisy | 13 | never stable |
| Kalman regression | 5 Hz tone, 5% | clean | 0 | 10 falls, recovered in 7 s |
| Kalman regression | 5 Hz tone, 5% | noisy | 1 | 7 falls, recovered in 4.6 s |
| Kalman regression | 5 Hz tone, 5% | very noisy | 4 | 18 falls, recovered in 21 s |
| Kalman regression | none | any | 86 | never learned anything |

The medians hide a tail: in the two "noisy" rows that worked, the worst seed still had a fall about 50 s into life.

What I take from it:

- Some known probe is necessary. Without it nothing is learned, because the brain's own commands carry no independent information.
- A tone was clearly better than white noise for the lock-in. For the regression it made no clear difference.
- The lock-in is fast but fragile under sensor noise: it needed a three times louder hum and four times longer averaging to survive the "noisy" level, and no lock-in setting I tried survived "very noisy". The regression is robust but slow to accept that the body changed. Using the lock-in as the alarm that resets the regression is the obvious combination. I did not test it.
- The policy form matters. The plain value-gradient gain, Gᵀ∇V/ρ, came out about 1.7 times the optimal gain and amplified sensor noise. The Newton form written in idea 1 matched the optimal gain to within 10%.
- The regression form matters too. Plain RLS with a constant forgetting factor of 0.99 never became stable (10–20 falls in the first 90 s, no recovery after the reversal). A Kalman filter whose process noise grows with surprise is what produced the rows above.
- I did not test two motors, a swap, or a learned value function.
