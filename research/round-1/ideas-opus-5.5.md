# Round 1 ideas (Opus 5.5)

Citations below are from memory. No web search was run for this file. Every entry I am not sure of in detail is marked *unverified*. Author, year and venue are given only where I am confident.

Conventions used throughout:
- `x_t` = concatenated port encodings at tick t, `a_t` = actuator command vector, `v_t` = valence, `h_t` = recurrent latent state.
- "Port encoder" = the per-port front end of Idea 7 unless stated otherwise.

---

## Part 1: Ten ideas

### 1. Per-port predictive cortex patches with a thalamic precision gate

**Pitch**: Every sensor gets its own small "cortex patch" that tries to predict that sensor's next reading. Only the *surprise* (what the patch failed to predict) is passed upward, and a thalamus-like gate turns up channels that are surprising *and* reliable. This means a newly plugged-in sensor is simply a new patch, and the rest of the brain sees its value through how much it lowers the surprise elsewhere.

**Mechanism**:
- State per port p: latent `z_p` (16-64 units), prediction `x̂_p`, precision `π_p` (running inverse variance of the error per element).
- Each tick: `e_p = π_p ⊙ (x_p − x̂_p)`. `z_p ← z_p + η_z (W_pᵀ e_p − z_p/τ + top-down_p)`, a few inference iterations as in Rao-Ballard. The prediction for the next tick comes from `x̂_p = W_p z_p + F_p [h_t, a_t]`, so the patch is conditioned on the shared core state and the efference copy.
- Learning (local, Hebbian-like): `ΔW_p = η e_p z_pᵀ`, `ΔF_p = η e_p [h,a]ᵀ`, `π_p ← EMA(1/(e²+ε))`.
- Thalamic gate: the core receives `g_p · z_p`, where `g_p = σ(k·(info gain_p))`. Info gain is the drop in the core's valence and next-state prediction error when patch p is included. It is estimated online by occasional dropout of p (a 1-in-50 tick ablation).
- Innate: the architecture and the rules. Learned: all weights, precisions and gates.

**Fit**: Live: yes, inference runs every tick. Always learning: local updates every tick. Sensors: best in class, since a new port = new patch and gate starts low. Actuators: indirect (via efference copy only). General: task-free objective.

**Evidence**: Rao & Ballard 1999, *Nature Neuroscience*: hierarchical predictive coding reproduces extra-classical receptive field effects. Friston 2005, *Phil Trans R Soc B*: free-energy account of cortical responses. Whittington & Bogacz 2017, *Neural Computation*: predictive coding networks approximate backprop with local rules. Sherman & Guillery, thalamus as relay/gate (book, 2001/2006, *unverified edition*). Feldman & Friston 2010, *Frontiers in Human Neuroscience*: attention as precision.

**Risks**: On its own, predictive coding does not choose actions. Precision estimates can collapse (zero gain → channel ignored forever), so a floor is needed. Dropout-based info gain is noisy at 50 Hz.

**Minimal prototype**: Two ports, linear patches, 32-d latent. About 250 lines of NumPy, seconds per simulated minute. First sign: the sensory prediction error on cart-pole drops below a "copy last frame" baseline within 2 minutes, and the gate for a pure-noise sensor goes to about 0.

**Combines with**: 2, 5, 7, 8. **Conflicts with**: none. It is the perception layer.

---

### 2. Cerebellar forward model with efference copy and motor babbling (development)

**Pitch**: Like an infant kicking its legs, the brain sends small random commands to every motor and learns what each command does to the senses. A cerebellum-like "adaptive filter" learns to predict the consequences of its own actions. Once it can predict, it can also invert: it can find the command that produces the sensory change it wants.

**Mechanism**:
- Granule layer: a large fixed random expansion (2,000-10,000 units) of `[h_t, x_t, a_t, a_{t−1..t−k}]`, with sparse tanh or a ReLU threshold. This is the "basis".
- Purkinje readout: `Δx̂_{t+1} = W g_t`. Climbing-fibre error: `c = Δx_{t+1} − Δx̂_{t+1}`. LMS update `ΔW = η c g_tᵀ`, or RLS for speed.
- The Jacobian `J = ∂Δx̂/∂a` is available analytically from the readout.
- Inverse use: for desired sensory change `d` (from Idea 3 or 8), `a = clip(J⁺ d)`, plus exploration noise.
- Development schedule: during the first N s after any actuator attach, that actuator gets pink-noise babbling with amplitude 0.3. The amplitude then decays with that actuator's model-error drop.
- Innate: the random expansion and the babble schedule. Learned: the readout.

**Fit**: Live: yes. Always learning: LMS every tick. Sensors: new inputs only widen the granule input. The fixed random projection gets new columns, so old ones are untouched. Actuators: excellent, since babbling plus the Jacobian gives control of a new motor. General: model-based, task-free.

**Evidence**: Marr 1969, *J Physiol*, and Albus 1971, *Math Biosci*: cerebellar perceptron theory. Wolpert, Miall & Kawato 1998, *Trends Cogn Sci*: internal models in the cerebellum. Dean, Porrill, Ekerot & Jörntell 2010, *Nat Rev Neurosci*: the cerebellum as an adaptive filter. Rolf, Steil & Gienger 2010, *IEEE Trans Autonomous Mental Development*: goal babbling learns inverse kinematics quickly. Jaeger & Haas 2004, *Science*: echo-state networks show that a fixed random recurrent basis plus a linear readout works.

**Risks**: The one-step Jacobian is myopic. It fails on cart-pole and drone, where control needs foresight (an underactuated system). Babbling in cart-pole knocks the pole over, which is acceptable because the world is continuing.

**Minimal prototype**: 3,000 granule units with RLS on the arm and target-tracking worlds. About 200 lines, real-time or faster on CPU. First sign: the one-step prediction R² is above 0.9 after 60 s. After a motor swap, the Jacobian columns swap within 5 s.

**Combines with**: 6 (as the expert), 8 (as the dynamics model), 9. **Conflicts with**: none.

---

### 3. Basal ganglia actor-critic: dopamine TD error with three-factor eligibility traces

**Pitch**: A "critic" learns to predict how good the near future will feel, based on valence. Whenever things turn out better or worse than predicted, a dopamine-like burst or dip strengthens or weakens whatever the brain just did. This is the textbook model of how animals learn habits from reward.

**Mechanism**:
- Critic: `V(s) = wᵥᵀ φ(s)`, where `φ` is the granule expansion (Idea 2) or the core latent. TD error: `δ = v_t + γ V(s_{t+1}) − V(s_t)`, with γ = 0.98 at 50 Hz (about a 1 s horizon). A second, slower critic uses γ = 0.995.
- Actor (Gaussian policy): `μ = tanh(W_a φ)`, `a = μ + σ ε`.
- Eligibility traces: `e ← λγ e + (a − μ) φᵀ / σ²`. Update `ΔW_a = η_a δ e`, the three-factor rule (pre × post × dopamine).
- Direct and indirect pathways: split the actor into "Go" and "NoGo" weight matrices with separate learning rates for positive and negative δ. This is useful for the poison/food rule reversal.
- Innate: TD and trace equations, γ. Learned: everything else.

**Fit**: Live: yes. Always learning: yes. Sensors: only through φ. Actuators: the actor output simply grows a row, and that row starts at zero. General: yes, but model-free, so slow.

**Evidence**: Schultz, Dayan & Montague 1997, *Science*: dopamine neurons encode a TD prediction error. Izhikevich 2007, *Cerebral Cortex*: dopamine-modulated STDP solves distal reward. Frémaux & Gerstner 2016, *Frontiers in Neural Circuits*: review of three-factor rules. Frank 2005, *J Cogn Neurosci*: Go/NoGo basal ganglia model (*unverified details*). Bellec et al. 2020, *Nature Communications*: e-prop, eligibility-trace learning in recurrent spiking networks.

**Risks**: Model-free actor-critic in continuous control is sample-hungry. Expect hours, not minutes, for cart-pole from raw scrambled state. It also suffers catastrophic forgetting when a body is switched unless combined with Idea 6.

**Minimal prototype**: Linear actor-critic on a 3,000-unit random basis. About 150 lines, runs much faster than real time. First sign: target tracking reaches above 0.5 of expert within 10 simulated minutes.

**Combines with**: 2, 5, 6, 8 (as the habit system that distils the planner). **Conflicts with**: nothing fundamental.

---

### 4. Hippocampal episodic buffer with replay and "micro-sleep" consolidation

**Pitch**: The brain keeps a fast diary of recent experiences, the hippocampus. During quiet moments, and in short "naps" interleaved with life, it replays a mix of old and new memories to train the slow learners. New skills are therefore always rehearsed together with old ones, which is the main known cure for forgetting.

**Mechanism**:
- Buffer: a reservoir-sampled store of transitions `(x, a, v, x′, port-set, context-id)`. It holds about 10^6 entries and fits in RAM.
- Stratified by context (from Idea 6) and by surprise: priority ∝ |prediction error| + |δ|.
- Each tick, the brain makes 1 online update plus k replayed updates, with k ≈ 4. Half of the replay is drawn uniformly from old contexts.
- "Sleep": when valence variance and surprise are both low for more than T s, or on a fixed duty cycle, the brain spends a burst of compute on large replay. This includes *reverse replay* of the last reward event, which propagates value backwards.
- Port masking: replayed transitions carry their port set. Missing ports are masked, so a sensor that has since been unplugged does not break replay.
- Innate: buffer policy, priority. Learned: the slow nets trained from it.

**Fit**: Live: yes, replay happens concurrently with acting. Always learning: yes. Sensors and actuators: masked replay handles changes. General: yes. Forgetting: this idea's main contribution.

**Evidence**: McClelland, McNaughton & O'Reilly 1995, *Psychological Review*: complementary learning systems. Wilson & McNaughton 1994, *Science*: place-cell reactivation during sleep. Foster & Wilson 2006, *Nature*: reverse replay after reward. Lin 1992, *Machine Learning*: experience replay. Schaul et al. 2016, *ICLR*: prioritized replay. Rolnick et al. 2019, *NeurIPS*: replay (CLEAR) largely prevents forgetting in continual RL.

**Risks**: Replay of old *dynamics* can conflict with new dynamics (motor reversal) unless the data is labelled by context, so it needs Idea 6. Stale value targets also cause trouble. The buffer only grows, but that is acceptable here.

**Minimal prototype**: Add a buffer and 4:1 replay to Idea 3 or 8. About 120 lines. First sign: on a world A → world B → world A cycle, the first-60-s score on the return to A is at least 80% of the final A score, versus less than 30% without replay.

**Combines with**: 3, 6, 8, 10. **Conflicts with**: none.

---

### 5. Neuromodulator meta-controller (NE / ACh / 5-HT / DA tone)

**Pitch**: Real brains have a few "volume knobs" (noradrenaline, acetylcholine, serotonin, dopamine) that change *how* the brain learns, not what it learns. This idea adds four scalar knobs computed from surprise and valence statistics. They raise the learning rate and exploration when the world has changed, and calm them when things are stable. This is what turns "always learning" into "relearns fast after a motor reversal, without wrecking skills while things are stable".

**Mechanism** (all scalars, updated each tick):
- **ACh (expected uncertainty)** = running mean of the normalised prediction error. It scales the weight on the bottom-up sensory input versus the prior.
- **NE (unexpected uncertainty)** = `max(0, PE_fast/PE_slow − 1)`, using EMAs with τ = 0.5 s and 30 s. It triggers three things: (a) the learning rate multiplier `η·(1+κ·NE)`, (b) exploration σ ↑, and (c) when NE stays above a threshold for more than 1 s, a *context change* call to Idea 6. This is Bayesian change-point detection in spirit.
- **DA tonic** = average valence rate `v̄`. It is used as the average-reward baseline, and low v̄ raises vigour and exploration.
- **5-HT (patience)**: a discount factor γ that increases while v̄ is stable and positive.
- Innate: all of it, with roughly 8 hyperparameters shared across worlds.

**Fit**: Live: yes. Always learning: it makes it safe. Sensors and actuators: it detects a reversal, swap or failure as an NE spike. General: task-free.

**Evidence**: Yu & Dayan 2005, *Neuron*: ACh = expected uncertainty, NE = unexpected uncertainty. Aston-Jones & Cohen 2005, *Annual Review of Neuroscience*: adaptive gain theory of LC-NE. Doya 2002, *Neural Networks*: neuromodulators as meta-parameters. Behrens et al. 2007, *Nature Neuroscience*: humans adapt the learning rate to volatility. Adams & MacKay 2007, arXiv: Bayesian online change-point detection.

**Risks**: Thresholds tuned on one world may misfire on others, especially worlds where surprise naturally varies a lot (forager vision). There is not much evidence about what the knobs do to *policy* stability in RL.

**Minimal prototype**: A wrapper around any learner. About 80 lines. First sign: after a motor reversal, recovery time halves versus a fixed learning rate, and the steady-state score in stable worlds does not drop.

**Combines with**: everything, especially 6. **Conflicts with**: none.

---

### 6. MOSAIC-style context experts: never overwrite, switch instead

**Pitch**: Instead of one model that is constantly overwritten, the brain keeps a small library of "body/world models". Whichever model predicts the current sensations best takes control and is the only one that learns. When nothing fits, a new one is born. Moving into a new body and back then means switching models, not relearning.

**Mechanism**:
- K experts (start with 1, grow up to about 16). Each is a forward model `f_k`: the Idea 2 readout over the *shared* granule basis, plus its own actor and critic heads.
- Responsibility: `r_k ∝ p_k · exp(−‖Δx − f_k‖²/2σ²)` over a sliding window, with a sticky prior `p_k` (an HMM transition with self-probability 0.999).
- Only experts with `r_k > 0.1` learn, and they learn in proportion to `r_k`.
- Birth: if `max_k` likelihood stays below a threshold for more than 2 s (or NE from Idea 5 is high), the brain clones the best expert and creates a new one. Cloning gives transfer.
- Merge: during sleep, experts whose predictions agree on replayed data are merged.
- Ports: each expert stores which ports it was trained with. Port-indexed weights are kept in a dict per port name, so detach and re-attach restores them.
- Innate: the gating rule. Learned: experts and their count.

**Fit**: Live: yes. Always learning: yes, without interference. Sensors: per-port weights in experts. Actuators: same. General: yes. Retention: strongest of all the ideas.

**Evidence**: Wolpert & Kawato 1998, *Neural Networks*: the MOSAIC proposal. Haruno, Wolpert & Kawato 2001, *Neural Computation*: MOSAIC simulations. Heald, Lengyel & Wolpert 2021, *Nature*: the COIN model; contextual inference explains spontaneous recovery and savings in human motor learning. Doya, Samejima, Katagiri & Kawato 2002, *Neural Computation*: multiple model-based RL (*unverified details*).

**Risks**: A food→poison rule flip is *not* visible in dynamics, only in valence. The expert gate must therefore also use valence prediction error. Expert proliferation can occur in noisy worlds. Gating needs a good forward model first.

**Minimal prototype**: 2-4 linear experts on top of Idea 2. About 200 lines. First sign: arm → drone → arm, and on return the "arm" expert's responsibility exceeds 0.9 within 1 s while the score is immediately near its old level.

**Combines with**: 2, 4, 5, 8. **Conflicts with**: a monolithic deep net that shares all weights, unless the experts are heads.

---

### 7. Self-identifying sensor elements: a permutation-invariant port tokenizer

**Pitch**: Since sensors arrive scrambled and unnamed, the brain treats each number from each sensor as a small "neuron" that must discover its own identity. It does this from how it correlates with the others and with the motors over time. All elements are then pooled by attention into a fixed-size summary, so any number of sensors of any size plug into the same core.

**Mechanism**:
- Each element i of each port has a learned identity vector `u_i` (16-d). It is learned *unsupervised* by: (a) predicting its own next value from the core state (`u_i` acts as the query key), and (b) a contrastive / Laplacian-eigenmap objective in which elements that co-vary get close `u`. This recovers topology for images too, as in "learning the retina's layout".
- Token = `[u_i, value_i, value_i − value_i(t−1), port_embedding]`.
- A Perceiver-style cross-attention from M = 32 latent slots to all tokens gives the fixed-size `x_t`.
- Image/audio ports go through a frozen pretrained encoder first, with one token per embedding dimension or per patch.
- Actuators are tokens too: each output element has an identity `u_j`, and the command is read by an attention head querying the core with `u_j`. A new actuator = a new `u_j` initialised randomly, and its meaning is learned by babbling (Idea 2/9).

**Fit**: Live: neutral. Always learning: the identity vectors keep adapting. Sensors: best, since any size, any order, plug and unplug. Actuators: good. General: yes.

**Evidence**: Tang & Ha 2021, *NeurIPS*: "The Sensory Neuron as a Transformer"; permutation-invariant RL policies that survive shuffled inputs. Jaegle et al. 2021, *ICML*: Perceiver, cross-attention from latents to arbitrary inputs. Lee et al. 2019, *ICML*: Set Transformer. Huang, Mordatch & Pathak 2020, *ICML*: one shared modular policy controls many morphologies. Roux et al. 2008, *NeurIPS* (*unverified*): learning pixel topology from correlations alone.

**Risks**: It needs gradient training (backprop), so it is less "brain-like". Online attention training can be unstable. For vector sensors of size 4-10 a plain MLP over a per-port slot may simply be better.

**Minimal prototype**: A 32-slot Perceiver in PyTorch on GPU (or NumPy autograd-free with fixed attention and learned `u`). About 300 lines. First sign: the shuffled-order cart-pole learns as fast as the unshuffled one, and adding a duplicate noisy copy of a sensor does not hurt.

**Combines with**: 1, 8. **Conflicts with**: Idea 2's fixed random basis (choose one as the front end).

---

### 8. Continual latent world model + model-predictive control on predicted valence (the pragmatic core)

**Pitch**: The brain learns, continuously, a compact simulator of "my body and world": what will I sense and how good will it feel if I do X? Every tick it imagines a few hundred possible next-second action sequences in that simulator and executes the first step of the best one. This is the approach with the most evidence of working fast on new control tasks, and it needs no task-specific code: only valence.

**Mechanism**:
- Recurrent latent `h_t = GRU(h_{t−1}, enc(x_t), a_{t−1})`, 256-d.
- Heads: next latent `ẑ_{t+1}`, next observation `x̂_{t+1}`, valence `v̂`, value `V(h)`, and a policy prior `π(h)`.
- Ensemble of 5 dynamics heads gives epistemic uncertainty.
- Loss (TD-MPC2-style): latent consistency + observation reconstruction + valence prediction + TD value. Trained online with replay (Idea 4) at a 1:4 env:update ratio on GPU.
- Planner: MPPI over horizon H = 25 ticks (0.5 s) with 256 samples, warm-started from the policy prior and the last plan. Objective: `Σ γ^k v̂ + γ^H V + β·ensemble-disagreement` (curiosity bonus, decaying with experience).
- Policy prior distilled from planner outputs, so the habit system becomes fast over time.
- Innate: architecture, objective, planner. Learned: all models.

**Fit**: Live: yes, recurrent state is never reset. Always learning: yes. Sensors: through Idea 7 or per-port encoders. Actuators: a new action dimension → planner samples it immediately, model learns its effect. General: valence-only, task-agnostic.

**Evidence**: Chua et al. 2018, *NeurIPS*: PETS, ensemble models + CEM reach model-free performance with ~10× fewer samples. Hansen, Wang & Su 2022, *ICML*: TD-MPC. Hansen, Su & Wang 2024, *ICLR*: TD-MPC2, one hyperparameter set across 100+ continuous-control tasks. Hafner et al. 2023, arXiv (later *Nature* 2025): DreamerV3, fixed hyperparameters across domains. Williams et al. 2017, *ICRA*: MPPI. Pathak et al. 2019, *ICML*: ensemble disagreement as exploration bonus.

**Risks**: The benchmark results are episodic with resets. A continuing, never-reset version is less tested, and planning in an unrecoverable state (fallen pole without reset) may matter. Online deep nets lose plasticity over long runs (Dohare et al. 2024, *Nature*), which needs continual backprop or resets of dead units. GPU training at 50 Hz in Python is feasible but tight.

**Minimal prototype**: Small MLP version (no GRU), 5-ensemble, MPPI 128×20. About 500 lines in PyTorch. Runs about real time on the 4080. First sign: cart-pole above 0.7 of expert in under 10 simulated minutes, with the same hyperparameters reaching above 0.5 on target tracking.

**Combines with**: 4, 5, 6, 7, 2 (as a cheap fast dynamics model). **Conflicts with**: none. It is the "trunk".

---

### 9. [WILD] CDMA motor tags: every actuator hums its own secret tune

**Pitch**: Each motor continuously adds a tiny, unique pseudo-random "hum" (a code) to its command, too small to disturb the task. By correlating every sensor with every motor's hum, the brain always knows exactly which motor affects which sensor, and with what sign. If a motor is reversed or two are swapped, the brain notices within about a second and fixes its wiring *without relearning anything*.

**Mechanism**:
- Each actuator j has a code `c_j(t) ∈ {−1,+1}`, a maximal-length sequence (m-sequence) with a different seed per actuator. These codes are near-orthogonal.
- Command: `a_j = policy_j + ε·c_j(t)` with ε ≈ 0.02-0.05.
- Online estimate of the sensitivity matrix: `Ĵ_ij(t) = EMA_τ[(Δx_i(t+d) · c_j(t))]/ε` for lags d = 1..D, with τ ≈ 2 s. This is the matched filter from spread-spectrum radio and extremum-seeking control.
- Use 1: the controller works in a "canonical motor space". The policy outputs `ã`, and the motor command is `a = M ã`. The mapping M (a signed permutation, or general linear) is continuously re-fitted so that the current `Ĵ` matches the stored reference `Ĵ_ref` (Procrustes alignment). A motor reversal flips a column of Ĵ, so M flips that output back, giving recovery in seconds and zero damage to the learned policy.
- Use 2: a new actuator gets a code from the start, so its Ĵ column is known before any reward is seen.
- Use 3: a perturbation-based gradient `∂v/∂a_j ≈ EMA(v·c_j)/ε` gives a valence gradient per motor (node perturbation).

**Fit**: Live: yes. Always learning: yes. Sensors: neutral. Actuators: excellent. General: yes, task-free.

**Evidence (closest work)**: Extremum-seeking control: Ariyur & Krstić 2003 (book, Wiley); sinusoidal dither for online gradient estimation. Fiete & Seung 2006, *Physical Review Letters*: learning by perturbing conductances. Fiete, Fee & Seung 2007, *J Neurophysiology*: songbird LMAN injects variability used for learning. Spread-spectrum system identification with PRBS input is standard in control (Ljung, *System Identification*, 1999). I know of no work that uses orthogonal motor codes to auto-remap a learned policy after actuator remapping.

**Risks**: In strongly nonlinear, state-dependent dynamics (forager wheels vs retina) the Jacobian changes with state, and a global M is too crude. Dither can degrade delicate balancing (drone). Lagged effects through integrators (position from velocity) need lags d up to about 25 ticks.

**Minimal prototype**: Add it to any controller. About 100 lines. First sign: after a swap of two arm motors, `Ĵ`'s columns swap within 2 s and the score returns to above 90% of pre-swap within 5 s, versus over 60 s for the same learner without tags.

**Combines with**: 2, 3, 8. **Conflicts with**: none.

---

### 10. [WILD] Nightmares of a broken body: sleep-time body-perturbation meta-learning

**Pitch**: During its "sleep", the brain runs its learned world model as a dream, but deliberately dreams of a *damaged* body: swapped motors, flipped signs, dead sensors, weird new limbs. It practises noticing and adapting to these dreamt injuries. When a real injury happens, it has already learned *how to adapt quickly*, not just *what to do*.

**Mechanism**:
- Dream generator: take the learned dynamics model `f` (Idea 8). Sample a body perturbation P from a broad prior: column permutations or sign flips of actions, zeroing or noising sensor ports, gain changes of 0.5-2×, added latency, and adding a phantom sensor that copies a latent dimension. Roll out `f_P` for 5-20 s of dream time from replayed start states.
- Adaptation learner: a recurrent "fast-weights" module whose hidden state `m` encodes the current body hypothesis. It has the form RL², or the inner-loop context of Idea 6. It is trained (outer loop, backprop through dream rollouts) to *maximise dreamt valence under P* and to *predict P's effects quickly*.
- Wake: `m` runs live. A real motor swap looks like a familiar dream, and `m` adapts within the forward pass, with no weight change needed.
- Innate: the perturbation prior, which is generic to all bodies. Learned: everything.

**Fit**: Live: yes. Always learning: sleep keeps training the adapter. Sensors and actuators: trains exactly for plug, unplug, swap and fail events. General: the prior is body-agnostic.

**Evidence (closest work)**: Ha & Schmidhuber 2018, *NeurIPS*: policies trained inside a learned "dream" world model transfer to the real environment. Tobin et al. 2017, *IROS*: domain randomization. Duan et al. 2016, arXiv (RL²) and Wang et al. 2016, arXiv ("Learning to reinforcement learn"): recurrent nets meta-learn fast adaptation. Hoel 2021, *Patterns*: the "overfitted brain" hypothesis that dreams are noise injection against overfitting. Nagabandi et al. 2019, *ICLR*: meta-learned online adaptation of dynamics models for damaged robots (*unverified title*). Using the agent's *own learned model* plus a damage prior as a lifelong sleep phase is, to my knowledge, new.

**Risks**: Model errors compound in dreams, so it is worthless until the world model is decent (several minutes in). Meta-RL outer loops are compute-hungry and finicky. The perturbation prior might cover exactly what the test bench tests (motor swaps) but not "rule change", so it can look like overfitting to the bench.

**Minimal prototype**: After Idea 8 works: a 64-d GRU adapter and a perturbation set {swap, flip, zero}, trained during 30-s naps every 5 min. About 300 lines, GPU. First sign: recovery time after a *real* motor reversal is shorter than for an identical brain whose naps used unperturbed dreams.

**Combines with**: 4, 6, 8, 9 (9 is the cheap, analytic version of the same goal). **Conflicts with**: none, but it is costly.

---

## Part 2: Top 3

1. **Idea 8: continual latent world model + MPC on predicted valence.** It has the best chance of producing non-trivial scores within days. TD-MPC2 and PETS show that one hyperparameter set solves diverse continuous control tasks in minutes of experience. Valence is a reward, so the bench's "only valence" constraint fits directly, and planning over the model makes newly plugged actuators useful immediately. If it fails in the never-reset setting, we learn something sharp: whether the failure is plasticity loss, unrecoverable states, or the model. Each of these can be measured separately, since the prediction error is exposed.

2. **Idea 6 + Idea 5 together: context experts gated by a neuromodulatory surprise signal.** This is the most direct answer to the retention and mid-life-event scores, which is where a single online learner (including Idea 8) will be worst. It turns "move to another body and back" into a switch instead of relearning. It is cheap and testable on top of any learner (an ablation on vs off). If it fails, we learn whether context can be inferred from prediction error at all on these worlds.

3. **Idea 9: CDMA motor tags.** It is cheap (about 100 lines), learner-agnostic, and targets the motor reversal/swap events, which the other ideas handle only by slow relearning. It gives a clean, interpretable signal: the Jacobian matrix can be plotted. If it fails (strong nonlinearity, damaged balance), we learn how state-dependent each world's actuation really is, which is also useful for Idea 2.

Idea 4 (replay) is not ranked only because I consider it a mandatory part of 8 and 6, not an option.

---

## Part 3: One complete system

```
           sensors (any number, any order)                        valence v
   vec ports ──┐   image/audio ─► frozen encoder ─┐                   │
               ▼                                  ▼                   │
   ┌────────────────────────────────────────────────────────┐         │
   │ PORT LAYER (Idea 7 + 1): per-element identity u_i,      │         │
   │ per-port predictive patch, precision π_p, gate g_p      │         │
   └──────────────┬─────────────────────────────────────────┘         │
                  ▼  tokens → Perceiver → 32×64 latent slots          │
   ┌────────────────────────────────────────────────────────┐   ┌─────┴───────────┐
   │ CORE (Idea 8): GRU latent h_t, never reset              │◄─►│ NEUROMODULATORS │
   │ heads: x̂, ẑ', v̂, V, π-prior; ensemble ×5              │   │ (Idea 5)        │
   │ context experts (Idea 6) = per-context head sets        │◄──│ NE→LR, σ, switch│
   └───────┬───────────────────────────────┬────────────────┘   │ ACh→precision   │
           │ samples, replay               │ h, model             │ DA→baseline     │
           ▼                               ▼                      └─────────────────┘
   ┌───────────────────┐          ┌────────────────────────┐
   │ HIPPOCAMPUS        │          │ PLANNER (MPPI, 0.5 s)  │
   │ (Idea 4) buffer,   │─sleep──► │ + policy prior (habit) │
   │ replay, dreams     │ (Idea 10)│ + curiosity bonus      │
   └───────────────────┘          └──────────┬─────────────┘
                                             ▼ canonical action ã
                                  ┌────────────────────────┐
                                  │ MOTOR MAP (Idea 9)     │
                                  │ a = M ã + ε·c_j(t)     │──► actuators
                                  │ Ĵ via code correlation │
                                  └────────────────────────┘
```

**Learning rules by location.**
- Port layer: local predictive-coding updates, plus gradients from the core loss.
- Core: online backprop on world-model losses with continual-backprop unit resets. This runs on GPU at a 1:4 live:replay ratio.
- Critic: TD.
- Policy prior: distilled from the planner.
- Motor map: closed-form correlation plus Procrustes.
- Experts: responsibility-weighted updates only.

**Runtime plug-in.**
- *Sensor*: create element identities u_i (random) and a patch with gate g≈0.05. The core's Perceiver attends over a variable token set, so no shape changes are needed. The gate rises only if the port lowers core prediction or valence error.
- *Actuator*: assign an m-sequence code and a babble window (Idea 2 schedule), and add a dimension to ã. The planner samples it at once, and the model learns its effect from babble plus code correlation.
- *Detach*: remove tokens. Replayed data carries a port mask. The weights stay stored by port name in case it returns.

**First minute of life.**
- 0-10 s: everything babbles. Pink-noise commands at 0.3 amplitude plus codes. The world model and Ĵ form.
- 10-60 s: the planner takes over with a high curiosity weight. Babble decays per actuator as its model error drops. Valence prediction starts shaping plans.
- The first sleep happens at about 2 min: replay consolidation, then the first damage dreams once the model's one-step R² exceeds 0.8.

**Avoiding forgetting.** Four mechanisms, in order of trust:
1. Replay stratified by context (Idea 4).
2. Separate per-context heads (Idea 6), so new learning goes to the responsible expert.
3. NE-gated learning rate, which keeps the learning rate low when nothing has changed.
4. Weights of detached ports stored by name.

Plasticity is preserved by continual backprop, which resets low-utility units.

**What happens to the existing spiking network.** It is honest to say that it is not on the critical path. A role I would test later: replace the GRU with the LIF network as a fixed reservoir (FORCE/RLS readouts; Sussillo & Abbott 2009, *Neuron*) and compare.

---

## Part 4: Critique of the test bench

**Ways to score well without being live, general or always learning.**
- **A fast generic adaptive controller wins.** All five worlds are low-dimensional, smooth continuous control with dense valence. An RLS-fitted linear model + LQR/MPC, re-fitted every second, will likely score highly on everything, including the mid-life events, without "intelligence". This is fine as a baseline, but it should be *in* the bench, so we know whether the brain beats it.
- **Retention can be faked by fast relearning.** If "retention" is measured as the score after some minutes back in world A, a fast learner with no memory looks the same as one with memory. Retention must be measured in the first few seconds after return, compared against a *fresh* brain's first seconds.
- **Valence leaks the task.** If valence is dense and shaped (for example negative distance to target), the "only task signal" is effectively a gradient, and the bench never tests credit assignment over time.
- **Scrambling is static.** Element order is scrambled once, but sizes and value ranges still fingerprint the world. A brain could quietly specialise on "a 4-d sensor with range ±2.4 = cart-pole" and still use one parameter set.
- **Expert normalisation.** A score of 1 = the hand-written expert. In some worlds the expert may be weak, and scores above 1 or saturation at the top hide differences.

**What is missing.** Memory over time (hidden state), sparse or delayed reward, distractor channels, a world nobody tuned on, and long-run degradation (hours, not minutes).

**Three concrete additions.**
1. **A held-out world plus distractors.** Keep one world (for example a pendulum swing-up with a delayed, sparse valence pulse) hidden until hyperparameters are frozen. In *every* world, also attach 2 pure-noise sensor ports, 1 duplicated sensor and 1 dead actuator. Score: performance must not drop versus the clean version, and the brain's gate or attention to noise ports should go to about 0 if it exposes one.
2. **Savings-based retention metric plus a "context-flip" stress test.** Retention = (score in the first 30 s after return − a fresh brain's score in its first 30 s) / (the old final score − a fresh brain's first 30 s). Add rapid A↔B switching every 60 s for 20 minutes. A real memory system converges to fast switches, while a pure fast relearner keeps paying the full cost.
3. **A memory-requiring world and a reference adaptive baseline.** Add a forager variant where a coloured cue appears for 1 s and indicates which of two food types is safe for the next 20 s. Without recurrent memory this sits at chance. Also add the RLS+MPC adaptive baseline (above) and a "reset-every-world" learner as reference rows, so a brain's score shows how much *its* memory and generality add.
