# Architecture Proposals for a Living Neural Network Brain

---

## Part 1: 10 Concrete Ideas

### 1. Streaming Actor-Critic with ObGD & Continual Backprop (StreamAC-CBP)

**Pitch**
Instead of saving memories to replay later, this brain learns from every tick the instant it happens and discards the raw step. It prevents neural networks from going stale over long lifetimes by bounding each weight update and gently recycling unused neurons.

**Mechanism**
State: actor $\theta$, critic $\psi$, traces $e_\theta, e_\psi$, average valence $\bar{v}$, running sensor normalizer $(\mu_o, \sigma_o)$, per-unit utility $u_i$.
Each tick: normalize active sensors $x_t$; sample $a_t = \tanh(\mu_\theta(x_t) + \sigma_\theta(x_t)\odot\varepsilon)$; compute differential TD error $\delta_t = v_t - \bar{v}_t + V_\psi(x_t) - V_\psi(x_{t-1})$ and update $\bar{v} \leftarrow \bar{v} + \alpha_v \delta_t$.
Update traces $e \leftarrow \lambda e + \nabla f(x_{t-1})$. Apply Overshooting-bounded Gradient Descent (ObGD): $\alpha_{\text{eff}} = \min(\alpha, (\kappa |\delta_t| \|e\|_1)^{-1})$, then $\theta \leftarrow \theta + \alpha_{\text{eff}} \delta_t e_\theta$ (with LayerNorm per layer). Periodically, Continual Backprop (CBP) updates $u_i \leftarrow \beta u_i + (1-\beta)|h_i|\sum_j |W^{\text{out}}_{ji}|$ and reinitializes mature low-utility units (zeroing outgoing weights).
Innate: architecture, LayerNorm, ObGD bound, CBP. Learned: weights, $\bar{v}$, normalizers.

**Fit**
- Live: Single-tick updates; no episodes, resets, or replay buffer.
- Always learning: Differential TD, ObGD, and CBP sustain lifelong plasticity.
- Pluggable sensors: Zero-init new input columns or pair with Idea 7.
- Pluggable actuators: Dynamically add/drop output heads (zero-init mean).
- General: One hyperparameter set works across continuous tasks from scalar valence.

**Evidence**
Elsayed, Lupu, Vasan & Mahmood (2024, arXiv:2410.14606) showed replay-free StreamAC with LayerNorm, SparseInit, and ObGD rivals replay-based RL on MuJoCo/Atari. Dohare et al. (2024, *Nature*) proved continual backprop prevents plasticity loss. Wan, Naik & Sutton (2021, ICML) established reference-free differential average-reward TD.

**Risks**
Forgets old bodies on return without modularization; slower than world models after rule flips; feedforward version lacks memory for partial observability.

**Minimal prototype**
Two 2-layer MLPs (128 units), ~220 lines NumPy, >5,000 ticks/s on 1 CPU thread. First sign: score >0.6 on tracking/cart-pole within 20k ticks and recovery >0.5 after motor flip.

**Combines with / conflicts with**
Combines with Ideas 3, 7, 8, 9. Conflicts with Idea 10.

---

### 2. Streaming Latent World Model with Real-Time MPPI Planning (Online TD-MPC)

**Pitch**
The brain builds a compact mental simulator of how actions change the world and how future states feel. Every tick, it imagines dozens of short action plans inside that simulator and executes the best next move.

**Mechanism**
State: encoder $z_t = E_\phi(o_t) \in \mathbb{R}^{64}$, latent dynamics $\hat{z}_{t+1} = f_\theta(z_t, a_t)$, valence head $\hat{v}_t = r_\psi(z_t, a_t)$, terminal value $Q_\omega(z_t, a_t)$, policy prior $\pi_\eta(z_t)$, and a 16-tick rolling window.
Each tick: encode $z_t$; run Model Predictive Path Integral (MPPI) over $K=48$ sequences of horizon $H=8$ (half seeded by $\pi_\eta$, half noisy shifted previous plan). Score rollouts by $R^{(k)} = \sum_{\tau=0}^{H-1}\gamma^\tau r_\psi(\hat{z}_\tau, a_\tau) + \gamma^H Q_\omega(\hat{z}_H, \pi_\eta(\hat{z}_H))$, then output $a_t = \sum_k w_k a_0^{(k)}$ ($w_k \propto \exp(R^{(k)}/\tau)$).
Learning: 1–2 online ObGD steps on $\mathcal{L} = \|f_\theta(z_{t-1}, a_{t-1}) - \text{sg}(z_t)\|^2 + \text{symlog\_loss}(r_\psi, v_t) + \text{TD}(Q_\omega)$, plus distilling $a_t$ into $\pi_\eta$.
Innate: MPPI planner, symlog transform, architecture. Learned: $E_\phi, f_\theta, r_\psi, Q_\omega, \pi_\eta$.

**Fit**
- Live: Closed-loop planning and online model updates every 50 Hz tick.
- Always learning: Separating physics ($f_\theta$) from desire ($r_\psi$) gives rapid recovery on food-to-poison flips and motor inversions.
- Pluggable sensors: Pairs with Idea 7 to keep $z_t$ fixed-width.
- Pluggable actuators: Dynamic action embedding and MPPI sampling dimension.
- General: Proven across >100 continuous-control tasks with fixed hyperparameters.

**Evidence**
Hansen, Su & Wang (2024, ICLR Spotlight — TD-MPC2) solved 104 continuous tasks across embodiments with one hyperparameter set. Williams et al. (2017, ICRA) proved neural-network MPPI for robotic control. Hafner et al. (2025, *Nature* — DreamerV3) validated symlog targets for domain-general scaling.

**Risks**
Latent collapse without VICReg/decoder; compounding rollout error early in life; CPU cost of $K\times H$ rollouts per tick if too wide; forgets prior bodies unless modularized.

**Minimal prototype**
64-dim latent, 128-unit MLPs, $K=48, H=6$, ~340 lines NumPy/PyTorch; ~400 ticks/s CPU, >3,000 ticks/s on RTX 4080 SUPER. First sign: prediction error drops >50% in 2k ticks; food-to-poison flips recover in <1k ticks.

**Combines with / conflicts with**
Combines with Ideas 4, 7, 8, 9. Conflicts with Idea 10.

---

### 3. Exact Online RTRL on Diagonal Linear Recurrent Units (Online LRU-RTRL)

**Pitch**
Normal recurrent networks need to rewind recorded episodes to learn long memories, which a live brain cannot do. Using diagonal complex-valued recurrent units lets the network compute exact forward-in-time memory gradients on every tick with tiny, constant memory.

**Mechanism**
State: complex hidden state $h_t \in \mathbb{C}^{128}$, diagonal eigenvalues $\Lambda = \exp(-\exp(\nu)+i\theta)$ ($|\Lambda_d|<1$), input weights $B \in \mathbb{C}^{D\times M}$, exact traces $E^B_t \in \mathbb{C}^{D\times M}$ and $E^\Lambda_t \in \mathbb{C}^D$.
Each tick: $h_t = \Lambda \odot h_{t-1} + B x_t$, real readout $y_t = \text{GLU\_MLP}(\text{Re}(h_t))$ with LayerNorm. Update traces forward in $O(DM)$:
$E^B_t = \Lambda \odot E^B_{t-1} + \mathbf{1}_D x_t^\top$, $\;E^\Lambda_t = \Lambda \odot E^\Lambda_{t-1} + h_{t-1}$.
Given any live instantaneous gradient $g_t = \partial \mathcal{L}_t / \partial h_t$ (from TD valence or next-step prediction error), immediately apply $\Delta B = -\eta\,\text{Re}(g_t \odot E^B_t)$, $\Delta \Lambda = -\eta\,\text{Re}(g_t \odot E^\Lambda_t)$ (clamped $|\Lambda_d|\le 0.999$). No BPTT, no sequence buffer, no truncation horizon.
Innate: diagonal recurrence, exact RTRL trace rules. Learned: $\Lambda, B$, readout MLP.

**Fit**
- Live: Infinite-horizon recurrent state that never resets or unrolls backward.
- Always learning: Exact local online gradients every tick; pair MLP with CBP.
- Pluggable sensors: Adding a sensor column to $B$ adds one trace column cleanly.
- Pluggable actuators: Downstream actor/world-model heads read $y_t$.
- General: Learns fast (50 ms) and slow (10 s) timescales automatically via $\nu, \theta$.

**Evidence**
Zucchet, Meier, Schug, Mujika & Sacramento (2023, NeurIPS) proved stacked diagonal linear recurrences admit exact $O(1)$-overhead online RTRL matching BPTT on Long-Range Arena. Bellec et al. (2020, *Nature Communications* — e-prop) showed local eligibility traces with broadcast errors solve recurrent RL online.

**Risks**
Cross-layer temporal gradients remain local-per-layer; online updates can push $|\Lambda_d|\to 1$ and oscillate without strict log-parameterization; provides memory rather than a full controller alone.

**Minimal prototype**
2 LRU layers ($D=96$) + linear/AC head, ~200 lines NumPy, >2,500 ticks/s CPU. First sign: solves velocity-masked cart-pole where a feedforward policy fails.

**Combines with / conflicts with**
Combines with Ideas 1, 2, 4, 7. Conflicts with Idea 6.

---

### 4. Streaming Action-Conditioned JEPA with Online VICReg Curiosity (StreamJEPA)

**Pitch**
Instead of wasting capacity predicting every noisy pixel or sensor twitch, this module predicts only the meaningful hidden summary of what happens next. Its prediction errors double as a built-in curiosity drive that explores new worlds and sensors when valence is silent.

**Mechanism**
State: encoder $z_t = E_\phi(o_t) \in \mathbb{R}^{64}$, slow EMA target encoder $\bar{z}_t = E_{\bar{\phi}}(o_t)$ ($\bar{\phi} \leftarrow 0.99\bar{\phi} + 0.01\phi$), predictor $\hat{z}_{t+1} = P_\theta(z_t, a_t)$, streaming running mean $\mu_z$ and covariance $C_z \in \mathbb{R}^{64\times 64}$ (EMA decay $0.98$).
Each tick: compute latent prediction error $e_t = \|\hat{z}_t - \text{sg}(\bar{z}_t)\|_2^2$. Prevent collapse without minibatches via online VICReg gradients on $z_t$: variance hinge $\mathcal{L}_V = \frac{1}{D}\sum_i \max(0, 1 - \sqrt{C_{z,ii}+\epsilon})$ and decorrelation $\mathcal{L}_C = \frac{1}{D}\sum_{i\neq j} C_{z,ij}^2$. Update $(\phi, \theta)$ on $e_t + \lambda_V \mathcal{L}_V + \lambda_C \mathcal{L}_C$.
Expose normalized curiosity $c_t = \text{clip}((e_t - \bar{e}_t)/\sigma_e, 0, 3)$ added to valence ($v_t + \beta_c c_t$) and pass denoised $z_t$ to the controller.
Innate: EMA target, online VICReg loss, curiosity scaling. Learned: $E_\phi, P_\theta$.

**Fit**
- Live: Fully streaming; running covariance replaces batch statistics.
- Always learning: Unsupervised learning runs continuously even with zero valence.
- Pluggable sensors: Naturally ignores unpredictable noise channels; keeps predictable structure.
- Pluggable actuators: Action-conditioned predictor integrates new actuator dims via $a_t$.
- General: Handles vectors and frozen image/audio embeddings identically without decoders.

**Evidence**
Bardes, Ponce & LeCun (2022, ICLR — VICReg) proved variance-invariance-covariance regularization prevents joint-embedding collapse without negative pairs. Assran et al. (2023, CVPR — I-JEPA) showed latent-space prediction learns semantic representations while ignoring unpredictable pixel clutter.

**Risks**
"Noisy-TV" trap: a failed white-noise sensor spikes $e_t$ and hijacks curiosity unless gated by learning-progress or precision (Idea 5). High learning rates can destabilize running covariance.

**Minimal prototype**
2-layer MLP encoder/predictor ($D=64$) + $64\times 64$ running covariance, ~180 lines NumPy, >4,000 ticks/s CPU. First sign: $\text{rank}(C_z) > 30$ (no collapse) and faster food discovery in the retina forager.

**Combines with / conflicts with**
Combines with Ideas 1, 2, 3, 5, 7. Conflicts with pixel-reconstruction models.

---

### 5. Precision-Weighted Active Inference Controller (Streaming EFE)

**Pitch**
This brain keeps a small committee of world predictors and tracks how reliable each sensor channel currently is. It chooses actions that both pursue positive valence and resolve committee disagreements—automatically ignoring broken sensors and probing unfamiliar motors.

**Mechanism**
State: ensemble of $M=4$ forward models $\{f^{(m)}_\theta(s_t, a_t) \to (\hat{o}_{t+1}^{(m)}, \hat{v}_{t+1}^{(m)})\}$, per-channel EMA error variance $\sigma_i^2$, precision $\pi_i = (\sigma_i^2 + \epsilon)^{-1}$ (normalized), and signal variance $s_i^2$ (detecting frozen sensors).
Each tick: gate each sensor channel by $\tilde{\pi}_i = \pi_i \cdot \mathbb{I}[s_i^2 > \epsilon_{\text{dead}}]$. Sample $K=48$ action sequences of horizon $H=6$ (CEM/MPPI) and minimize Expected Free Energy:
$G(a_{0:H-1}) = \sum_{\tau=0}^{H-1} \left[-\frac{1}{M}\sum_m \hat{v}_{\tau+1}^{(m)} - \beta_{\text{ep}}\sum_i \tilde{\pi}_i\,\text{Var}_m(\hat{o}_{\tau+1,i}^{(m)})\right]$.
Update ensemble members online with slightly varied learning rates/noise masks to preserve epistemic diversity.
Innate: precision tracker, dead-sensor gate, EFE objective. Learned: ensemble forward models.

**Fit**
- Live: Single-tick precision updates and receding-horizon control.
- Always learning: Motor swaps or rule flips spike ensemble disagreement, triggering targeted re-exploration.
- Pluggable sensors: $\tilde{\pi}_i$ automatically mutes dead/noisy sensors and integrates informative new ones.
- Pluggable actuators: New motors have maximal ensemble variance, prompting immediate probing.
- General: One unified objective balances exploration and exploitation in every world.

**Evidence**
Tschantz, Baltieri, Seth & Buckley (2020, IJCNN — *Scaling Active Inference*) showed deep ensemble EFE with CEM outperforms DDPG by an order of magnitude in sample efficiency. Lanillos et al. (2021, arXiv:2112.01871) surveyed precision-weighted active inference for robotic sensor-fault tolerance.

**Risks**
Ensemble members collapse onto identical predictions over long runs without diversity injection (CBP/randomized priors); raw-pixel prediction is costly unless run in latent space; $4\times$ rollout compute.

**Minimal prototype**
$M=4$ 2-layer MLPs (64 units) + precision gate, ~270 lines NumPy, ~300 ticks/s CPU. First sign: adding white noise or freezing one sensor drops its $\tilde{\pi}_i$ by >90% within 100 ticks with <15% score loss.

**Combines with / conflicts with**
Combines with Ideas 2, 4 (in latent space), 7, 8. Overlaps with Idea 4's curiosity term (pick one epistemic bonus).

---

### 6. Closed-Form Continuous-Time Liquid Core with Cascade Synapses (CfC-Cascade)

**Pitch**
Instead of assuming a rigid clock, these "liquid" neurons adjust their reaction speed continuously to the actual elapsed time `dt` and current inputs. Every synapse also stores weights across three coupled timescales—fast, medium, and slow—so brief new habits don't wipe out old skills.

**Mechanism**
State: continuous hidden state $h \in \mathbb{R}^{128}$; every plastic weight matrix $W$ carries a 3-level Benna-Fusi cascade $(W^{(0)}, W^{(1)}, W^{(2)})$.
Each tick with `dt`: compute closed-form liquid update using active fast weights $W^{(0)}$:
$g = \tanh(W_g^{(0)}[h,x])$, $\;f = \text{sigmoid}(-W_f^{(0)}[h,x]\cdot\text{dt})$, $\;h_{\text{new}} = (1-f)\odot h + f\odot g$.
Neurons react rapidly during sudden disturbances (cart-pole tilt) and integrate slowly during steady phases.
Learning: apply online gradients $\Delta$ to $W^{(0)}$, then diffuse across cascade timescales every tick:
$W^{(0)} \leftarrow W^{(0)} + \Delta + \kappa_{01}(W^{(1)}-W^{(0)})$,
$W^{(1)} \leftarrow W^{(1)} + \kappa_{10}(W^{(0)}-W^{(1)}) + \kappa_{12}(W^{(2)}-W^{(1)})$,
$W^{(2)} \leftarrow W^{(2)} + \kappa_{21}(W^{(1)}-W^{(2)})$ ($\kappa_{01}\gg\kappa_{12}$).
Innate: CfC update, cascade diffusion rates. Learned: cascade weight levels.

**Fit**
- Live: Explicitly `dt`-parameterized; handles real-robot timing jitter natively.
- Always learning: Fast weights adapt immediately while slow stores cushion catastrophic forgetting.
- Pluggable sensors: Pairs with dynamic port router (Idea 7).
- Pluggable actuators: Feeds continuous downstream actuator heads.
- General: Adapts internal time constants automatically across fast drones and slow arms.

**Evidence**
Hasani et al. (2022, *Nature Machine Intelligence*) derived CfC networks, matching ODE Liquid Time-Constant networks 100× faster with strong continuous-control robustness. Benna & Fusi (2016, *Nature Neuroscience*) proved coupled multi-timescale synaptic cascades yield near-linear lifelong memory capacity.

**Risks**
Cascade spring-back resists *permanent* rule reversals (food becoming poison) until slow weights $W^{(2)}$ catch up; computing exact online gradients through nonlinear CfC requires truncation or RTRL approximation.

**Minimal prototype**
128-unit CfC + 3-level cascade inside StreamAC, ~220 lines NumPy, ~1,800 ticks/s CPU. First sign: survives $0.5\times$–$2\times$ `dt` jitter and retains >40% higher score than plain SGD after brief task interference.

**Combines with / conflicts with**
Combines with Ideas 1, 7, 9. Conflicts with Idea 3; partially tensions with Idea 8.

---

### 7. Set-Invariant Cross-Attention Port Router with Zero-Init Adapters (Dynamic Port Bus)

**Pitch**
Instead of wiring sensors and motors to fixed slots, the brain treats every device as an anonymous token on a shared bulletin board. New devices start silently at zero and fade in only if useful, never disrupting existing skills.

**Mechanism**
State: fixed workspace $Z \in \mathbb{R}^{16\times 32}$ plus a dictionary of active port adapters.
On `attach(sensor)`: allocate a modality adapter—running z-score + scalar-to-token lift (`vector`) or frozen pretrained feature/pooled embeddings (`image`/`audio`)—emitting tokens $u_i \in \mathbb{R}^{32}$ with learned channel embeddings $c_i$ and **zero-initialized** gates $\gamma_i = 0$.
Each tick: cross-attend $Z \leftarrow \text{LN}(Z + \sum_i \text{softmax}_i(Q K_i^\top/\sqrt{d})(\tanh(\gamma_i) V_i))$. Because $\gamma_i=0$ on attachment, tick-0 output is unchanged.
On `attach(actuator)`: allocate query $q_j$ and zero-init readout $a_j = \tanh(w_j^\top \text{CrossAttn}(q_j, Z) + \varepsilon)$. On `detach`: delete entry; softmax renormalizes.
Innate: Perceiver bus, zero-init gating. Learned: $c_i, \gamma_i, q_j, w_j$, attention weights.

**Fit**
- Live: Core shapes never change while ports attach/detach mid-run.
- Always learning: Gradients open $\gamma_i$ smoothly only for helpful sensors.
- Pluggable sensors: Permutation-invariant; immune to scrambled order and opaque names.
- Pluggable actuators: Adds/removes motor channels without rebuilding core weights.
- General: Unifies vectors, images, and audio in one latent workspace.

**Evidence**
Jaegle et al. (2022, ICLR Spotlight — Perceiver IO) cross-attended fixed latents over arbitrary modalities. Bohlinger et al. (2024, CoRL — URMA) used set-invariant morphological attention to control diverse unseen robots with one policy.

**Risks**
Randomly initialized $c_i$ adds warmup latency for scrambled vectors vs. a flat MLP; raw images must pool to $\le 32$ tokens to stay fast at 50 Hz.

**Minimal prototype**
$L=8, d=32$ cross-attention bus, ~180 lines NumPy, >2,000 ticks/s CPU. First sign: plugging a helpful sensor causes zero tick-0 drop and raises score within 1.5k ticks; noise sensors keep $\gamma_i \approx 0$.

**Combines with / conflicts with**
Combines as I/O front-end for all ideas (1–6, 8–10). Conflicts with none.

---

### 8. Surprise-Gated Modular Context Vault (Online Body-Identity Switcher)

**Pitch**
Instead of forcing one tangled network to remember every body at once, the brain keeps a library of compact "body profiles." Every tick it scores which profile best predicts its sensors, recalling old bodies within a second and spawning a fresh profile for unfamiliar ones.

**Mechanism**
State: vault of up to $K_{\max}=16$ lightweight modules $\mathcal{M}_k = (f_k, r_k, \pi_k, V_k)$ operating on fixed latent $z_t$ (Idea 7), plus belief distribution $b_k(t)$.
Each tick: each compatible module computes 1-step sensory+valence log-likelihood $\ell_k = -\frac{1}{\tau}\|\hat{z}_t^{(k)} - z_t\|^2 - \frac{1}{\tau_v}(\hat{v}_t^{(k)} - v_t)^2$. Update beliefs via tempered Bayes filter: $b_k(t) \propto (b_k(t-1)^{0.92} + \epsilon_0)\exp(\ell_k)$.
Only the winner $k^* = \arg\max_k b_k(t)$ acts and updates its weights; all dormant modules stay **strictly frozen**.
Spawning: if $k^*$'s rolling surprise $\text{EMA}(-\ell_{k^*})$ exceeds adaptive threshold $\theta_{\text{new}}$ for 100 consecutive ticks (2 s), spawn fresh module $\mathcal{M}_{K+1}$ (recycling least-recently-used if full).
Innate: Bayes surprise filter, freeze-inactive rule, spawn hysteresis. Learned: module weights.

**Fit**
- Live: Continuous online inference with no task-boundary labels or resets.
- Always learning: Active module trains continuously; dormant modules suffer zero forgetting.
- Pluggable sensors: Works on Idea 7's fixed-size latent $z_t$ across sensor changes.
- Pluggable actuators: Compatible modules share the actuator bus or spawn on embodiment change.
- General: Handles arbitrary unseen bodies and switches back to old ones in <1 s.

**Evidence**
Nagabandi, Finn & Levine (2019, ICLR — *Deep Online Learning via Meta-Learning / MOLe*) used Bayesian mixture dynamics with online spawning to adapt and recall non-stationary MuJoCo dynamics without task labels or forgetting.

**Risks**
Threshold $\theta_{\text{new}}$ is delicate: too low causes module fragmentation under noisy sensors; too high overwrites an old body before spawning. Isolated modules do not share skills unless backed by a shared trunk (Ideas 3/7).

**Minimal prototype**
Vault of 8 tiny StreamAC/TD-MPC modules (64 units) + Bayes filter, ~190 lines NumPy, >1,500 ticks/s CPU. First sign: >95% immediate retention upon returning to World A after training in World B.

**Combines with / conflicts with**
Combines with Ideas 1, 2, 7, 9. Partially overlaps with Idea 6.

---

### 9. `[WILD]` Neural Lock-In Amplifier (Orthogonal Micro-Dither for Blind Embodiment Discovery)

**Pitch**
Borrowing from radio receivers and biological micro-tremors, the brain injects a tiny, unique hum into each motor. Listening for each motor's exact frequency echoing through sensors and valence maps its body—and fixes swapped or reversed motors—in ~1 second without pausing.

**Mechanism**
State: per actuator $j$, unique incommensurate frequency $\omega_j \in [2,11]\,\text{Hz}$ (<25 Hz Nyquist), amplitude $\epsilon_j \in [0.01,0.06]$; quadrature accumulators $(I_{ij}, Q_{ij})$; reference Jacobian $J_{\text{ref}}$ and repair matrix $M \in \mathbb{R}^{n_a\times n_a}$ (init $I$).
Each tick: output $u_t = \text{clip}(M a^{\text{brain}}_t + \epsilon\odot\sin(\omega t), -1, 1)$. Demodulate $\Delta s_i = s_i(t)-s_i(t-1)$:
$I_{ij} \leftarrow (1-\alpha)I_{ij} + \alpha\frac{2}{\epsilon_j}\Delta s_i\sin(\omega_j t)$, $\;Q_{ij} \leftarrow (1-\alpha)Q_{ij} + \alpha\frac{2}{\epsilon_j}\Delta s_i\cos(\omega_j t)$ ($\alpha=0.03$).
Live Jacobian is $J_{ij} = \text{sign}(I_{ij})\sqrt{I_{ij}^2 + Q_{ij}^2}$ (and valence gradient $I_{v,j}$).
Self-healing: when $\|J_{\text{now}}-J_{\text{ref}}\|$ jumps, solve $M \leftarrow (J_{\text{now}}^\top J_{\text{now}}+\lambda I)^{-1}J_{\text{now}}^\top J_{\text{ref}}$. Anneal $\epsilon_j \to 0.01$ when stable.
Innate: oscillators, quadrature demodulator, least-squares repair. Learned: $J_{\text{ref}}, M$.

**Fit**
- Live: Continuous background probing without halting control.
- Always learning: Fixes motor inversions, swaps, and gain drifts in ~50–100 ticks (1–2 s).
- Pluggable sensors: Classifies new sensors as motor-coupled vs. external/dead within ~1 s.
- Pluggable actuators: New motor gets unused $\omega_{\text{new}}$; physical effects appear in ~1 s.
- General: Physics-agnostic system ID for any continuous body regardless of scrambled names.

**Evidence**
No known RL brain uses multi-frequency lock-in demodulation for dynamic embodiment repair. Closest work: Krstić & Wang (2000, *Automatica*) proved stability of sinusoidal Extremum Seeking Control for unknown nonlinear plants; biological micro-tremor active sensing (Ahissar & Arieli, 2001, unverified venue).

**Risks**
Long actuation delays shift phase unless calibrated via $Q_{ij}$; thresholded discrete sensors resist harmonic demodulation; insufficient alone for delayed planning (must sit under a controller).

**Minimal prototype**
~90 lines NumPy wrapping any policy, >20,000 ticks/s CPU. First sign: motor reversal and 2-motor swap on tracking/drone/arm self-heal in <100 ticks with zero policy retraining.

**Combines with / conflicts with**
Combines powerfully with Ideas 1, 2, 7, 8. Conflicts with none (anneal $\epsilon$ for Idea 5).

---

### 10. `[WILD]` Valence-Funded Hibernating Policy Market (Darwinian Capitalist Cortex)

**Pitch**
Instead of one network fighting forgetting, the brain runs an internal market of 128 tiny specialist "firms." Firms bet wealth on actions every tick: winners get paid when valence rises, while broke firms enter frozen hibernation—waking right back up when an old body returns.

**Mechanism**
State: $N=128$ micro-agents ("firms"), each a 16-unit RNN wired sparsely to random active ports, holding wealth $W_k \ge 0$ and familiarity $(\mu_k, \sigma_k)$.
Each tick: awake firms ($W_k > W_{\text{sleep}}$) compute match $m_k = \exp(-\|x_t^{\text{sub}}-\mu_k\|^2/\sigma_k^2)$ and stake $b_k = \eta m_k W_k$ for action $a^{(k)}_t$; output $a_t = \sum_k b_k a^{(k)}_t / (\sum_k b_k + \epsilon)$.
Next tick: with $\delta_t = v_t - \bar{v}_t$, firms forfeit $b_k$ and earn $\propto b_k\,\text{align}(a^{(k)}_{t-1}, a_{t-1})\,\text{sigmoid}(\delta_t/\tau)$. Wealthy firms tweak weights locally; broke firms **hibernate** (frozen; if $m_k>0.8$ while the market loses valence, a microloan wakes them). On stagnation, spawn mutated offspring wired into new ports.
Innate: auction, settlement, hibernation/microloan, speciation. Learned: firm weights, wealth, wiring.

**Fit**
- Live: Continuous tick-by-tick auction with persistent micro-RNN states.
- Always learning: Speciation adapts to new tasks; hibernation preserves old skills.
- Pluggable sensors: New offspring wire into new sensors and out-earn blind incumbents.
- Pluggable actuators: Mutants wire into new motors; inverted rivals bankrupt failing incumbents.
- General: Zero assumptions about differentiability or task structure.

**Evidence**
No known system combines wealth-gated hibernation with sparse pluggable port speciation for control. Closest work: Baum & Durdanović (2000, *Neural Computation* — Hayek Machine) evolved cooperating market agents; Holland's Learning Classifier Systems (1978, unverified details) introduced bucket-brigade bidding.

**Risks**
Market credit assignment in multi-DoF control (drone) is noisy and ~10× slower than gradients; wealth monopolies stall adaptation without taxation; wake-up gates can misfire.

**Minimal prototype**
64 linear-with-trace firms + auction, ~240 lines NumPy, ~3,000 ticks/s CPU. First sign: solves tracking/forager, retains >70% score returning to World A via hibernated wake-up, adopts new sensors.

**Combines with / conflicts with**
Combines with Ideas 7, 9. Conflicts with monolithic controllers (Ideas 1, 2) unless firms wrap tiny StreamAC agents.

---

## Part 2: Top 3 Ideas

### Rank 1: Idea 2 — Streaming Latent World Model with Real-Time MPPI Planning (Online TD-MPC)
**Why #1:** On a live 50 Hz benchmark with no pretraining and harsh mid-life shifts, sample efficiency and structural decoupling beat raw simplicity. Separating dynamics ($f_\theta$) from valence ($r_\psi$) lets Online TD-MPC recover from food-to-poison rule reversals in seconds (only $r_\psi$ updates) and recover from motor flips quickly (only $f_\theta$ updates), while natively producing sensory predictions for the benchmark's prediction metric. TD-MPC2 and DreamerV3 have already shown this paradigm masters >100 diverse continuous tasks with one fixed hyperparameter set. It is buildable in 2–3 days, and if it fails, the failure mode cleanly isolates whether online latent collapse, planning horizon, or forgetting is the real bottleneck.

### Rank 2: Idea 1 — Streaming Actor-Critic with ObGD & Continual Backprop (StreamAC-CBP)
**Why #2:** This has the highest chance of working reliably within 1–2 days of pure NumPy engineering. It is pure, replay-free, episode-free live learning with zero planner tuning, zero model bias, and verified fixes (ObGD + LayerNorm + CBP) for online divergence and loss of plasticity. Even where it trails world models on sample efficiency or rule flips, it provides an essential "true live learner" baseline—and wherever it fails (e.g., partial observability or body-switch retention), it pinpoints with surgical clarity which extra mechanisms are genuinely needed.

### Rank 3: Idea 8 — Surprise-Gated Modular Context Vault (Online Body-Identity Switcher)
**Why #3:** Neither Idea 1 nor Idea 2—nor any single monolithic network trained online—can pass the body-switch retention test without severe catastrophic forgetting. A surprise-gated context vault solves retention directly in ~190 lines of code by freezing inactive body profiles and recalling them within ~15 ticks via forward-prediction likelihood, without ever being told which world it is in. It meets all five properties when wrapping Idea 1 or Idea 2, takes 1–2 days to build, and teaches us something decisive if it fails: whether predictive surprise alone can distinguish genuine world switches from noisy sensors or gradual drift without fragmenting into redundant modules.

---

## Part 3: One Complete System

### Architecture: **LUMEN** (Live Unified Modular Embodied Network)

```
 [Sensors: vector / image / audio]                  [Actuators: [-1, 1]]
                |                                            ^
                v                                            | (+ orthogonal micro-dither)
  +---------------------------+                    +---------------------------+
  | Modality Adapters +       |                    | Neural Lock-In Amplifier  |
  | Precision Gate (Idea 5)   |---(demodulate)---->| & Motor Repair M (Idea 9) |
  +---------------------------+                    +---------------------------+
                | tokens (zero-init on attach)               ^
                v                                            | a_t
  +----------------------------------------------------------------------------+
  |           Set-Invariant Cross-Attention Port Bus (Idea 7)                  |
  |              fixed workspace Z  (L=16 x d=32)                              |
  +----------------------------------------------------------------------------+
                |                                            ^
                v                                            | MPPI + policy prior
  +---------------------------+                    +---------------------------+
  | Diagonal LRU-RTRL Core    |--- latent s_t ---->| Surprise-Gated Context    |
  | + Online JEPA-VICReg      |                    | Vault (up to 16 modules)  |
  | (Ideas 3 & 4)             |<-- curiosity c_t --| [Active: Online TD-MPC +  |
  +---------------------------+                    |  ObGD & CBP (Ideas 1,2,8)]|
                                                   +---------------------------+
```

### Modules, Wiring & Learning Rules
1. **Sensory Front-End & Precision Gate (Ideas 5 & 7):** Vector channels run streaming z-score normalization; `image`/`audio` ports pass through a frozen lightweight pretrained encoder to emit compact tokens. A per-channel precision gate $\tilde{\pi}_i$ tracks EMA prediction error and signal variance to automatically silence dead, stuck, or white-noise sensors.
2. **Dynamic Port Bus (Idea 7):** Cross-attention maps all active sensor tokens into a constant-size latent workspace $Z$, and actuator query tokens read actions out. Every newly attached port starts with a **zero-initialized residual gate**, guaranteeing zero behavioral shock on the tick it plugs in.
3. **Continuous Recurrent Perception Core (Ideas 3 & 4):** A 2-layer diagonal Linear Recurrent Unit (LRU, $D=128$) maintains infinite-horizon temporal state $s_t$ across ticks (inferring velocities, delays, and unseen targets). It trains continuously via exact $O(D)$ online RTRL on an action-conditioned JEPA latent prediction loss regularized by streaming VICReg (preventing collapse without replay or decoders). Its normalized latent surprise supplies a bounded curiosity bonus $c_t$ when external valence is flat.
4. **Peripheral Lock-In Reflex & Motor Repair (Idea 9):** Every attached actuator carries a tiny orthogonal harmonic micro-dither ($\omega_j \in [2,11]\,\text{Hz}$, amplitude $\epsilon_j$ annealed from $0.05 \to 0.01$ as dynamics stabilize). Quadrature demodulation tracks the live sensorimotor Jacobian $J_{\text{now}}$ in ~1 second. If a motor reverses or two motors swap mid-life, the linear pre-compensator $M \approx J_{\text{now}}^+ J_{\text{ref}}$ heals the wiring in <2 seconds before the cortex destabilizes.
5. **Surprise-Gated Context Vault with Online TD-MPC + ObGD/CBP (Ideas 1, 2, 8):** Up to 16 compact body-context modules each own a latent dynamics model $f_k(s_t, a_t)$, valence head $r_k(s_t, a_t)$, value $Q_k$, and policy prior $\pi_k$. Each tick, an exponential Bayes filter compares every compatible module's 1-step prediction error on $(s_t, v_t)$. Only the active winner $k^*$ plans via 50 Hz MPPI ($K=48, H=8$) and updates its weights via ObGD + Continual Backprop (preserving lifelong plasticity). Inactive modules stay frozen.

### Runtime Integration of New Sensors & Actuators
- **New sensor (`attach`):** Adapter + random channel embedding $c_i$ + zero-init gate $\gamma_i=0$ are registered. Within ~1 s, the Lock-In demodulator detects whether the sensor responds to self-motion; online JEPA prediction gradients open $\gamma_i$ if and only if the sensor reduces future latent surprise or improves valence prediction. Detaching deletes its dictionary entry; cross-attention renormalizes seamlessly.
- **New actuator (`attach`):** Assigned a free dither frequency $\omega_{\text{new}}$, zero-init policy head, and identity row in $M$. Within ~1–2 s, Lock-In maps its physical Jacobian; MPPI exploration noise immediately samples along the new channel, and positive valence/curiosity reinforces its policy head.

### First Minute of Life (0–60 s)
- **0–3 s (Body Discovery):** Safe low-amplitude orthogonal micro-dither + small random exploration babble. Running normalizers calibrate sensor scales; Lock-In builds the initial Jacobian $J_{\text{ref}}$; LRU-JEPA learns basic sensorimotor dynamics.
- **3–15 s (Active Exploration):** JEPA curiosity drives the brain through diverse states until valence gradients appear; $r_k$ and $f_k$ lock onto the world's physics and reward structure; MPPI begins purposeful control.
- **15–60 s (Skill Consolidation):** Dither shrinks to $0.01$; MPPI actions distill into the fast policy prior $\pi_k$ via ObGD; sensory precision gates settle and closed-loop performance climbs smoothly.

### How It Avoids Forgetting
Three complementary defenses operate at different timescales: (1) **1–2 s reflex layer:** Lock-In matrix $M$ absorbs reversible motor swaps/inversions without touching learned weights. (2) **Long-term retention:** When moved to a new body, sustained high surprise (>2 s, unfixable by $M$) spawns a new Context Vault module while freezing old modules untouched—yielding near-instant recall upon returning to an earlier body. (3) **Within-body lifelong plasticity:** ObGD bounds update shocks and Continual Backprop recycles dead units inside the active module so learning never stalls over hours of continuous operation.

---

## Part 4: Critique of the Test Bench

### How a Brain Could Game the Current Test Bench
1. **Port-signature dictionary cheating (fake generality & fake retention):** Because the five worlds have distinct sensor/actuator counts and modalities, a brain could hash `(sorted_port_sizes, modalities)` into a lookup table of completely separate, independently initialized agents. It would score near-100% on retention and multi-world benchmarks with **zero transfer**, zero shared representation, and total failure if two tasks ever share the same robot body.
2. **Memoryless reactive policies can coast through most worlds:** Target tracking, cart-pole (with velocity sensors), planar drone, and 2-joint arm are nearly Markovian from a single tick's observation vector. A purely feedforward policy with a tiny rolling buffer could match or beat genuinely recurrent live brains, masking failures in temporal credit assignment.
3. **Dense shaped valence hides true planning & exploration—and ignores physical robot constraints:** If `valence` provides smooth per-tick distance-to-goal shaping, even myopic greedy hill-climbers (or bare Lock-In extremum seeking) can score well without learning delayed consequences or curiosity. Meanwhile, there is no penalty for bang-bang motor chatter (`-1` to `+1` every tick) and no sensor/actuator latency or tick jitter—all of which break real robots immediately.

### Three Concrete Additions / Changes
1. **Same-Body Multi-Task + Forward-Transfer Score:** Include at least two distinct tasks inside the *exact same body* (identical port names/sizes/modalities, e.g., same drone or forager with a new goal rule) and measure **forward transfer** (learning speed on World C after training on A+B vs. a fresh brain). This kills port-hashing hacks and rewards genuinely general representations.
2. **Partial Observability, Latency & Sparse/Delayed Valence:** Mask velocities in one control world (e.g., position-only cart-pole or narrow-FOV retina with brief occlusion), inject a realistic 2–4 tick actuation delay in one world, and test at least one sparse/delayed valence regime (valence delivered only on target capture or eating). This verifies genuine live recurrence and multi-step credit assignment.
3. **Real-Robot Stressors (Gradual Drift, Variable `dt`, Action Smoothness):** Add a *gradual* physical drift event (e.g., mass or friction drifting $2\times$ over 60 s, which exposes brittle discrete context-switchers), jitter `dt` (e.g., 30–70 Hz), and track an action-smoothness metric ($\text{mean}\|a_t - a_{t-1}\|^2$) so chattering policies cannot outscore controllers safe for physical motors.
