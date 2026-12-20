# Waymo Driver AI architecture, its evolution (2009 to Dec 2026), foundation models, VLMs and planning

Source labels: **[Waymo]** = Waymo company claim (blog, research page, or paper by Waymo authors). **[Indep]** = independent journalist, analyst or third party. **[Low]** = secondary or aggregator source of lower reliability, not checked against a primary source.

## Q1. What are the parts of today's Waymo Foundation Model, how do they interact, and what runs onboard vs offboard?

### Takeaway
Waymo says (Dec 2025) that one "Waymo Foundation Model" powers three roles: the Driver, the Simulator and the Critic. Its fast path (System 1) is a sensor fusion encoder over camera, lidar and radar. Its slow path (System 2) is a driving VLM trained using Gemini. A world decoder takes both and outputs agent predictions, HD-map elements, ego trajectories and trajectory-validation signals. Large "teacher" models are distilled into smaller "students". The Driver student runs onboard in real time. The Simulator and Critic students run offboard at fleet scale. A separate onboard validation layer checks every trajectory the generative model proposes.

### Cited Findings
- Waymo's AI Team blog post "Demonstrably Safe AI For Autonomous Driving" is dated **Dec 9, 2025**. It describes three parts: a **Driver**, a closed-loop realistic **Simulator** and a **Critic**, "all powered by the same Waymo Foundation Model" [Waymo] — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- The post calls the Foundation Model a "versatile, state-of-the-art world model". It says the architecture has advantages over "pure end-to-end or modular approaches". It uses **learned embeddings as the interface between components** and allows **end-to-end backpropagation of signals during training**. It also emits **compact structured representations (objects, semantic attributes, roadgraph elements)** that support validation at inference time, simulation, and feedback signals for the Critic and RL [Waymo] — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- "Think Fast and Think Slow (also known as System 1 and System 2)" [Waymo] — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
  - **Sensor Fusion Encoder (System 1)**: fuses camera, lidar and radar inputs over time. It produces objects, semantics and embeddings for fast driving decisions.
  - **Driving VLM (System 2)**: works on rich camera data, is fine-tuned on Waymo driving data and tasks, and is "trained using Gemini". It handles rare, novel or semantically complex scenes. The post's example is a burning vehicle ahead: the VLM can signal a route change even when the lanes look clear.
  - **World Decoder**: takes the outputs of both encoders. It predicts the behavior of other road users, produces HD maps, generates ego trajectories, and emits signals for trajectory validation.
- **Teacher/student distillation** [Waymo] — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
  - Each role (Driver, Simulator, Critic) is first adapted from the Foundation Model into a large Teacher.
  - Teachers are too large to run onboard in real time or at cloud-simulation scale, so they are distilled into Students.
  - **Onboard**: Driver students run in real time. The onboard architecture "mirrors" the Foundation Model's structure to get the most out of distillation.
  - **Offboard**: Simulator and Critic students run at the scale needed to simulate and evaluate huge numbers of miles.
- **Driver**: Teacher models generate safe, comfortable and compliant action sequences. "A separate, rigorous onboard validation layer" checks the trajectories that the generative model produces [Waymo] — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- **Simulator**: supports closed-loop scenarios (near-collisions, bad weather, complex intersections). Scene conditions are set with text prompts, and dynamic elements through semantic conditioning. It outputs synthetic camera and lidar data [Waymo] — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- **Critic**: its Teachers produce training signals and evaluation datasets. Its Students analyze logs and grade driving quality [Waymo] — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- **Two learning flywheels** [Waymo] — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
  - Inner loop: RL in simulation, with rewards and penalties coming from the Simulator and the Critic.
  - Outer loop: the Critic flags poor behavior in real driverless driving. Alternative behaviors are generated as training data, the change is tested in simulation and verified by the Critic, and it ships only after the safety framework confirms "no unreasonable risk".
  - The post adds that fully autonomous mileage now "far exceeds" manually driven data.
- Feb 2026: the **Waymo World Model** is a generative simulator built on Google DeepMind's **Genie 3** [Waymo] — [Waymo blog](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation)
  - It produces both camera and lidar output.
  - It can be controlled by driving actions, scene layouts and language prompts.
  - It can turn dashcam or phone video into multimodal simulations.
  - A leaner variant runs long rollouts at lower compute cost.
  - The Decoder notes that Waymo released no benchmarks or independent evaluations with the announcement [Indep] — [The Decoder](https://the-decoder.com/waymo-taps-google-deepminds-genie-3-to-simulate-driving-scenarios-its-cars-have-never-seen/)
- Earlier framing, Oct 31, 2024: Waymo's "next-generation models" combine AV-specific AI with the "world knowledge" of LLMs and VLMs, under the name Waymo Foundation Model. The outputs cover scene interpretation, driving plans and agent trajectories. The model is "significantly enhancing" closed-loop simulation [Waymo] — [Waymo blog, Behind the Innovation](https://waymo.com/blog/2024/10/ai-and-ml-at-waymo/)
  - Anguelov, then Head of Research: "There is an opportunity to build a Waymo Foundation Model that marries ideas from the AV space…" [Waymo] — [Waymo blog](https://waymo.com/blog/2024/10/ai-and-ml-at-waymo/)
- Timothy B. Lee describes the three modules as follows [Indep] — [Understanding AI, Dec 17 2025](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
  - The VLM does "slow-thinking" whole-scene reasoning.
  - The sensor fusion encoder is "tuned for speed and accuracy" and splits the scene into objects using lidar matched to camera pixels.
  - The world decoder "chooses the vehicle's action".
  - He infers, without confirmation, that the object representation resembles Waymo's 2024 MoST "object vector" design.

### Inferences
- In a Dec 2025 production context, "Foundation Model" means a family: a large offboard model, adapted into role-specific teachers, then distilled into students. It does not mean one network running in the car. The model in the car is a distilled student whose structure mirrors the teacher (encoders, then decoder).
- The world decoder's outputs are explicit and structured (agents, map, trajectories, validation signals). This lets Waymo keep inspectable intermediate representations while still training end-to-end.

### Gaps
- No public numbers on parameter counts, onboard latency, or how often the VLM runs (every frame or on demand). It is also not public how the VLM's "signal" is injected into the decoder (embedding, text token, or discrete flag).
- Waymo has not said whether the onboard validator is learned, rule-based or hybrid. The Aug 2026 post calls it "AI-based" and says it checks physics constraints and traffic laws (see Q4).
- No public detail on which hardware generation first ran the Foundation Model student.

## Q2. How did the architecture change across eras (Google project, Firefly, 5th gen, 6th gen)?

### Takeaway
The stack began (2009 onward) as a classic modular pipeline: perception, then prediction, then planning, built on HD maps and hand-engineered rules. Deep learning entered perception early through the Google Brain collaboration, which Waymo credits with a 100x cut in pedestrian-detection errors. ML then spread to prediction and parts of planning. ChauffeurNet (2018) tested learned planning, but a hybrid ML-plus-rules planner stayed in production. By 2021 Waymo said every major module used ML. From 2023 to 2025 the many specialized models were merged into fewer, larger transformer foundation models, ending in the Dec 2025 Foundation Model (encoders plus world decoder, trained end-to-end, with an onboard validator). Waymo's own posts disagree on how generations are numbered.

### Cited Findings
- The Google Self-Driving Car Project began in 2009 [Waymo] — [Waymo blog 2021](https://waymo.com/blog/2021/08/most-experienced-urban-driver/)
  - Waymo says it has driven autonomously in San Francisco since 2009 and has gone through "five generations of development" up to the 5th-gen Driver [Waymo] — [Waymo blog 2021](https://waymo.com/blog/2021/08/most-experienced-urban-driver/)
- **Contradiction on generation numbering**
  - A 2023 Waymo blog calls Firefly "the first generation of our Waymo Driver" [Waymo] — [Waymo blog 2023, Austin](https://waymo.com/blog/2023/03/expanding-waymos-testing-to-austin/)
  - Waymo's 2019 IAA talk says it "set off in 2013 with Firefly… using the 3rd-generation of our technology" [Waymo] — [Waymo @ IAA 2019](https://waymo.com/blog/2019/09/waymo-iaa-frankfurt-2019/)
  - The Chrysler Pacifica carried the 4th-gen Driver [Waymo] — [Waymo blog 2023](https://waymo.com/blog/2023/03/expanding-waymos-testing-to-austin/)
- **Early deep learning**: Waymo engineers worked "side-by-side" with Google Brain to apply deep nets to pedestrian detection and cut the error rate **100x** "within months" [Waymo] — [Waymo I/O 2018 recap](https://waymo.com/blog/2018/05/google-io-recap-turning-self-driving-cars-from-scifi-to-reality-with-ai/)
  - PCWorld quotes Krafcik as saying errors fell from about 1 in 4 to about 1 in 400 [Indep] — [PCWorld](https://www.pcworld.com/article/3270931/car-tech/waymo-ai-self-driving-cars-safety.html)
  - No source I found gives the exact year (2013 is often claimed but unverified).
- **2018 hybrid planner**: coverage of ChauffeurNet reported that it performed worse than Waymo's production planner, which used a mix of ML and hand-coded rules [Indep] — [VentureBeat](https://venturebeat.com/technology/waymo-tests-ai-driving-system-that-learns-from-labeled-data); see also [The Register](https://www.theregister.co.uk/2018/12/12/waymo_presents_chauffernet)
- **2021 (5th gen)**: "Every major part of our software, whether it's perception, semantic understanding, behavior prediction, or planning, leverages advanced machine learning models" [Waymo] — [Waymo blog Aug 2021](https://waymo.com/blog/2021/08/most-experienced-urban-driver/)
  - Same post: more than 20M autonomous miles and more than 20B simulated miles. The 5th-gen sensors are lidar, cameras and imaging radar [Waymo] — [Waymo blog Aug 2021](https://waymo.com/blog/2021/08/most-experienced-urban-driver/)
- **Merging into foundation models**: Lesson 3, "Fewer, larger models are better". Waymo merged specialized modules (pedestrian detection, car tracking, light detection) into fewer, high-capacity foundation models so that "data rather than hand-built rules" decides what matters. This enables LLM-style scaling laws and "efficient teacher-student models to optimize onboard compute". Waymo stresses this is not a single black box [Waymo] — [Waymo blog, 10 AI Lessons, Aug 26 2026](https://waymo.com/blog/2026/08/10ailessons/)
- **Hand-engineered vs learned object representation**: Lee writes that early systems had programmers define object attributes by hand. Today's Waymo design learns the object representation, which he calls "closely analogous" to LLM token vectors. Dolgov: "There's a lot of richness that is very hard to engineer" [Indep, with Waymo quotes] — [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
- **6th gen (unveiled Aug 2024)**
  - Hardware listed as 13 cameras, 4 lidar, 6 radar [Low] — [insidedeeptech guide](https://www.insidedeeptech.com/waymo-driver-ojai-robotaxi-cities-safety-full-guide/)
  - The same source says the 4th-to-5th-gen transition replaced "numerous smaller ML models with a unified AI backbone" [Low, unverified] — [insidedeeptech](https://www.insidedeeptech.com/waymo-driver-ojai-robotaxi-cities-safety-full-guide/)
- **Timeline of Waymo research that fed the stack** (all [Waymo])
  - ChauffeurNet, 2018 — [arXiv 1812.03079](https://arxiv.org/abs/1812.03079)
  - BC-SAC "Imitation Is Not Enough", 2022 — [arXiv 2212.11419](https://arxiv.org/abs/2212.11419)
  - MotionLM, ICCV 2023 — [arXiv 2309.16534](https://arxiv.org/abs/2309.16534)
  - EMMA, Oct 2024 — [arXiv 2410.23262](https://arxiv.org/abs/2410.23262)
  - MoST, 2024 — mentioned in [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
  - Scaling laws, Jun 2025 — [arXiv 2506.08228](https://arxiv.org/abs/2506.08228)
  - Foundation Model blog, Dec 2025 — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
  - Waymo World Model, Feb 2026 — [Waymo blog](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation)
  - 10 AI Lessons, Aug 2026 — [Waymo blog](https://waymo.com/blog/2026/08/10ailessons/)
- Mileage over time [Waymo]
  - More than 20M autonomous miles in 2021 — [Waymo 2021](https://waymo.com/blog/2021/08/most-experienced-urban-driver/)
  - More than 100M fully autonomous miles by Dec 2025 — [Waymo Dec 2025](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
  - More than 200M fully autonomous miles, millions of road miles a week, and tens of billions of simulated miles by Aug 2026 — [Waymo Aug 2026](https://waymo.com/blog/2026/08/10ailessons/)

### Inferences
- A fair era model:
  1. 2009 to about 2013: modular, map-heavy, mostly engineered.
  2. About 2013 to 2019: deep learning moves into perception first, then prediction. Planning is a hybrid of ML and rules.
  3. About 2019 to 2023: ML in every module, with transformer research (MotionLM etc.).
  4. 2024 to 2026: a consolidated Foundation Model with learned interfaces, trained end-to-end, distilled onboard and wrapped by a validator.
- I found no Waymo statement tying specific architecture changes to specific hardware generations. Software eras and hardware generations should not be assumed to line up.
- HD maps survived every era. Lesson 2 (2026) still calls them a powerful "prior". In the Foundation Model the decoder also *produces* HD-map elements online — [Waymo Aug 2026](https://waymo.com/blog/2026/08/10ailessons/), [Waymo Dec 2025](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)

### Gaps
- No primary Waymo source details the 2009 to 2015 software architecture: the rule sets, the planner type (for example search or optimization based), or when cost functions were learned rather than tuned.
- I did not fetch the primary Waymo 6th-gen announcement. The sensor counts come from a low-reliability source.
- No primary source dates the move to transformer backbones in production.

## Q3. What does Waymo say about end-to-end vs modular, and why VLMs alone are not enough?

### Takeaway
Waymo's position is "modules trained end-to-end". It rejects both a pure pixels-to-steering black box and a hand-wired modular pipeline. Its own Gemini-based end-to-end research model, EMMA, documented why VLMs alone fall short: weak 3D spatial reasoning without lidar or radar, short temporal context, high inference cost, and the need for expensive closed-loop sensor simulation to validate it. The 2026 lessons post repeats these points: VLMs are "too slow for real-time control and lack spatial awareness".

### Cited Findings
- Dec 2025: Waymo says the architecture improves on "pure end-to-end or modular approaches". Embeddings act as the interfaces, and end-to-end backpropagation is used in training [Waymo] — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- Aug 2026, Lesson 4 "You can't build trust with a black box": pure end-to-end systems that map raw pixels to steering are hard to interpret. An independent, AI-based onboard validation layer is "non-negotiable for safely scaling at L4" [Waymo] — [Waymo blog](https://waymo.com/blog/2026/08/10ailessons/)
- Aug 2026, Lesson 7: Gemini-trained VLMs give high-level semantic hints, for example reading a police officer's hand signals at a crash scene. But VLMs are too slow for real-time control and lack spatial awareness, hence "thinking fast and slow" [Waymo] — [Waymo blog](https://waymo.com/blog/2026/08/10ailessons/)
- Secondary coverage says Waymo tested pure end-to-end approaches and found they fell short of its safety bar at scale [Low] — [Omega summary](https://www.omegatechnologysolutionsgroupinc.com/blog/waymo-ai-alone-wont-solve-self-driving-despite-rivals-bets-2eb417). I did not confirm this wording in the primary post.
- **EMMA (Oct 2024)** is research only [Waymo] — [Waymo EMMA blog](https://waymo.com/blog/2024/10/introducing-emma/)
  - Waymo says it "explores pros and cons of the pure end-to-end approach".
  - It lists the challenges of "EMMA as a standalone model for driving": limited long-term video processing and memory; no lidar or radar, which "requires the fusion of more sophisticated 3D sensing encoders"; inference-time optimization; efficient simulation for evaluation; and verifying intermediate decisions.
  - The page does not say EMMA runs in any vehicle.
- Dolgov on a single monolithic model: it "makes it very easy to get started, but it's wildly inadequate to go to full autonomy safely and at scale" [Waymo exec, quoted by Indep] — [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
- Anguelov: "You can still have modules and train things end-to-end." Also: "there is no consensus yet if it should be one component", and "We will take the thing that works best" [Waymo exec, quoted by Indep] — [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
  - TWIML #725, "Waymo's Foundation Model for Autonomous Driving with Drago Anguelov", covers end-to-end vs modular [Indep podcast] — [YouTube](https://www.youtube.com/watch?v=oNKt1yhY4GY)
- Lee's argument: Waymo is trained end-to-end "just like Tesla and Wayve". The real differences are "smaller than either side wants to admit", and Tesla and Wayve may downplay their own modularity for marketing. Tesla's Ashok Elluswamy: "We used to work on an explicit, modular approach because it was so much easier to debug" [Indep] — [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
- Lesson 10: improving a Level 2 driver-assist system toward full autonomy is "a false summit". Coverage reads this as an implied jab at Tesla [Waymo; Indep interpretation] — [Waymo blog](https://waymo.com/blog/2026/08/10ailessons/), [Motors Machine](https://motorsmachine.com/waymo-takes-a-shot-at-teslas-self-driving-its-a-false-summit/)

### Inferences
- Waymo's message shifted from "EMMA explores pure end-to-end" (2024) to "fewer, larger models, but not one black box, plus a validator" (2025 to 2026). The Gemini VLM survived as the System 2 advisor, not as the controller.

### Gaps
- No public ablation from Waymo comparing its Foundation Model against a pure end-to-end baseline on safety metrics. The "tested and found insufficient" claim has no published data behind it.

## Q4. What planning methods are documented (imitation, RL, closed-loop training, cost functions, rule layers)?

### Takeaway
Waymo's planning research runs in a clear sequence:
1. ChauffeurNet (2018): imitation plus synthesized perturbations and auxiliary losses.
2. BC-SAC (2022): imitation plus RL on hard scenarios.
3. MotionLM (2023): joint multi-agent prediction as autoregressive token modeling, which also serves as a joint prediction-planning formulation.
4. Scaling laws (2025): joint motion forecasting and planning models that improve in closed loop with compute.
5. The production Foundation Model (2025 to 2026): a generative trajectory decoder, refined by closed-loop RL with Simulator and Critic rewards, and wrapped by an onboard validation layer that checks physics and traffic-law constraints.

The learned parts are perception, prediction, trajectory generation and evaluation. The hand-specified parts are traffic-law and physics constraints in validation, reward design, and the safety framework and governance.

### Cited Findings
- **ChauffeurNet (Dec 2018)**: "Learning to Drive by Imitating the Best and Synthesizing the Worst" [Waymo] — [arXiv 1812.03079](https://arxiv.org/abs/1812.03079), [Waymo research page](https://waymo.com/research/chauffeurnet-learning-to-drive-by-imitating-the-best-and-synthesizing-the-worst/), [blog "Learning to Drive: Beyond Pure Imitation"](https://waymo.com/blog/2018/12/learning-to-drive-beyond-pure-imitation_26/)
  - Even with **30M examples** and mid-level input and output representations (no raw perception or control), pure imitation is "not sufficient".
  - Agents trained only on imitation got stuck behind parked cars and could not recover from deviations on curves.
  - The fix was synthesized perturbations plus extra losses that penalize collisions and going off-road.
  - The architecture is a FeatureNet plus an AgentRNN.
  - It replaced the "primary planner module(s)" to drive a Pacifica on a private test track.
- **BC-SAC, "Imitation Is Not Enough" (Dec 2022)** [Waymo] — [Waymo research page](https://waymo.com/research/imitation-is-not-enough-robustifying-imitation-with-reinforcement-learning), [arXiv 2212.11419](https://arxiv.org/abs/2212.11419)
  - Adds a behavior-cloning term to the Soft Actor-Critic actor loss.
  - The reward is simple: collision plus off-road.
  - Trained on more than 100k miles of urban human driving.
  - More than **38% fewer safety events** on the hardest scenarios than IL-only or RL-only.
  - Stated limitations: it ignores how other agents react to the ego car's out-of-distribution actions, and the IL/RL trade-off must be picked by heuristic.
- **MotionLM (ICCV 2023)** [Waymo] — [arXiv 2309.16534](https://arxiv.org/abs/2309.16534), [Waymo research page](https://waymo.com/research/motionlm)
  - Trajectories become discrete motion tokens, trained with next-token prediction. No anchors or latent variables.
  - One autoregressive decode yields the joint distribution over the futures of interacting agents.
  - The factorization allows temporally causal conditional rollouts. Example: a pedestrian yields when conditioned on a turning car.
  - Ranked 1st on the WOMD interactive challenge.
- **Scaling laws (2025)**: the model family is "encoder-decoder autoregressive transformers" for *joint* motion forecasting and planning. It models 8 agents jointly with motion "action tokens" in the MotionLM style [Waymo] — [arXiv 2506.08228v2](https://arxiv.org/html/2506.08228v2)
  - Closed-loop planning evaluation: 30 s scenarios at 10 Hz, 128 rollouts per step, executing only the first 0.1 s of the chosen plan, which is MPC-like replanning — [arXiv 2506.08228v2](https://arxiv.org/html/2506.08228v2)
- **Production (2025 to 2026)**
  - Closed-loop simulation in which "traffic reacts to the Driver" enables RL (Lesson 5). Open-loop replay is not enough because logged traffic ignores the ego car [Waymo] — [Waymo blog Aug 2026](https://waymo.com/blog/2026/08/10ailessons/)
  - The Critic scores safety, traffic-law compliance, turn smoothness and braking comfort. Without it the Driver would be "grading its own homework" (Lesson 6) [Waymo] — [Waymo blog Aug 2026](https://waymo.com/blog/2026/08/10ailessons/)
  - The data flywheel (Lesson 9): the Critic and rider feedback flag issues. Data is extracted and auto-labeled, models are retrained, then validated in simulation and the safety framework [Waymo] — [Waymo blog Aug 2026](https://waymo.com/blog/2026/08/10ailessons/)
  - The validator checks every proposed trajectory against **physics constraints and traffic laws** and acts as a "hard backstop" (Lesson 4) [Waymo] — [Waymo blog Aug 2026](https://waymo.com/blog/2026/08/10ailessons/)
  - The world decoder also emits "signals for trajectory validation" [Waymo] — [Waymo blog Dec 2025](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
  - Governance (Lesson 8): deployment decisions rest on a quantitative data engine plus expert human judgment and safety governance [Waymo] — [Waymo blog Aug 2026](https://waymo.com/blog/2026/08/10ailessons/)

### Inferences
- **Learned**: perception and fusion; semantic reasoning (VLM); prediction, HD-map elements and trajectory generation (world decoder); Simulator and Critic models; part of the validator ("AI-based").
- **Hand-specified**:
  - traffic-law and physics constraints in validation;
  - RL reward composition (BC-SAC used hand-picked collision and off-road terms, and the production rewards come from the Critic, whose criteria are human-chosen);
  - the HD-map prior;
  - the safety-case and deployment gates.
- The documented path from ChauffeurNet to BC-SAC to closed-loop RL with the Critic matches Waymo's repeated thesis that imitation alone fails in rare and out-of-distribution states.

### Gaps
- No public description of the production planner's cost function, the exact rule layer, or the validator's fallback behavior (for example, a minimal-risk maneuver or a fallback trajectory).
- I did not fetch the "joint prediction-planning" follow-ups that use MotionLM inside an ego planner. MotionLM itself frames forecasting as serving planning, and the scaling paper merges the two. A specific "MotionLM planner" paper was not verified here.

## Q5. What exactly do the scaling-laws paper (arXiv 2506.08228) and EMMA (arXiv 2410.23262) find?

### Takeaway
Scaling laws: in driving, joint forecasting and planning follow LLM-like power laws in compute, and the gains carry into closed loop. Compute-optimal model size should grow about 1.5x as fast as data, and driving models are about 50x smaller than LLMs at equal compute. EMMA: a Gemini 1.0 Nano-1 based, camera-only, text-output end-to-end model. It reached state of the art on nuScenes planning and was competitive on WOMD and WOD detection. Chain-of-thought gave +6.7% on planning. Its documented limitations led to it being framed as research, not deployment.

### Cited Findings
- **Scaling laws**: "Scaling Laws of Motion Forecasting and Planning — Technical Report" by Baniodeh, Goel, Ettinger, …, Sapp, Anguelov. v1 Jun 9 2025, v2 Sep 8 2025 [Waymo] — [arXiv](https://arxiv.org/abs/2506.08228); companion blog — [Waymo blog Jun 2025](https://waymo.com/blog/2025/06/scaling-laws-in-autonomous-driving/)
  - **Data**: the abstract says "~500K hours"; Table 1 says 447K hours. Also 59.8M 30-second run segments (about 6M unique runs), 373B agent instances and 541M training examples. Each example uses 5 s of history to predict 11 s of future — [arXiv html v2](https://arxiv.org/html/2506.08228v2). **The paper contradicts itself: ~500K vs 447K hours.**
  - **Models**: 84 models from about 900K to 118M parameters, across 7 compute budgets covering more than 2 orders of magnitude — [arXiv html v2](https://arxiv.org/html/2506.08228v2)
  - **Compute-optimal scaling**: N_opt ∝ C^0.63±0.08 and D_opt ∝ C^0.44±0.06, so model size should grow about 1.5x faster than data. At equal compute an optimal LLM is about 50x larger than an optimal driving model. Loss is fit as L(C) = aC^b + L∞, with a possible irreducible term — [arXiv html v2](https://arxiv.org/html/2506.08228v2)
  - **Closed loop**: the failure rate (collisions, or progress far from human driving) falls as a power law in pretraining compute. This counters worries that open-loop metrics do not transfer — [arXiv abstract](https://arxiv.org/abs/2506.08228), [arXiv html v2](https://arxiv.org/html/2506.08228v2)
  - **Inference-time compute**: sampling and clustering many outputs (8 to 1024 samples) lets small models match larger ones, up to a crossover point. Past it, the larger model is more efficient. No numeric crossover value is given — [arXiv html v2](https://arxiv.org/html/2506.08228v2)
  - **Data mix / cross-agent transfer**: models trained without the AV agent transfer zero-shot to the AV. About 10 observed miles of other agents are worth 2 to 3 miles of ego demonstrations (same AV platform) — [arXiv html v2](https://arxiv.org/html/2506.08228v2)
  - Training loss correlates strongly with evaluation metrics — [arXiv](https://arxiv.org/abs/2506.08228)
  - The paper makes no explicit claim that it is linked to the production stack — [arXiv html v2](https://arxiv.org/html/2506.08228v2)
- **EMMA**: "End-to-End Multimodal Model for Autonomous Driving" by Hwang, Xu, Lin, …, Sapp, Zhou, Guo, Anguelov, Tan. v1 Oct 30 2024, v3 Sep 23 2025, accepted at TMLR [Waymo] — [arXiv](https://arxiv.org/abs/2410.23262)
  - Built mainly on **Gemini 1.0 Nano-1**, with a PaLI-X variant — [arXiv html v3](https://arxiv.org/html/2410.23262v3)
  - Inputs are surround camera video plus text (navigation, ego state). Outputs are trajectories, 3D boxes and road-graph elements, all written as text and selected by task prompts — [arXiv](https://arxiv.org/abs/2410.23262)
  - nuScenes planning L2: 0.14 / 0.29 / 0.54 m at 1 / 2 / 3 s, average 0.32 m. EMMA+ averages 0.29 m. That is a 17.1% average L2 improvement over BEV-Planner — [arXiv html v3](https://arxiv.org/html/2410.23262v3)
  - WOMD: EMMA+ with CoT reaches L2 0.027 / 0.203 / 0.543 m at 1 / 3 / 5 s. CoT improved the 5 s error from 0.610 m to 0.543 m — [arXiv html v3](https://arxiv.org/html/2410.23262v3)
  - Chain-of-thought on the internal planning set gave +6.7% relative overall: meta-decision +3.0%, critical objects +1.5%, both together +5.7% — [arXiv html v3](https://arxiv.org/html/2410.23262v3)
  - WOD camera-primary detection: +16.3% relative vehicle precision at equal recall vs BEVFormer — [arXiv html v3](https://arxiv.org/html/2410.23262v3)
  - Co-training planning, detection and road graph improved all three tasks — [arXiv](https://arxiv.org/abs/2410.23262)
  - Stated limitations: limited 3D reasoning without lidar or radar fusion; needs costly sensor simulation for closed-loop evaluation; higher compute than conventional models; "faces challenges for real-world deployment" — [arXiv html v3](https://arxiv.org/html/2410.23262v3), [Waymo EMMA blog](https://waymo.com/blog/2024/10/introducing-emma/)
  - Lee calls EMMA a research prototype with "poor spatial reasoning ability and high computational costs" [Indep] — [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)

### Inferences
- EMMA's limitations map directly onto the Dec 2025 production design:
  - no lidar or radar → a separate sensor fusion encoder (System 1);
  - slow inference → the VLM becomes a slow System 2 advisor, and students are distilled;
  - closed-loop evaluation cost → the Genie-3-based World Model and the Simulator students.

  This is my inference from timing and design. Waymo has not stated the causal link.
- The scaling paper's small models (at most 118M parameters) and "data-hungry" ratio fit Waymo's push for exponentially growing driverless data and for distillation into compact onboard students.

### Gaps
- No public scaling results for the full Foundation Model (with the VLM). The 2025 paper covers only motion forecasting and planning on structured inputs.

## Q6. Where do sources contradict each other on how "end-to-end" the system is?

### Takeaway
"End-to-end" is used in two senses. In the training sense (gradients flow through all modules), Waymo's Foundation Model is end-to-end, and Lee stresses this. In the architectural sense (one network from pixels to controls with no intermediate representations), Waymo explicitly says it is not: it keeps three modules, structured outputs, HD-map priors and a separate validator. Coverage that says Waymo "rejects end-to-end" and coverage that says Waymo "is end-to-end just like Tesla" are both partly right.

### Cited Findings
- Waymo: the architecture is better than "pure end-to-end or modular approaches", with end-to-end backprop through learned embeddings [Waymo] — [Waymo blog Dec 2025](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- Lee: Waymo's commercial vehicles are "controlled by a foundation model trained end-to-end… just like Tesla and Wayve" [Indep] — [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
- Waymo, Aug 2026: pure end-to-end black boxes are hard to trust, and fewer, larger models are "not a single black box" [Waymo] — [Waymo blog](https://waymo.com/blog/2026/08/10ailessons/)
- Coverage framing Waymo as anti-end-to-end, against Tesla [Indep/Low] — [Motors Machine](https://motorsmachine.com/waymo-takes-a-shot-at-teslas-self-driving-its-a-false-summit/), [Omega](https://www.omegatechnologysolutionsgroupinc.com/blog/waymo-ai-alone-wont-solve-self-driving-despite-rivals-bets-2eb417)
- EMMA is titled "End-to-End" but is a research model. Waymo lists the challenges of using it "as a standalone model for driving" [Waymo] — [Waymo EMMA blog](https://waymo.com/blog/2024/10/introducing-emma/)
- Anguelov: whether it should be one component has "no consensus yet" [Waymo exec via Indep] — [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
- Factual inconsistencies to flag:
  - Firefly is called "first generation" in one Waymo post — [Waymo 2023](https://waymo.com/blog/2023/03/expanding-waymos-testing-to-austin/) — and "3rd-generation technology" in another — [Waymo 2019](https://waymo.com/blog/2019/09/waymo-iaa-frankfurt-2019/)
  - The scaling dataset is "~500K hours" in the abstract but 447K hours in Table 1 — [arXiv html v2](https://arxiv.org/html/2506.08228v2)
  - Thirumalai's title differs by source: "VP of Engineering, Onboard" in 2024 — [Waymo 2024](https://waymo.com/blog/2024/10/ai-and-ml-at-waymo/) — while 2026 coverage varies between onboard software and AI foundations. Anguelov is "Head of Research" in 2024 — [Waymo 2024](https://waymo.com/blog/2024/10/ai-and-ml-at-waymo/) — and "head of AI foundations" in TWIML listings.
  - The Dec 2025 post itself does not argue that "VLMs alone are insufficient". That argument is explicit only in EMMA's limitations (2024) and Lesson 7 (2026) — [Waymo Dec 2025](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving), [Waymo Aug 2026](https://waymo.com/blog/2026/08/10ailessons/)

### Inferences
- The most accurate one-line description: a modular, end-to-end-trainable foundation model (three learned modules with embedding interfaces and structured outputs), distilled onboard and wrapped by an independent validation layer and HD-map prior. It is neither a classic hand-wired pipeline nor a monolithic pixels-to-controls network.

### Gaps
- No independent technical audit of the onboard stack exists. Every architecture detail comes from Waymo's own disclosures or from journalists relaying Waymo interviews.
- I could not retrieve the Yahoo/Autos exclusive interview with Thirumalai (HTTP 403), so its extra quotes are not included.
