# What Waymo leaders and engineers have said in talks, podcasts and interviews about how the Waymo AI is built

Scope note: everything below is **company-side** (Waymo executives, engineers, or Waymo blog posts used as the reference point). None of it is independently verified. Where a claim comes from a secondary write-up (news article, summary site) rather than a transcript, it is marked "(secondary)". Auto-generated podcast transcripts were used for Practical AI and Gradient Dissent, so exact wording may be off.

## What specific technical claims have these people made, and when?

### Takeaway
From 2022 to 2026 Waymo speakers tell one story that grows more specific over time. First, many small ML models were merged into a few large ones. Then came a large off-board "Waymo Foundation Model" that is distilled into onboard "students". Its form is end-to-end training plus explicit structure ("structure-augmented end-to-end"), with one model family serving three roles: Driver, Simulator and Critic. A VLM trained with Gemini handles slow semantic reasoning, and a separate onboard validation layer checks the Driver's output. No speaker has ever disclosed a model size or parameter count.

### Cited Findings

**Dragomir (Drago) Anguelov: VP and Head of AI Foundations (earlier Head of Research)**
- Gradient Dissent (W&B), page dated July 14, 2022: ML is "core parts of the system", both onboard and offboard. Earlier stacks were modular, with many hand-built pieces. The trend is toward fewer, larger learned modules. Whether fully end-to-end is better is "an open question": academic benchmarks favor end-to-end, but production also needs robustness, debuggability, fast iteration and "simulability". Intermediate representations are cheaper to simulate and to train closed-loop. — [Gradient Dissent report (secondary summary of transcript)](https://forge.coreweave.com/wandb/wandb_fc/gradient-dissent/reports/Drago-Anguelov-Robustness-Safety-and-Scalability-at-Waymo--VmlldzoyMzAwNzY1)
- Same interview, on the long tail: "rare is not the same as hard". Ensemble disagreement mostly flags hard but useless examples, such as distant cars with about 5 lidar points. His group built rarity estimation and "GradTail", which defines long-tail examples by how far their gradients sit from their class's mean gradient. Rare examples improve models more than hard ones. With good agent models, simulation can multiply data "100X". He calls maps "a prior, not ground truth" and lidar a cheap safety feature. — [Gradient Dissent](https://forge.coreweave.com/wandb/wandb_fc/gradient-dissent/reports/Drago-Anguelov-Robustness-Safety-and-Scalability-at-Waymo--VmlldzoyMzAwNzY1)
- NVIDIA GTC 2025, talk "Advancing AI to Build the Most-Trusted Driver" [S72844], March 2025 (secondary blog write-up). EMMA, an end-to-end multimodal LLM-based model built on Gemini, maps raw camera input to trajectories, objects and road-graph elements. Co-training across these tasks "yields improvements across all three domains". Stated limits: it "can process only a small amount of image frames", it has no lidar or radar input, and it "is computationally expensive". He also presented SceneCrafter, which uses multi-view diffusion to edit real logs (layout, weather, time of day) for simulation. — [A Silicon Valley Insider write-up, Mar 21 2025](https://asiliconvalleyinsider.com/2025/03/21/the-most-trusted-driver-dragomir-anguelov/)
- TWIML AI Podcast #725, March 31, 2025. Topics: the "Waymo Foundation Model"; VLMs and generative AI for perception, planning and simulation; fusing lidar, radar and camera; end-to-end vs modular; transfer to new cities and freeways; ML-based simulation as the future of AV testing. — [TWIML episode page](https://twimlai.com/podcast/twimlai/waymos-foundation-model-for-autonomous-driving/). As quoted by Timothy B. Lee: "end-to-end" is a training strategy, not an architecture. "We will take the thing that works best." "There is no consensus yet if it should be one component." — [Understanding AI, Dec 17 2025](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
- Practical AI ep. 336, Nov 13, 2025:
  - Sensors: "camera, LIDAR, radar and microphones", about a dozen cameras plus half a dozen lidar and radar units. The input is "billions of sensor reading per second or even tens of billions". Context is "five to ten seconds", though "some can argue twenty, thirty".
  - Waymo "always has used AI or ML". Models "have streamlined and become fewer and fewer", toward a few onboard models and "in some cases one".
  - Modularity and end-to-end training are "orthogonal concepts".
  - His team builds off-board foundation models "not limited by how much computer latency constraints you have". These curate data and teach the onboard models.
  - The Waymo Foundation Model combines VLM benefits with "bespoke Waymo architecture innovations". He did not name Gemini.
  - VLMs are not trained on lidar or radar, so fusing those inputs is ongoing work. Because VLMs hallucinate, Waymo puts "the safety harness around them".
  - EMMA "can be quite good, but it has limitations too". He presented a System 2 / System 1 split, with a slow reasoner guiding a fast reflexive model, as an open research question.
  - Scaling laws resemble LLM scaling laws, but motion data is "nowhere near as diverse as language tokens", so it needs more examples per parameter. Better open-loop prediction "seems to correlate" with closed-loop performance, but "is not always true". MotionLM tokenizes motion.
  - Simulation must avoid covariate shift and use reactive agents. Waymo runs "millions of virtual miles every day".
  - He declined to give onboard architecture details or model sizes.
  — [Practical AI transcript](https://practicalai.show/336/transcript)
- Related company paper (co-authored by Anguelov, June 2025): about 500,000 hours of driving data. Motion-forecasting quality follows a power law in training compute, and closed-loop performance follows a similar trend. — [Waymo blog "Scaling laws in autonomous driving"](https://waymo.com/blog/2025/06/scaling-laws-in-autonomous-driving/); [arXiv 2506.08228](https://arxiv.org/pdf/2506.08228)

**Dmitri Dolgov: co-CEO (formerly CTO)**
- Lex Fridman #147, Dec 20, 2020. The part of the transcript reviewed covers history only: the 2009–2010 goals of 100,000 autonomous miles and 10 routes of 100 miles, and the ~2013 pivot from freeway driver-assist to a fully driverless driver, which he called "fundamentally different". — [Transcript](https://lawwu.github.io/transcripts/P6prRXkI5HM.html); [episode date](https://www.podpage.com/demo-lex-fridman/147-dmitri-dolgov-waymo-and-the-future-of-self-driving-cars)
- a16z "AI Revolution" (with David George), posted Aug 5, 2024:
  - He rejects the "end-to-end vs rules" framing: "It's that and then some." Waymo builds end-to-end models in stages, and "you can do backprop through the whole thing". Current models have weaknesses (hallucination, goal-oriented planning, 3D spatial reasoning), so extra layers are needed on top.
  - On distillation: "you're much better off training a huge model and then distilling it into a small model."
  - Scaling laws apply to driving, and older models were "severely undertrained". Data quality matters more than raw mileage.
  - Simulation turns one real event into "thousands or tens of thousands of variations". "Tens of billions of miles" have been simulated. Rider-only miles were then ">15 million".
  - Sensors: cameras, lidar and imaging radar, all built in-house, for redundancy. Radar "degrades more gracefully" in fog and rain.
  — [a16z transcript](https://a16z.com/dmitri-dolgov-waymo-ai/)
- To Timothy B. Lee (Understanding AI, Dec 17, 2025). A monolithic model like EMMA "makes it very easy to get started, but it's wildly inadequate to go to full autonomy safely and at scale." "Milliseconds really matter. Accuracy matters." "There's a lot of richness that is very hard to engineer." — [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
- Cheeky Pint podcast, Mar 24, 2026:
  - Each sensor stream has its own encoder. A generative decoder outputs driving actions, and inference runs entirely onboard: "nothing real-time in the cloud".
  - One large off-board foundation model is specialized into three teachers: Driver, Simulator and Critic. "Each one of the teachers trains its own student, the driver, the simulator, the critic."
  - Fine-tuning a VLM with a camera encoder and trajectory decoder (EMMA) drives well in nominal cases but is "orders of magnitude away" from production. Imitation learning is not enough. Closed-loop RL fine-tuning (RLFT) uses the Critic as the reward.
  - Intermediate structure (objects, roads, signs, speed limits) supports simulation, real-time safety validation and reward specification.
  - Architecture matters less than metrics, evaluation, training recipes and data: "there are no silver bullets".
  - The 4th-gen system had "many smaller ML models". A big gain came when the 5th generation moved to AI as the backbone.
  - Example: the system inferred a pedestrian behind a bus from lidar returns under the bus.
  - 6th-gen software is "largely the same" as 5th-gen.
  - Scale at the time: about 3,000 cars, about 500k rides/week and over 4M autonomous miles/week.
  — [Cheeky Pint](https://cheekypint.substack.com/p/the-20-year-journey-to-fully-autonomous)
- Sequoia AI Ascent 2026 fireside / Training Data podcast (May 2026; secondary write-up):
  - The model is a "multimodal world-action-language model" serving three roles: driver, simulator and critic.
  - "The basic vanilla end-to-end system is insufficient." "There's a massive difference between using end-to-end versus purely relying on it." "The world model has to be controllable." "The driver is generalizing incredibly well."
  - "We've given over 20 million fully autonomous rides."
  — [The Deep Feed write-up](https://www.thedeepfeed.ai/posts/2026-05-01-waymo-foundation-model-20m-rides/); [Training Data episode listing, May 4 2026](https://pocketcasts.com/podcast/training-data/4cd0e900-0a48-013d-5da1-0acc26574db2/waymos-dmitri-dolgov-20-million-rides-and-the-road-to-full-autonomy/011fb4e8-e94c-47e4-8818-a686175b6184)
- YC Startup School 2026, "Seven Lessons From Building AI for the Physical World", published Aug 3, 2026:
  - The model is a "multimodal world action language model", an encoder-decoder trained end-to-end with a fast path and a slow path. He calls it "structure-augmented end-to-end", which enables a real-time safety validation layer.
  - "Bet on a system that's maximally learned and minimally constrained." "Just doing that basic vanilla end-to-end is not enough."
  - Train large models, "then distill into smaller, more efficient models". He says this gives better scaling than training small models directly.
  - The same Foundation Model runs on 5th- and 6th-gen hardware (Jaguar I-PACE, Ojai, Hyundai Ioniq).
  - "There's no digitized version of the internet for the physical world."
  - The world model "leverages… Google DeepMind's Genie 3". "Closed loop simulation is absolutely required for evaluation."
  - "At scale, the long tail is the problem space."
  — [YC Root Access](https://www.ycrootaccess.com/p/dmitri-dolgov-seven-lessons-from)

**Srikanth Thirumalai: VP of Onboard Engineering / Onboard Software**
- Fortune exclusive, Oct 18, 2024. The "Waymo Foundation Model" handles perception, behavior prediction, simulation and driving decisions. The onboard "Student" is distilled from a large "Teacher" to fit the car's real-time and power budget. Waymo would not share parameter counts. He called driving an extreme "long-tail" learning problem in which the AI must "generalize really well". Synthetic simulation covers weather that the current cities lack. — [Fortune](https://fortune.com/2024/10/18/waymo-self-driving-car-ai-foundation-models-expansion-new-cities/)
- Ai4 conference (Fortune, Aug 15, 2025). Per Fortune, Gemini is the only generative model Waymo has tested, and how multimodal models like Gemini fit into the stack is under "intense research". "A lot more work" is needed to make the system "as simple as possible". He calls lidar and radar "an additional safety net". — [Fortune](https://fortune.com/2025/08/15/waymo-srikanth-thirumalai-interview-ai4-conference-las-vegas-lidar-radar-self-driving-safety-tesla/)
- Axios exclusive, Aug 26, 2026: "just pure end-to-end systems are not able to meet our safety bar at the scale that we operate." Better AI cannot make up for inadequate sensing. — [Axios (via search snippet; page returned 403)](https://axios.com/2026/08/26/waymo-ai-shortcut-self-driving); [AI Understanding summary](https://aiunderstanding.org/news/waymo-tells-axios-there-is-no-ai-shortcut-to-safe-self-driving)
- His companion blog post, Aug 26, 2026, "10 AI Lessons from 200+ Million Fully Autonomous Miles":
  - "Fewer, larger models", which is "not a single black box", with "efficient teacher-student models".
  - An independent AI validation layer checks every trajectory against physics and traffic law. He calls it "non-negotiable".
  - HD maps serve as a prior.
  - The Critic runs over "tens of billions of simulated miles". Closed-loop simulation enables RL.
  - VLMs "trained with Gemini" give semantic hints, for example a police officer's hand signals, but are too slow and lack spatial awareness, hence "thinking fast and slow".
  - The data flywheel: the Critic and rider feedback flag issues, the data is auto-labelled, models are retrained, then validated in simulation.
  - L2 is a "false summit".
  — [Waymo blog](https://waymo.com/blog/2026/08/10ailessons/)

**Vincent Vanhoucke: Distinguished Engineer**
- NeurIPS 2024 Expo talk/panel "AI for Autonomous Driving at Scale" (Dec 2024), and AI for Good 2025 "Foundation models for autonomous driving". Found as listings only, with no content retrieved. — [NeurIPS Expo](https://neurips.cc/Expo/Conferences/2024/talk%20panel/100349); [AI for Good](https://aiforgood.itu.int/event/foundation-models-for-autonomous-driving/)
- Feb 2026, quoted by The Information on the Waymo World Model: "A world model, you can think of it as an AI generated video game… so realistic…". — [The Information on X](https://x.com/theinformation/status/2020988716961890413)
- CVPR 2026 talk "Lessons from Driving 200 Million Fully Autonomous Miles" (secondary, Chinese-language report on one slide, "How we built our World Model"). The slide shows Pre-training (Genie 3) → Mid-training ("Add Waymo-specific sensors and properties": multi-camera, lidar, radar, HD map) → Post-training ("Fine-tune and distill to the task at hand": "Long Sensor Simulation", "Planning"). The article's parameter estimate ("tens to hundreds of billions") is the author's speculation, not Waymo's. — [OFweek, Jun 8 2026](https://mp.ofweek.com/auto/a356714653687)

**Manasi Joshi: Director of Engineering, Systems Intelligence & ML**
- VB Transform 2026 (VentureBeat, Jul 29, 2026):
  - "Eval-centric development": "Eval is not a one-time task to launch a model."
  - Model lineage: transformers (2017) → LLM/VLM/VLA → generative multimodal foundation models.
  - Data comes from first-party logs plus "some third-party data", with priority on data efficiency.
  - Long-tail slices have dedicated data and metrics: vulnerable road users, railroad crossings, construction zones.
  - Release and expansion decisions are approved by humans: "This is not AI-driven and completely automated."
  - Compute is budgeted across data processing, training, distillation, simulation and eval.
  - Internal AI agents triage telemetry and failed eval jobs.
  - Scale: 220M+ rider-only miles.
  — [VentureBeat](https://venturebeat.com/technology/at-waymo-an-ai-project-isnt-ready-until-its-evals-are-not-when-the-model-performs-well?utm_admin=197742)

**Satish Jeyachandran: VP Engineering, hardware**
- His statements come mainly through the Waymo blog and press coverage, not long-form interviews. The 6th-gen suite reportedly has 13 cameras, 4 lidar and 6 radar, plus audio receivers. The 5th gen had 29 cameras and 5 lidar. Coverage says "42% fewer sensors". The camera is 17 MP. The new lidar better penetrates weather and avoids distortion from reflective signs. The suite has integrated sensor cleaning. — [Waymo blog, Feb 2026](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver); [Automotive World](https://www.automotiveworld.com/news/waymos-6th-gen-driver-goes-live-with-42-fewer-sensors/); [The Register](https://www.theregister.com/2026/02/12/waymo_6th_gen_autonomous_driving_system/)

**Tekedra Mawakana: co-CEO**
- Her talks are almost entirely non-technical (safety, trust, scaling discipline). TechCrunch Disrupt, Oct 2025: other robotaxi firms must do more to prove safety. Stanford GSB, May 2026: "'Safe enough' isn't good enough." "We are building the driver. We are not building vehicles." Resisting pressure to scale "takes a tremendous amount of discipline". She cites a ~13x reduction in serious-injury crashes (paraphrased). — [TechCrunch](https://techcrunch.com/2025/10/27/robotaxi-companies-must-do-more-to-prove-safety-waymo-co-ceo-says/); [Stanford Daily, May 27 2026](https://stanforddaily.com/2026/05/27/waymo-co-ceo-tekedra-mawakana-outlines-vision-for-a-world-of-autonomous-vehicles/); [Bloomberg video, Feb 11 2026](https://www.bloomberg.com/news/videos/2026-02-11/waymo-co-ceo-on-the-road-to-1-million-rides-a-week-video)

**Mauricio Peña: Chief Safety Officer**
- Senate Commerce written testimony, Feb 4, 2026. It covers Systems Safety, Verification & Validation and Risk Management methodologies, and a safety case that pressure-tests "the assumptions in our various safety methodologies". The full text was not retrievable (403). He is quoted in a June 2025 blog post on safety assessment. — [Waymo blog short on testimony](https://waymo.com/blog/shorts/chief-safety-officer-dr-mauricio-pena-testimony/); [Waymo "Safe to deploy", Jun 2025](https://waymo.com/blog/2025/06/safe-to-deploy/)

**Blog reference point (for comparison)**
- Waymo AI Team, Dec 9, 2025:
  - The Foundation Model powers Driver, Simulator and Critic. It mixes learned embeddings (end-to-end backprop) with compact structured representations (objects, semantics, roadgraph).
  - Think Fast: a Sensor Fusion Encoder over camera, lidar and radar. Think Slow: a Driving VLM "trained using Gemini".
  - A World Decoder outputs behavior predictions, HD maps, trajectories and validation signals.
  - Teachers are distilled into Students, for onboard use and also for cloud-scale simulation.
  - A separate onboard validation layer checks trajectories.
  — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)

### Inferences
- The architecture became public in steps. Distillation (2024) came first, then the Foundation Model name (Oct 2024). The Driver/Simulator/Critic triad and think-fast/slow with Gemini appeared in the Dec 2025 blog, then RLFT with the Critic as reward (Mar 2026), then the Genie-3-based world model and its pre-, mid- and post-training recipe (Feb–Jun 2026). Talks after Dec 2025 mostly restate the blog in more colloquial form. The talk-only details are RLFT with the Critic as reward, "nothing real-time in the cloud", the 4th-gen "many small models" vs 5th-gen "AI backbone" history, and "6th-gen software largely the same as 5th".
- "Learned vs rule-based": speakers consistently say the core is "maximally learned". The explicit non-learned or constraint parts named are the onboard validation layer (physics and traffic-law checks; the 2026 blog calls it "AI-based"), HD map priors, and human-governed release decisions.

### Gaps
- **Model sizes and parameter counts**: never disclosed. Thirumalai/Fortune (2024) and Anguelov (Practical AI, 2025) both declined. A claim that Anguelov said Waymo's driving model is "about 50x smaller than an optimal language model" (attributed to a Nov 21, 2025 "Mobility Forum" interview) surfaced only in a search-engine summary. I could not find or verify the source, so treat it as unverified.
- **Training data volume**: the only concrete figure is ~500k hours of driving in the June 2025 scaling paper. No speaker gave the foundation model's total training-data size. Joshi mentions "some third-party data" without detail.
- **TWIML #725 and the Sequoia/AI Ascent talk**: no full transcript was retrieved. Claims rely on show notes and secondary write-ups (Understanding AI, The Deep Feed).
- **Lex Fridman #147 (2020)**: only the history section of the transcript was reviewed.
- No Waymo appearances found on Decoder/The Verge, and no Waymo-led CVPR Workshop on Autonomous Driving keynote by Anguelov was confirmed. The CVPR 2026 Vanhoucke talk is known only from a single-slide secondary report.
- Primary texts for Peña's Senate testimony and the Axios Thirumalai interview were blocked (403). Jeyachandran's interview-style remarks were not found beyond blog and press coverage.

## Where do statements change over time or contradict each other or the blog?

### Takeaway
The direction is steady. Over time "end-to-end vs modular" shifts from "an open question" (2022), through "that and then some" (2024), to "pure end-to-end cannot meet our safety bar" (2026). Most apparent contradictions come from wording: Waymo calls its own model "trained end-to-end" while attacking "pure/vanilla end-to-end". A few factual numbers do not line up across talks.

### Cited Findings
- **End-to-end stance over time:**
  - 2022, Anguelov: "an open question" — [Gradient Dissent](https://forge.coreweave.com/wandb/wandb_fc/gradient-dissent/reports/Drago-Anguelov-Robustness-Safety-and-Scalability-at-Waymo--VmlldzoyMzAwNzY1)
  - Aug 2024, Dolgov: "that and then some", backprop through staged models — [a16z](https://a16z.com/dmitri-dolgov-waymo-ai/)
  - Mar 2025, Anguelov: "no consensus yet if it should be one component" — [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
  - Dec 2025, Dolgov: EMMA-style monolith "wildly inadequate" — [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
  - Mar 2026, Dolgov: "orders of magnitude away" — [Cheeky Pint](https://cheekypint.substack.com/p/the-20-year-journey-to-fully-autonomous)
  - Aug 2026, Thirumalai: "pure end-to-end systems are not able to meet our safety bar" — [Axios](https://axios.com/2026/08/26/waymo-ai-shortcut-self-driving)
- **"Trained end-to-end" vs "end-to-end is insufficient"**: the Dec 2025 blog says embeddings allow end-to-end backprop, and Understanding AI reads it as "a foundation model trained end-to-end". Talks condemn "vanilla" or "pure" end-to-end. Anguelov reconciles the two by calling end-to-end "a training strategy, not a model architecture". — [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving); [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems); [YC Root Access](https://www.ycrootaccess.com/p/dmitri-dolgov-seven-lessons-from)
- **How many models**: Anguelov (Nov 2025) speaks of a trend toward few onboard models, "in some cases one". The 2026 blog says "fewer, larger models", "not a single black box". Dolgov's 2026 talks describe one foundation model plus three distilled students and a separate validation layer. — [Practical AI](https://practicalai.show/336/transcript); [Waymo blog Aug 2026](https://waymo.com/blog/2026/08/10ailessons/); [Cheeky Pint](https://cheekypint.substack.com/p/the-20-year-journey-to-fully-autonomous)
- **Gemini attribution**:
  - Dolgov's spoken appearances reviewed (a16z 2024, Cheeky Pint, Startup School 2026) never name Gemini, only "VLMs" (and Genie 3).
  - Anguelov (Nov 2025) also did not name it.
  - Thirumalai (Aug 2025) said Gemini was the only generative model tested and was still under "intense research".
  - The blogs (Dec 2025, Aug 2026) state the VLM is "trained using/with Gemini".
  - A secondary article claims Dolgov "confirmed" a Gemini-based fleet model in an Understanding AI interview. The Understanding AI piece actually attributes the Gemini point to the Waymo blog, not to Dolgov.
  — [Fortune 2025](https://fortune.com/2025/08/15/waymo-srikanth-thirumalai-interview-ai4-conference-las-vegas-lidar-radar-self-driving-safety-tesla/); [Waymo blog Dec 2025](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving); [Understanding AI](https://www.understandingai.org/p/waymo-and-teslas-self-driving-systems)
- **System 1 / System 2**: in Nov 2025 Anguelov framed the slow-reasoner/fast-reflex split as an open research question. Three weeks later the Dec 9, 2025 blog presented it as the deployed "Think Fast / Think Slow" architecture. — [Practical AI](https://practicalai.show/336/transcript); [Waymo blog](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- **Validation layer described differently**: Dolgov ties real-time safety validation to structured intermediate representations. Thirumalai's blog calls it an "independent AI-based validation layer" checking physics and traffic law, a "hard backstop". Whether it is learned or rule-based is not settled publicly. — [Cheeky Pint](https://cheekypint.substack.com/p/the-20-year-journey-to-fully-autonomous); [Waymo blog Aug 2026](https://waymo.com/blog/2026/08/10ailessons/)
- **Inconsistent scale numbers**:
  - Dolgov at Startup School 2026: ~500k trips/week, "over four million" miles/week, >200M total miles, 15 US cities. The write-up notes the per-week and total figures are hard to reconcile. — [YC Root Access](https://www.ycrootaccess.com/p/dmitri-dolgov-seven-lessons-from)
  - Cheeky Pint (Mar 2026): about 3,000 cars, 11 cities (10 public). — [Cheeky Pint](https://cheekypint.substack.com/p/the-20-year-journey-to-fully-autonomous)
  - Joshi (Jul 2026): 220M+ miles, "17x fewer serious crash injuries". — [VentureBeat](https://venturebeat.com/technology/at-waymo-an-ai-project-isnt-ready-until-its-evals-are-not-when-the-model-performs-well?utm_admin=197742)
  - Mawakana (May 2026): ~13x, paraphrased. — [Stanford Daily](https://stanforddaily.com/2026/05/27/waymo-co-ceo-tekedra-mawakana-outlines-vision-for-a-world-of-autonomous-vehicles/)
  - Dolgov (Aug 2024): 3.5x fewer injury crashes. — [a16z](https://a16z.com/dmitri-dolgov-waymo-ai/)
  - These numbers differ partly because they come from different dates and metrics.
- **Simulation volume**: "tens of billions" of simulated miles (Dolgov, 2024; blog, 2026) vs "millions of virtual miles every day" (Anguelov, 2025). These are compatible in order of magnitude only if counted cumulatively. — [a16z](https://a16z.com/dmitri-dolgov-waymo-ai/); [Practical AI](https://practicalai.show/336/transcript); [Waymo blog Aug 2026](https://waymo.com/blog/2026/08/10ailessons/)
- **Cities as the unit of expansion**:
  - In 2022 Anguelov said each new city needs local data, tuning and safety analysis.
  - In 2026 Dolgov says capability is defined by "operating domain", not by city, and that "four cities in just one day" launched (Feb 24, 2026: Dallas, Houston, San Antonio, Orlando).
  — [Gradient Dissent](https://forge.coreweave.com/wandb/wandb_fc/gradient-dissent/reports/Drago-Anguelov-Robustness-Safety-and-Scalability-at-Waymo--VmlldzoyMzAwNzY1); [Cheeky Pint](https://cheekypint.substack.com/p/the-20-year-journey-to-fully-autonomous); [YC Root Access](https://www.ycrootaccess.com/p/dmitri-dolgov-seven-lessons-from); [The Deep Feed](https://www.thedeepfeed.ai/posts/2026-05-01-waymo-foundation-model-20m-rides/)
- **Generality vs difficulty**: Dolgov says he "can't think of any aspect of driving" the core tech doesn't support, and that "the driver is generalizing incredibly well". In the same interview he says each extra "nine" of reliability costs ~10x more effort. — [Cheeky Pint](https://cheekypint.substack.com/p/the-20-year-journey-to-fully-autonomous)

### Inferences
- The strongest shift is in the city-expansion story: from per-city work (2022) to domain-based generalization with multi-city same-day launches (2026). This lines up with the move to a single foundation model shared across hardware generations.
- The Gemini relationship seems to be played down in executive speech and stated mainly in writing. That may be deliberate positioning ("bespoke Waymo architecture" with Gemini as the source of world knowledge), but this is an inference.
- Anguelov's Nov 2025 framing of System 1/2 as "open" may just reflect caution before the blog launch, not a real difference of opinion.

### Gaps
- No source found where a Waymo speaker explicitly corrects or contradicts another.
- Whether the validation layer is learned, rule-based or hybrid is not stated plainly anywhere I found.

## What do they say is still hard?

### Takeaway
They agree the long tail and its validation ("the next nines") is the core remaining problem. Specific open technical items they name: VLM hallucination and out-of-domain detection; adding lidar and radar to VLMs without losing world knowledge; simulation that is both realistic and cheap; closed-loop vs open-loop metric mismatch; cold weather; and making the system simpler.

### Cited Findings
- Anguelov, 2022. Open questions: end-to-end vs modular in production; realistic, risk-correlated agent simulation; detecting rare cases and knowing when not to trust models; scaling cheaply across cities and vehicle types; robustness to rare cases without hurting common ones. Moving research into production "can triple or quintuple the work". — [Gradient Dissent](https://forge.coreweave.com/wandb/wandb_fc/gradient-dissent/reports/Drago-Anguelov-Robustness-Safety-and-Scalability-at-Waymo--VmlldzoyMzAwNzY1)
- Dolgov, 2024:
  - Current models have weaknesses: hallucination, goal-oriented planning, 3D spatial reasoning.
  - Other hard problems: hard real-time decisions; a realistic enough simulator; feeding deployment data back into training; scaling by "multiple orders of magnitude".
  - The difficulty sits in the "remaining 0.0001%" ("0.001%" elsewhere in the same interview).
  — [a16z](https://a16z.com/dmitri-dolgov-waymo-ai/)
- Anguelov, GTC 2025: EMMA's limits are few frames, no lidar or radar, and high compute cost. — [A Silicon Valley Insider](https://asiliconvalleyinsider.com/2025/03/21/the-most-trusted-driver-dragomir-anguelov/)
- Thirumalai, Aug 2025: integrating generative AI is "intense research". "A lot more work" is needed to make the system "as simple as possible". — [Fortune](https://fortune.com/2025/08/15/waymo-srikanth-thirumalai-interview-ai4-conference-las-vegas-lidar-radar-self-driving-safety-tesla/)
- Anguelov, Nov 2025:
  - Controlling hallucination and detecting out-of-domain inputs.
  - Adding lidar and radar to VLMs while keeping their world knowledge.
  - Simulators that are both maximally realistic and affordable at scale.
  - Open-loop gains that don't always carry over to closed-loop.
  - Fleet coordination (charging, sharing construction info), still "largely future work".
  — [Practical AI](https://practicalai.show/336/transcript)
- Dolgov, Mar 2026:
  - Each added "nine" costs ~10x effort.
  - Freeways carry higher-severity tail risks (debris, spinouts).
  - Cold weather "affects the entire stack": sensor cleaning and heating, and motion control on slippery roads.
  - Specialization and validation still take substantial work before deployment.
  — [Cheeky Pint](https://cheekypint.substack.com/p/the-20-year-journey-to-fully-autonomous)
- Dolgov, May and Aug 2026: "At scale, the long tail is the problem space". A one-in-a-million-mile event happens daily across the fleet. Validation, not capability, is the gating step before deployment. — [YC Root Access](https://www.ycrootaccess.com/p/dmitri-dolgov-seven-lessons-from); [The Deep Feed](https://www.thedeepfeed.ai/posts/2026-05-01-waymo-foundation-model-20m-rides/)
- Thirumalai, Aug 2026: black-box interpretability is the reason for the validation layer. Simulation and supervised driving "can smooth over novel situations", so there is "no substitute for fully autonomous experience". — [Waymo blog](https://waymo.com/blog/2026/08/10ailessons/)
- Joshi, Jul 2026: demand for compute, storage, memory and network is growing faster than supply. Long-tail slices (VRUs, rail crossings, construction) need dedicated eval data. — [VentureBeat](https://venturebeat.com/technology/at-waymo-an-ai-project-isnt-ready-until-its-evals-are-not-when-the-model-performs-well?utm_admin=197742)
- Mawakana, 2025–26: the hard part is scaling with discipline and earning public trust through sustained evidence. — [Stanford Daily](https://stanforddaily.com/2026/05/27/waymo-co-ceo-tekedra-mawakana-outlines-vision-for-a-world-of-autonomous-vehicles/); [TechCrunch](https://techcrunch.com/2025/10/27/waymos-co-ceo-on-the-challenge-of-scaling-robotaxis-safely)

### Inferences
- The stated hard problems have moved from capability (perception, prediction, simulation realism, 2022) to validation and economics (the next nines, simulation cost, compute supply, scaling discipline, 2026). Sensor-modality fusion into VLMs appears to be the main remaining model-architecture problem they name openly.
- Upcoming deployments (London and Tokyo for left-side driving, plus snow climates) are where speakers point for further generalization tests. Dolgov calls left-side driving "not that hard for computers", while winter weather is the harder case. — [Cheeky Pint](https://cheekypint.substack.com/p/the-20-year-journey-to-fully-autonomous)

### Gaps
- No speaker gave quantitative failure data: intervention rates, remote-assistance frequency, or which scenario classes still fail most.
- No public talk found in which Peña details validation methodology for learned components specifically. His full testimony text was not retrievable.
