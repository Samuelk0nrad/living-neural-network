# Waymo perception, behaviour prediction, label generation and the Waymo Open Dataset (to December 2026)

Note on sourcing. Items marked [fetched] were read in this session (Dec 2026). Items marked [arXiv, from knowledge] link to the canonical arXiv record of a well-known paper, but the page was not opened in this session. The report writer should treat them as reliable bibliographic pointers but should not quote numbers from them that are not given here. "Company claim" means Waymo is reporting on its own work. "Independent" means third-party evaluation, such as a public leaderboard or another group's paper.

## Q1. Which models are known or likely used in production vs pure research?

### Takeaway
Waymo almost never says that a named paper's model runs on the car. The only official account of the production stack is architectural. From late 2024 onward, Waymo describes a "Waymo Foundation Model" with three parts. A sensor-fusion encoder (camera + lidar + radar) handles fast reactions. A Gemini-trained Driving VLM handles slow reasoning. A "World Decoder" predicts the behaviour of other road users and outputs trajectories. Large teacher models are distilled into onboard student models, and an independent validation layer checks the output. Named papers (VectorNet, MultiPath++, Wayformer, MotionLM, SWFormer, etc.) are best read as published snapshots of the research lineage behind those components. EMMA (end-to-end multimodal) is explicitly research.

### Cited Findings
**Official production architecture (company claims)**
- Waymo's Dec 2025 post describes the Waymo Foundation Model as powering the Driver, the Simulator and the Critic. Its perception "System 1" is a sensor-fusion encoder that "fuses camera, lidar, and radar inputs over time, producing objects, semantics, and rich embeddings for downstream tasks." [fetched] — [Waymo blog, Dec 2025](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- In the same post, "System 2" is a Driving VLM: "Trained using Gemini, it leverages Gemini's extensive world knowledge". It is fine-tuned on Waymo driving data and used for rare scenes, for example a burning vehicle ahead. [fetched] — [Waymo blog, Dec 2025](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- Both encoders feed a "World Decoder", which "uses these inputs to predict other road users behaviors". It also produces HD-map elements, ego trajectories and signals for trajectory validation. Learned embeddings form the interface between components, and the model "supports full end-to-end signal backpropagation during training". Compact structured outputs (objects, attributes, roadgraph) are kept for validation, simulation and critic feedback. [fetched] — [Waymo blog, Dec 2025](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- Teacher models for the Driver, Simulator and Critic are too large to run onboard or at cloud scale, so they are distilled ("we safely distill them into smaller Student models"). The onboard student's architecture mirrors the Foundation Model. A separate, rigorous onboard validation layer checks trajectories. [fetched] — [Waymo blog, Dec 2025](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving)
- The Oct 2024 post introduced the name "Waymo Foundation Model": AV-specific ML combined with the world knowledge of VLMs. [search snippet] — [Waymo blog, Oct 2024](https://waymo.com/blog/2024/10/ai-and-ml-at-waymo/)
- The Aug 2026 "10 AI lessons" post says the following [fetched] — [Waymo blog, Aug 2026](https://waymo.com/blog/2026/08/10ailessons/):
  - Waymo consolidated specialised modules into "fewer, high-capacity, specialized foundation models" to benefit from scaling laws.
  - It keeps an independent AI validation layer, which is "non-negotiable for safely scaling at L4".
  - It uses camera + lidar + radar ("Cameras are incredible, but they aren't enough") and HD maps as a prior.
  - Gemini-based VLMs give semantic hints but "are too slow for real-time control and lack sufficient spatial awareness on their own".
- The June 2025 scaling-laws work used "Waymo's internal dataset" of 500,000 hours of driving. It found that motion-forecasting quality follows a power law in training compute, that more inference compute helps hard scenarios, and that closed-loop planning follows a similar trend. The blog does not claim deployment. [fetched] — [Waymo blog, Jun 2025](https://waymo.com/blog/2025/06/scaling-laws-in-autonomous-driving/)
- The technical report adapts the MotionLM framework (an encoder-decoder transformer with joint, autoregressive token prediction) with a Wayformer-style early-fusion encoder. Optimal scaling grows model size about 1.5x as fast as dataset size. [search snippet] — [Scaling Laws of Motion Forecasting and Planning, arXiv 2506.08228](https://www.alphaxiv.org/abs/2506.08228); [Waymo research page](https://waymo.com/research/scaling-laws-of-motion-forecasting-and-planning/)

**Catalogue of named research and its likely relation to production**

Perception (lidar, camera, radar, fusion):
- *StarNet* (2019): targeted, sparse lidar detection — [arXiv 1908.11069, from knowledge](https://arxiv.org/abs/1908.11069)
- *MVF, End-to-End Multi-View Fusion* (CoRL 2019): fuses bird's-eye and perspective lidar views — [arXiv 1910.06528, from knowledge](https://arxiv.org/abs/1910.06528)
- *Pillar-based Object Detection* (ECCV 2020, Google/Waymo): builds on nuTonomy's PointPillars [arXiv 1812.05784](https://arxiv.org/abs/1812.05784), which is not a Waymo paper — [arXiv 2007.10323, from knowledge](https://arxiv.org/abs/2007.10323)
- *RSN, Range Sparse Net* (CVPR 2021): selects foreground in the range image, then runs sparse convolution, for real-time long-range lidar detection — [arXiv 2106.13365, from knowledge](https://arxiv.org/abs/2106.13365)
- *SWFormer, Sparse Window Transformer* (ECCV 2022) — [arXiv 2210.07372, from knowledge](https://arxiv.org/abs/2210.07372)
- *LidarNAS* (ECCV 2022): neural architecture search over lidar views and operators — [arXiv 2210.05018, from knowledge](https://arxiv.org/abs/2210.05018)
- *4D-Net* (ICCV 2021): fuses lidar and camera over time — [arXiv 2109.01066, from knowledge](https://arxiv.org/abs/2109.01066)
- *DeepFusion* (CVPR 2022): deep-feature lidar-camera fusion with InverseAug and LearnableAlign — [arXiv 2203.08195, from knowledge](https://arxiv.org/abs/2203.08195)
- *CramNet* (ECCV 2022): camera-radar fusion — [arXiv 2210.09267, from knowledge](https://arxiv.org/abs/2210.09267)
- *PPBA* (ECCV 2020): progressive population-based augmentation for lidar — [arXiv 2004.00831, from knowledge](https://arxiv.org/abs/2004.00831)
- *SPG* (ICCV 2021): semantic point generation for domain robustness — [arXiv 2108.06709, from knowledge](https://arxiv.org/abs/2108.06709)
- *MoST* (CVPR 2024): multi-modality scene tokenisation for motion prediction — [arXiv 2404.19531, from knowledge](https://arxiv.org/abs/2404.19531)
- *Open-vocabulary 3D panoptic segmentation* (ECCV 2024) — [arXiv 2401.02402, from knowledge](https://arxiv.org/abs/2401.02402)
- *Unsupervised 3D perception with 2D VLM distillation* (ICCV 2023) — [arXiv 2309.14491, from knowledge](https://arxiv.org/abs/2309.14491)
- *GINA-3D* (CVPR 2023): generative object assets; it is linked from the dataset page — [arXiv 2304.02163, from knowledge](https://arxiv.org/abs/2304.02163); [WOD about page, fetched](https://waymo.com/open/about/)

Relation to production: none of these perception papers is officially confirmed as deployed. The Dec 2025 description of a temporal camera + lidar + radar fusion encoder that emits objects, semantics and embeddings matches the direction of 4D-Net, DeepFusion and CramNet. This is an inference, not a Waymo statement.

Behaviour prediction:
- *ChauffeurNet* (2018): rasterised imitation-learning planner — [arXiv 1812.03079, from knowledge](https://arxiv.org/abs/1812.03079)
- *MultiPath* (CoRL 2019): rasterised CNN with fixed anchor trajectories and a Gaussian mixture output — [arXiv 1910.05449, from knowledge](https://arxiv.org/abs/1910.05449)
- *VectorNet* (CVPR 2020, Waymo + Google Research): polyline graph encoding of the map and agents — [arXiv 2005.04259, from knowledge](https://arxiv.org/abs/2005.04259)
- *TNT* (CoRL 2020): target-driven prediction — [arXiv 2008.08294, from knowledge](https://arxiv.org/abs/2008.08294)
- *DenseTNT* (ICCV 2021): anchor-free dense goals; won the 2021 WOD motion challenge (independent leaderboard) — [arXiv 2108.09640, from knowledge](https://arxiv.org/abs/2108.09640); [challenge report arXiv 2106.14160](https://arxiv.org/abs/2106.14160)
- *Scene Transformer* (ICLR 2022): joint multi-agent prediction with masking — [arXiv 2106.08417, from knowledge](https://arxiv.org/abs/2106.08417)
- *MultiPath++* (ICRA 2022): sparse vectorised inputs, context gating, learned anchors, ensembling — [arXiv 2111.14973, from knowledge](https://arxiv.org/abs/2111.14973)
- *Occupancy Flow Fields* (RA-L 2022) — [arXiv 2203.03875, from knowledge](https://arxiv.org/abs/2203.03875)
- *StopNet* (ICRA 2022): scalable whole-scene occupancy — [arXiv 2206.00991, from knowledge](https://arxiv.org/abs/2206.00991)
- *Wayformer* (ICRA 2023): a simple, efficient attention-based encoder whose early fusion works best — [arXiv 2207.05844, search result](https://arxiv.org/pdf/2207.05844)
- *MotionDiffuser* (CVPR 2023): diffusion model for joint prediction — [arXiv 2306.03083, from knowledge](https://arxiv.org/abs/2306.03083)
- *MotionLM* (ICCV 2023): motion as language tokens, autoregressive joint rollout — [arXiv 2309.16534, from knowledge](https://arxiv.org/abs/2309.16534)
- Scaling laws (2025) — [arXiv 2506.08228](https://www.alphaxiv.org/abs/2506.08228)

Relation to production: the strongest public evidence of production lineage is the scaling study (MotionLM + Wayformer encoder, trained on 500k hours of internal data). Even that study is not stated to be the deployed model.

End-to-end and simulation:
- *EMMA* (2024): multimodal end-to-end driving model built on Gemini — [arXiv 2410.23262, from knowledge](https://arxiv.org/abs/2410.23262)
- *Waymax* (NeurIPS 2023 D&B): accelerated, data-driven simulator — [arXiv 2310.08710, from knowledge](https://arxiv.org/abs/2310.08710)
- *Waymo Open Sim Agents Challenge* paper (NeurIPS 2023 D&B) — [arXiv 2305.12032, from knowledge](https://arxiv.org/abs/2305.12032)
- The 2025 challenges offered Sim Agents "optionally using the Waymax simulator". [fetched] — [Waymo 2025 challenges blog](https://waymo.com/blog/2025/03/2025-waymo-open-dataset-challenges/)

Relation to production: the Gemini-trained Driving VLM of Dec 2025 is the production analogue of the EMMA research line. Waymax and Sim Agents feed the "Simulator" role of the Foundation Model.

**MTR (not Waymo)**
- MTR came from MPI Informatics and CUHK (Shi, Jiang, Dai, Schiele), not from Waymo. MTR-A won the 2022 WOD Motion Prediction challenge, using learnable motion query pairs, iterative refinement and an ensemble with NMS (independent result on a Waymo benchmark). — [MTR-A, arXiv 2209.10033](https://arxiv.org/abs/2209.10033); [MTR NeurIPS 2022, arXiv 2209.13508, from knowledge](https://arxiv.org/abs/2209.13508)

### Inferences
- Production likelihood, from highest to lowest:
  - Highest: the transformer, token-based joint motion models (MotionLM / Wayformer lineage), because they are the base of the 500k-hour scaling study, and the sensor-fusion plus Gemini-VLM split, because Waymo describes it officially.
  - Medium: SWFormer, RSN and DeepFusion-style lidar and fusion backbones, which fit the published direction but are unconfirmed.
  - Low, or historical: MultiPath and ChauffeurNet (superseded), EMMA (explicitly camera-only research, while Waymo insists on lidar and radar per the 10-lessons post), and open-vocabulary 3D segmentation (research, although its semantics feed into the VLM direction).
- Waymo's consolidation into "fewer foundation models" (Aug 2026) implies that the separate per-task networks in its 2019-2023 papers have largely been merged into shared encoders and decoders.

### Gaps
- No official Waymo statement maps any named paper (VectorNet, MultiPath++, Wayformer, MotionLM, SWFormer, RSN, 4D-Net) to deployed software. I found no reliable source that confirms deployment.
- Third-party "deep dive" pages (e.g. kvynlim.github.io) claim production details but are unverified and were not used.
- The 2024-2026 Waymo research list (waymo.com/research) was not fully crawled. There may be further 2025-2026 papers, for example on scene generation or new world models, that are not catalogued here.

## Q2. How did prediction move from rasterised CNNs to vectorised graphs to transformers to token-based "language of motion"?

### Takeaway
The sequence was:
1. Rasterised bird's-eye-view CNNs: ChauffeurNet 2018, MultiPath 2019.
2. Vectorised polyline graphs: VectorNet 2020, then TNT and DenseTNT 2020-21 goal-based decoders.
3. Sparse attention and transformer encoders: Scene Transformer 2021, MultiPath++ 2021, Wayformer 2022.
4. Generative joint models: MotionDiffuser 2023 (diffusion) and MotionLM 2023 (discrete motion tokens with autoregressive decoding, like an LLM).

The token-based framing allowed LLM-style scaling laws (2025) and an architecture in which a Gemini-based VLM sits beside the fusion encoder (2024-2026).

### Cited Findings
- Rasterised era. ChauffeurNet rendered the scene as BEV images for an imitation-learning CNN [arXiv 1812.03079, from knowledge](https://arxiv.org/abs/1812.03079). MultiPath used a raster CNN with a fixed set of trajectory anchors and per-anchor Gaussian regression [arXiv 1910.05449, from knowledge](https://arxiv.org/abs/1910.05449).
- Vectorised era. VectorNet encodes map elements and agent histories as polylines in a hierarchical graph network and argued this beats rendering [arXiv 2005.04259, from knowledge](https://arxiv.org/abs/2005.04259). TNT predicts endpoint targets and then completes the trajectories [arXiv 2008.08294](https://arxiv.org/abs/2008.08294). DenseTNT removes the anchors with dense goal probabilities and won the 2021 WOD motion challenge [arXiv 2106.14160](https://arxiv.org/abs/2106.14160).
- Attention and transformer era:
  - Scene Transformer predicts all agents jointly with one masked model [arXiv 2106.08417](https://arxiv.org/abs/2106.08417).
  - MultiPath++ moves from rasters to compact polyline and agent encodings with context gating and learned anchors [arXiv 2111.14973](https://arxiv.org/abs/2111.14973).
  - Wayformer compares early, late and hierarchical fusion and finds simple early fusion with factorised or latent attention efficient and strong [arXiv 2207.05844](https://arxiv.org/pdf/2207.05844).
  - The open challenge pushed the field too: MTR (query-based transformer) won in 2022 [arXiv 2209.10033](https://arxiv.org/abs/2209.10033).
- Scene-level and occupancy outputs. Occupancy Flow Fields [arXiv 2203.03875](https://arxiv.org/abs/2203.03875) and StopNet [arXiv 2206.00991](https://arxiv.org/abs/2206.00991) predict where things will be, not per-agent trajectories. The Occupancy and Flow challenge ran in 2022 (Motion track) and again in 2024 (listed under Perception) [fetched](https://waymo.com/open/challenges/).
- Generative and token era. MotionDiffuser (diffusion over joint futures) [arXiv 2306.03083](https://arxiv.org/abs/2306.03083). MotionLM treats multi-agent motion as discrete tokens decoded autoregressively, so interactions emerge in the joint rollout [arXiv 2309.16534](https://arxiv.org/abs/2309.16534).
- Scaling era. The 2025 scaling study adapts MotionLM with a Wayformer early-fusion encoder, models joint futures, and shows LLM-like power laws over 500k hours of data [arXiv 2506.08228](https://www.alphaxiv.org/abs/2506.08228); [blog, fetched](https://waymo.com/blog/2025/06/scaling-laws-in-autonomous-driving/).
- Sim agents. The same token-autoregressive idea took over the independent Sim Agents leaderboard:
  - 2023 winner: Multiverse Transformer, realism meta-metric 0.5091 [arXiv 2306.11868](https://arxiv.org/abs/2306.11868).
  - 2024 winner: BehaviorGPT, realism 0.7473, about 3M parameters [arXiv 2405.17372](https://arxiv.org/pdf/2405.17372v2).
  - Note: the realism metric was revised between years, so these scores are not directly comparable.
- Foundation-model era. The World Decoder of the Waymo Foundation Model now predicts the behaviour of other road users from shared embeddings that include the output of a Gemini-trained VLM [fetched](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving).

### Inferences
- Each step changed the representation more than the loss:
  - pixels to polylines removed rendering cost and quantisation;
  - graphs to attention handled variable sets of agents and map elements;
  - continuous mixtures to discrete tokens made joint, interactive sampling and LLM-style scaling natural.
- The final step merged prediction into a general world decoder.

### Gaps
- Whether production went through all these stages in this order (or, for example, skipped diffusion) is not documented publicly.

## Q3. How does Waymo produce training labels at scale?

### Takeaway
Labels come from four sources:
1. Human-annotated 3D and 2D boxes and segmentation (visible in the Open Dataset).
2. Offboard auto-labelling. Large models run in the data centre, see the whole sequence, past and future, and produce near-human-quality 3D boxes (Qi et al., CVPR 2021, arXiv 2103.05073). Related work covers pseudo-labelling and semi-supervised distillation.
3. Free self-supervision from logged futures, for prediction: the logged track is the label.
4. Since 2024-2026, foundation-model "teachers" and an AI "Critic" that score and label driving behaviour, plus "advanced auto-labelers" inside the data flywheel. Human rater preferences are used for evaluation (the RFS metric in WOD-E2E).

### Cited Findings
- *Offboard 3D Object Detection from Point Cloud Sequences* (Qi, Zhou, Najibi, Sun, Vo, Deng, Anguelov; CVPR 2021) is one of the three canonical citations Waymo lists for the Open Dataset [fetched](https://waymo.com/open/about/); [arXiv 2103.05073](https://arxiv.org/abs/2103.05073).
  - Method, from knowledge (not re-read this session): object-centric "3D Auto Labeling". A multi-frame detector and tracker run first, then per-object refinement uses the whole track, including future frames. Separate models handle static and dynamic objects.
  - The paper reports that the auto-labels approach the quality of human labels (a company claim within the paper).
- *Pseudo-labeling for Scalable 3D Object Detection* (Caine et al., 2021): a large teacher labels unlabeled logs to train small, efficient students — [arXiv 2103.02093, from knowledge](https://arxiv.org/abs/2103.02093)
- The data flywheel in Aug 2026: feedback from the Critic and riders finds data, "advanced auto-labelers" categorise it, models are retrained, and results are validated in simulation and under the safety framework [fetched](https://waymo.com/blog/2026/08/10ailessons/).
- Dec 2025: Critic teacher models "analyze driving behavior and generate high-quality signals", and student critics analyse logs at scale. Teacher models produce driving behaviour that is distilled into students. The post does not describe a human labelling pipeline [fetched](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving).
- Scale of human labels in the public perception dataset [fetched](https://waymo.com/open/about/):
  - 12.6M 3D boxes with track IDs over 1,200 segments;
  - 11.8M 2D boxes over 1,000 segments;
  - 100k images with 2D video panoptic segmentation (28 classes);
  - 3D semantic segmentation over 1,150 segments (23 classes);
  - key points (14 per object; 200k 2D and 10k 3D object frames).
- The motion dataset's 10.8M tracked 3D boxes over 103,354 scenarios [fetched](https://waymo.com/open/about/) come from Waymo's offboard perception system, not manual labelling, per the WOMD paper [arXiv 2104.10133](https://arxiv.org/abs/2104.10133). That provenance is from knowledge and was not re-read this session.
- Human preference labels: WOD-E2E gives a subset of segments rater-annotated trajectory preferences and introduces the Rater Feedback Score (RFS) for open-loop evaluation [arXiv 2510.26125](https://arxiv.org/abs/2510.26125v2).
- Other public label products [fetched](https://waymo.com/open/about/):
  - object assets (v2.0.0): 1.2M object frames of 31K instances;
  - camera-only detection evaluation segments, with the camera-friendly LET-3D-AP metric [arXiv 2206.07705, from knowledge](https://arxiv.org/abs/2206.07705).

### Inferences
- Prediction and planning supervision is almost free, because the label is the logged future. The costly labels are perception labels, which is why offboard models that "see the future" were the key scaling lever. The Foundation Model's teacher-to-student distillation generalises the same idea from boxes to whole driving behaviour.
- Large offboard models that look into the future also produced the motion dataset, so WOMD's "ground truth" is itself auto-labelled. Benchmarks on it carry any systematic perception bias.

### Gaps
- Waymo has not published the human-versus-auto label mix, labelling throughput, or costs.
- The quantitative quality comparison in 2103.05073 (auto-label AP versus human labelers) was not re-verified this session.

## Q4. What does the Open Dataset contain (sizes, sensors, versions to 2026) and what benchmarks exist?

### Takeaway
WOD (launched 2019) now has three parts:
- **Perception:** 2,030 segments of 20 s at 10 Hz (390k frames), 5 lidars and 5 cameras, latest versions v1.4.3 and v2.0.1 (Mar 2024).
- **Motion (WOMD):** 103,354 scenarios of 20 s, 574 hours, lidar for WOMD-LiDAR, 8-camera embeddings, maps from six cities, v1.3.1 (Oct 2025).
- **End-to-End Driving (WOD-E2E):** about 5,000 long-tail segments of 20 s with 8 cameras, routing and ego history (Mar 2025).

Challenges ran every year from 2020 to 2025. In 2026 there are no formal challenges, but the leaderboards remain active.

### Cited Findings
**Datasets** (all [fetched](https://waymo.com/open/about/) unless noted)
- **Perception dataset.** Last updated Mar 2024; versions v1.4.3 and v2.0.1, with object assets at v2.0.0. Canonical paper: *Scalability in Perception for Autonomous Driving: Waymo Open Dataset* [arXiv 1912.04838](https://arxiv.org/abs/1912.04838).
  - Size: 2,030 segments × 20 s at 10 Hz, about 390,000 frames.
  - Sensors: 1 mid-range lidar, 4 short-range lidars, 5 cameras (front and sides).
  - Labels: as listed under Q3, plus 80 segments of 20 s camera imagery for the camera-only detection challenge.
- **Motion dataset (WOMD).** Last updated Oct 2025, v1.3.1, in which `sdc_paths` was made public. Canonical paper [arXiv 2104.10133](https://arxiv.org/abs/2104.10133).
  - Size: 103,354 segments × 20 s at 10 Hz (over 20M frames), 574 hours, "selected for interesting interactions".
  - Sensors: 1 mid-range and 4 short-range lidars; 8 cameras with 360° coverage, released as image embeddings only.
  - Labels: 10.8M tracked objects in 3 classes.
  - Maps: 3D maps for San Francisco, Phoenix, Mountain View, Los Angeles, Detroit and Seattle.
  - Lidar was added as WOMD-LiDAR [arXiv 2304.03834, from knowledge](https://arxiv.org/abs/2304.03834). Language reasoning annotations were added by WOMD-Reasoning [arXiv 2407.04281, from knowledge](https://arxiv.org/abs/2407.04281).
- **End-to-end driving dataset (WOD-E2E).** Last updated Mar 2025.
  - Size and contents: 5,000 segments of 20 s across multiple cities; 8 cameras with 360° coverage; the past 4 s of trajectory at 4 Hz plus velocity and acceleration; future 5 s for training; text routing.
  - The 2025 challenge blog describes it as 5,000 new long-tail segments, with examples such as construction zones during marathons, pedestrians falling off scooters and freeway obstacles [fetched](https://waymo.com/blog/2025/03/2025-waymo-open-dataset-challenges/).
  - The paper reports 4,021 curated segments, about 12 hours, and the RFS metric, and appears at CVPR 2026 [arXiv 2510.26125](https://arxiv.org/abs/2510.26125v2); [CVPR 2026 poster](https://cvpr.thecvf.com/virtual/2026/poster/39612).
  - The challenge split is 2,037 train / 479 validation / a held-out test set; teams predict 5 s of BEV waypoints, ranked by RFS [search snippet](https://waymo.com/open/challenges/2025/e2e-driving/).
  - Discrepancies in the sources:
    - Segment count: 5,000 on the site and blog versus 4,021 in the paper and challenge page (the paper's count is probably after curation).
    - Rarity: the paper says these scenarios occur at under 0.03% frequency, the challenge blog says under 0.003%. This could not be resolved.
- **Reach (company claim).** Over 53,000 researchers since 2019, and cited or used as a benchmark in over 4,000 papers [fetched](https://waymo.com/blog/2025/03/2025-waymo-open-dataset-challenges/).

**Challenges by year** ([fetched](https://waymo.com/open/challenges/))
- **2020:** 3D Detection, 3D Tracking, 2D Detection, 2D Tracking, Domain Adaptation.
- **2021:** Real-time 3D and 2D Detection; Motion Prediction; Interaction Prediction.
  - Motion winner: DenseTNT [arXiv 2106.14160](https://arxiv.org/abs/2106.14160).
- **2022:** 3D Camera-Only Detection; 3D Semantic Segmentation; Motion Prediction; Occupancy and Flow Prediction.
  - Motion winner: MTR-A [arXiv 2209.10033](https://arxiv.org/abs/2209.10033).
- **2023:** 2D Video Panoptic Segmentation; Pose Estimation; Motion Prediction; Sim Agents.
  - Sim Agents winner: Multiverse Transformer (MVTA/MVTE), realism 0.5091 / 0.5168 [arXiv 2306.11868](https://arxiv.org/abs/2306.11868).
  - Sim Agents 2nd place: an MTR-based autoregressive entry, 0.4697 [arXiv 2306.15914](https://arxiv.org/pdf/2306.15914).
- **2024:** Occupancy and Flow; 3D Semantic Segmentation; Motion Prediction; Sim Agents.
  - Sim Agents winner: BehaviorGPT, realism 0.7473, minADE 1.4147, 3M parameters [arXiv 2405.17372](https://arxiv.org/pdf/2405.17372v2).
  - The 2024 Motion Prediction page warns that the leaderboard ranking "may not accurately reflect the final rankings" [search snippet](https://waymo.com/open/challenges/2024/motion-prediction/).
- **2025** (6th round, Mar 31 to May 22, 2025): Vision-based End-to-End Driving (first time); Scenario Generation; Sim Agents (optionally using Waymax); Interaction Prediction.
  - Prizes: $72k in total, $10k / $5k / $3k for 1st / 2nd / 3rd; results presented at the CVPR 2025 WAD workshop [fetched](https://waymo.com/blog/2025/03/2025-waymo-open-dataset-challenges/).
  - E2E 2nd place: HMVLM, a VLM used as the slow branch of a fast/slow design, RFS 7.7367 [arXiv 2506.05883](https://arxiv.org/abs/2506.05883).
- **2026:** "While we are not hosting formal Challenges in 2026, the Waymo Open Dataset leaderboards remain fully active." [fetched](https://waymo.com/open/challenges/)
- Waymo's own models were usually reported as baselines or "not eligible" entries rather than as winners. For example, MultiPath++ topped the 2021 leaderboard as a Waymo entry [arXiv 2111.14973, from knowledge](https://arxiv.org/abs/2111.14973). This framing is a company claim and comes from my knowledge.

### Inferences
- The benchmarks moved with Waymo's internal priorities:
  - 2020-21: detection and tracking;
  - 2022: camera-only and occupancy;
  - 2023-24: video panoptic segmentation, pose and generative sim agents;
  - 2025: vision end-to-end driving with human-preference metrics and scenario generation.
- Ending formal challenges in 2026, while Waymo consolidates into foundation models and the Foundation Model's internal data runs to 500k+ hours, suggests the public dataset is now mainly a community benchmark rather than a frontier signal.

### Gaps
- I could not access an official version changelog: the download page needs login, and the GitHub LOG.md was not fetched. Exact release dates of perception v1.0 to 1.4 and v2.0, and of motion v1.0 to 1.3, are therefore not given here.
- The following winners were not found in this session's sources and are left blank rather than guessed:
  - 2024 Motion Prediction;
  - 2023 Motion Prediction;
  - all 2025 tracks (E2E 1st place, Sim Agents, Scenario Generation, Interaction Prediction);
  - all perception-track winners for 2022-2024.
- I found no Waymo Open Dataset release dated 2026 on the about page. The latest update is motion v1.3.1 in Oct 2025.
