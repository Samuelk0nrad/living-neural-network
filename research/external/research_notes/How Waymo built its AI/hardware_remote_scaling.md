# Waymo: hardware generations, onboard compute, remote assistance (fleet response), maps, and scaling (to Dec 2026)

Labels used below: **[Company]** = Waymo's own statement or filing. **[Independent]** = press or third-party reporting or analysis. **[Aggregator]** = a third-party tracker, lower reliability. Research date: 2026-12-19.

## 1. What are the exact sensor counts and specs per generation, and what changed and why?

### Takeaway
Waymo has moved from bought-in sensors (a roof-mounted Velodyne-class lidar on Prius/Lexus) to a fully in-house suite (2017 Pacifica), then to the 5th-gen Jaguar I-PACE suite (2020: roughly 29 cameras, 5 lidars, 6 radars, at "half the cost" of gen 4), then to the 6th gen (Zeekr-built "Ojai" and Hyundai Ioniq 5: 13 cameras, 4 lidars, 6 radars, plus external audio receivers, about 42% fewer sensors). Each step was driven by cost and manufacturability. The 6th gen also targets weather such as snow, road spray and ice. Exact unit costs have never been disclosed except the 2017 lidar figure.

### Cited Findings
**Gen 3 / Chrysler Pacifica (announced Jan 2017), the first fully in-house suite**
- [Company] Waymo announced that it designs its full sensor suite in-house (lidar, radar, vision) for the Pacifica minivan: [Waymo blog, Feb 2017](https://waymo.com/blog/2017/02/introducing-waymos-suite-of-custom/)
- [Independent] John Krafcik said a top-end lidar cost about $75,000 when the program started (2009) and in-house production cut that by about 90%. Reports put the new price at about $7,500, and one gives "<$8,000" for the short- and long-range lidar. Accounts differ on when the $75k price applied ("2009" vs "a few years ago"): [CleanTechnica, Jan 9 2017](https://cleantechnica.com/2017/01/09/waymo-google-shaved-90-off-lidar-sensor-cost-producing-house-75000-7500/); [TechCrunch, Jan 8 2017](https://techcrunch.com/2017/01/08/waymo-reveals-completely-homegrown-sensor-suite-for-pacifica-autonomous-test-car/?ncid=rss); [IEEE Spectrum](https://spectrum.ieee.org/cars-that-think/transportation/self-driving/waymo-shows-off-its-doityourself-robocar-hardware)
- [Independent] The FCA collaboration started in May 2016 with 100 Pacificas, adding long- and short-range units to the roof lidar: [TechCrunch, Jan 2017](https://techcrunch.com/2017/01/08/waymo-reveals-completely-homegrown-sensor-suite-for-pacifica-autonomous-test-car/?ncid=rss)
- [Independent] Intel supplied chips for the in-house Pacifica computer: [Fortune, Sep 18 2017](https://fortune.com/2017/09/18/intel-waymo-self-driving-minivans/)

**Laser Bear Honeycomb (perimeter lidar, 2019)**
- [Company] A perimeter lidar with a 95° vertical and 360° horizontal field of view, used around the bumpers. In 2019 Waymo offered to sell it to non-automotive partners: [Waymo blog, Aug 2019](https://waymo.com/blog/2019/08/bringing-3d-perimeter-lidar-to-partners.html); [Independent summary](https://9to5google.com/2020/03/04/waymo-5th-gen-sensors/)

**Gen 5 / Jaguar I-PACE (announced Mar 2020)**
- [Company] The suite has a 360° lidar with ">300 meter range", four perimeter lidars, long-range cameras that see pedestrians and stop signs ">500 meters away", perimeter and peripheral vision systems, and a redesigned imaging radar that can see a motorcyclist "hundreds of meters away". Waymo says it delivers more performance "at half the cost of our previous generation". No camera count is published on that page: [Waymo blog, Mar 2020](https://waymo.com/blog/2020/03/introducing-5th-generation-waymo-driver/); design notes in [Waymo blog](https://waymo.com/blog/2020/03/designing-5th-generation-waymo-driver/)
- [Independent] The long- and mid-range lidars were merged into one rooftop unit: [TechCrunch, Mar 6 2020](https://techcrunch.com/2020/03/06/inside-the-next-gen-tech-on-waymos-self-driving-jaguar-i-pace/amp/)
- [Independent] Press commonly gives gen 5 as 29 cameras and 5 lidars. The 6th gen's "42% fewer sensors" is calculated against that baseline: [Automotive World](https://www.automotiveworld.com/news/waymos-6th-gen-driver-goes-live-with-42-fewer-sensors/); [Engadget](https://www.engadget.com/transportation/evs/waymos-sixth-generation-autonomous-fleet-has-fewer-sensors-without-compromising-safety-175339320.html)

**Gen 6 / Zeekr "Ojai" and Hyundai Ioniq 5 (unveiled Aug 2024; driverless operations Feb 2026)**
- [Independent, from Waymo's Aug 2024 reveal] The suite has 13 cameras, 4 lidars, 6 radars and an array of external audio receivers (EARs): [Waymo blog, Aug 2024](https://waymo.com/blog/2024/08/meet-the-6th-generation-waymo-driver/); [9to5Google](https://9to5google.com/2024/08/19/waymo-6th-generation-hardware/); [Engadget](https://www.engadget.com/transportation/evs/waymos-sixth-generation-autonomous-fleet-has-fewer-sensors-without-compromising-safety-175339320.html)
- [Company] The 17-megapixel imager allows "less than half the cameras" of gen 5. Waymo claims better resolution, dynamic range, low-light performance and thermal stability, and "cost parity" with traditional automotive cameras: [Waymo blog, Feb 12 2026, "Ro on 6th gen"](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver)
- [Company] Gen 6 lidar uses custom chips and optics, with core components designed and built in California. Short-range lidars around the vehicle add depth to camera imagery. Illumination and processing were re-engineered for weather, reflective signs and freeway road spray: [same](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver)
- [Company] Imaging radar measures distance, velocity and size, and in-house algorithms improve rain and snow performance. ML models fuse the sensors. Several EARs sit around the central dome to detect sirens and rail crossings and their direction, placed to reduce wind noise: [same](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver)
- [Company] Integrated cleaning systems keep cameras clear of rain, grime and ice: [same](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver)
- [Company] Cost reductions come from the "streamlined configuration" and industry price declines in lidar and radar. No dollar figure is given. The Metro Phoenix factory is ramping toward "tens of thousands of units per year". The Driver is "reconfigurable" across OEM platforms: [same](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver)
- [Independent] The Register framed the Ojai as a China-made (Zeekr) van built for rain and snow. Lawmakers criticised the use of a Chinese EV: [The Register, Feb 12 2026](https://www.theregister.com/2026/02/12/waymo_6th_gen_autonomous_driving_system/); [Carscoops](https://www.carscoops.com/2026/02/lawmakers-hit-out-at-waymo-using-a-chinese-ev/)
- [Independent] NBC reported in 2024 that gen 6 aims at a roomier vehicle with "less-expensive tech": [NBC News](https://www.nbcnews.com/tech/innovation/waymo-developing-roomier-robotaxi-less-expensive-tech-rcna167186)

### Inferences
- The camera count fell from about 29 to 13 mainly because of the jump to 17 MP imagers. Higher resolution per camera replaces wide coverage from many low-resolution cameras. The lidar count fell from 5 to 4.
- The cost trend is a stated priority every generation ("half the cost" in gen 5, "cost parity" cameras in gen 6), but the BOM has never been disclosed.

### Gaps
- **Prius/Lexus era and Firefly**: I found no source in this session for their sensor specs. Firefly (the 2014–2017 two-seat "koala" prototype) is widely known but not verified here, so the report writer should not state specs for it without a source.
- An official gen-5 camera count from Waymo itself: the "29 cameras" figure comes from press.
- Dollar cost of the gen 5 or gen 6 sensor kit, or of a whole vehicle.
- Specs of the gen 5 cleaning system.

## 2. What onboard compute does Waymo use and how does it handle redundancy and failures?

### Takeaway
On the Pacifica (2017), Waymo built its own computers with Intel chips. By 2026 it runs a dual-redundant compute ("two independent engines") built around a custom 5nm Waymo ASIC that does over 1,000 TOPS of ML, alongside CPUs and GPUs from partners including AMD and NVIDIA. If one half faults, the other takes over. The broader safety design falls back to a minimal-risk condition, usually stopping, and humans never take over driving remotely.

### Cited Findings
- [Independent] Intel chips powered Waymo's in-house Pacifica computers: [Fortune, Sep 2017](https://fortune.com/2017/09/18/intel-waymo-self-driving-minivans/)
- [Company] Blog post of Aug 20 2026 by Satish Jeyachandran and Daniel Rosenband (compute lead). It describes a purpose-built **5nm ASIC** for raw lidar, radar and camera data, with accelerators for temporal denoising and a dedicated sensor-fusion inference engine. The ASICs deliver **"over 1,000 TOPS"**. Partners named are AMD, Micron, NVIDIA, Samsung, Sandisk, Socionext and TSMC. Raw compute has scaled **20x in eight years**. The system processes **13 cameras** in real time. Cooling ties into the vehicle's liquid cooling loop: [Waymo blog, "A look under our trunk"](https://waymo.com/blog/2026/08/look-under-our-trunk/); coverage at [Design News](https://www.designnews.com/automotive-engineering/waymo-unveils-custom-5nm-asic-to-power-real-time-autonomous-driving-with-1000-tops-performance), [CleanTechnica](https://cleantechnica.com/2026/08/20/waymo-a-look-under-our-trunk-whats-in-our-compute/)
- [Company] Redundancy: "designed like two independent engines… if one compute system experiences a fault, the other seamlessly takes over": [Waymo blog, Aug 2026](https://waymo.com/blog/2026/08/look-under-our-trunk/)
- [Company] The Feb 2026 gen-6 post says more processing is consolidated onto custom Waymo silicon: [Waymo blog, Feb 2026](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver)
- [Independent] A secondary onboard computer can bring the car to a safe stop. There is backup braking, and redundant steering with separate controllers and power: [Fox News / CyberGuy](https://cyberguy.com/future-tech/what-happens-if-the-waymo-computer-fails/)
- [Independent, citing 2018 DMV filings] The car seeks a "minimal risk condition", usually stopping on or beside the road, in heavy rain, snow, flooding, on detecting a system failure, or after a collision or airbag deployment: [IEEE Spectrum, May 2018](https://spectrum.ieee.org/cars-that-think/transportation/self-driving/waymo-filings-give-new-details-on-its-driverless-taxis)
- [Independent] One outlet headlined the 2026 compute as "NVIDIA-powered". Waymo's post lists NVIDIA only as one partner among several, not as the main chip: [Robotics & Automation News](https://roboticsandautomationnews.com/2026/08/21/waymo-reveals-nvidia-powered-compute-system-behind-its-robotaxis/104373/)

### Inferences
- Google TPUs are used for training in the data centre (outside scope). The onboard ML runs on Waymo's own ASIC, and I found nothing saying TPU silicon runs in the car.
- The headline that the compute is "NVIDIA-powered" goes beyond what Waymo's own post says.

### Gaps
- Power draw, chip count, and which vehicles use which compute generation.
- Gen 5 compute specs (Intel vs other parts after 2017).

## 3. How exactly does fleet response work, how often is it used, and what contradictions exist?

### Takeaway
The car starts each request itself. Agents answer questions such as "which lane do these cones close?" or propose a path, and the Waymo Driver can accept or reject the advice. Agents do not drive. As of Feb 2026, about 70 agents were on duty worldwide at any time (roughly 1 per 43 cars), split about half US and half Philippines, across 4 centres. The main contradictions: the Senate disclosure of Philippines staff, the Dec 20 2025 SF blackout (which showed the fleet's dependence on remote assistance when request volume surged), and Waymo's refusal to publish how often requests happen.

### Cited Findings
**Mechanism**
- [Company] The Driver contacts fleet response in ambiguous situations, mostly through questions and answers. Agents see live exterior camera feeds and a 3D view of what the car perceives, and can rewind. They can mark lane closures, request a lane, or in complex cases propose a path. The Driver stays in control and checks the input against its own perception. If stopping is safest, the car stops and Roadside Assistance may retrieve it manually. Waymo says "the vast majority of such situations are resolved, without assistance, by the Waymo Driver": [Waymo blog, May 21 2024, "Fleet response"](https://waymo.com/blog/2024/05/fleet-response)
- [Company] Post of Feb 17 2026 by Ryan McNamara (VP and Global Head of Operations): "Waymo's service does not rely on remote drivers." Remote assistance does not monitor cars continuously. It responds to requests from the car and gives advice the car can accept or reject. **Median one-way latency is about 150 ms for US centres and about 250 ms for centres abroad.** All agents hold driver's licences and pass driving-record checks, criminal background checks, drug tests, and colour-blindness and spatial tests. The Event Response Team (ERT) is **US-only** and handles collisions and first responders. **About 70 agents on duty worldwide at any time, ERT included**, for a fleet of about 3,000, doing over 4M miles and over 400k rides per week: [Waymo blog, "Advice, not control"](https://waymo.com/blog/shorts/advice-not-control-the-role-of-remote-assistance/)
- [Independent] The four centres are in Arizona, Michigan, and two cities in the Philippines. About half of on-duty agents are in the Philippines: [TechCrunch, Feb 22 2026](https://www.techcrunch.com/2026/02/22/techcrunch-mobility-waymo-makes-its-defense/); [HumanProgress (~1:43 ratio analysis)](https://humanprogress.org/waymo-reveals-key-stat-70-people-oversee-its-3000-vehicle-fleet/); [CleanTechnica](https://cleantechnica.com/2026/02/17/waymos-remote-operations-strategy-highlights-why-the-philippines-is-a-critical-hub/)
- [Independent, historical] In 2018 DMV filings, Waymo described "Fleet Response Specialists" who monitor vehicles through a virtual tool (70 trained, plus 23 rider support staff) and said "Neither Waymo's remote operators, nor its passengers, will be able to take control": [IEEE Spectrum, May 2018](https://spectrum.ieee.org/cars-that-think/transportation/self-driving/waymo-filings-give-new-details-on-its-driverless-taxis)

**Congressional testimony (2026)**
- [Independent] At the **Feb 4 2026 Senate Commerce Committee** hearing on AVs, Sen. Ed Markey asked Chief Safety Officer Mauricio Peña whether remote operators work outside the US. Peña confirmed some are in the Philippines. Markey called it "completely unacceptable". Rep. Buddy Carter asked USDOT to investigate. At the same hearing, Tesla's Lars Moravy acknowledged that Tesla uses similar remote assistance: [SFist, Feb 6 2026](https://sfist.com/2026/02/06/some-waymo-robotaxis-get-assistance-from-remote-workers-in-the-philippines-when-stuck); [Decrypt](https://decrypt.co/357128/waymos-self-driving-claims-reality-check-capitol-hill?amp=1&rand=52368); [Electrek, Feb 19 2026](https://electrek.co/2026/02/19/tesla-admits-needs-drivers-and-remote-operators-argues-better-than-waymo/); [AOL/Yahoo coverage](https://www.yahoo.com/news/articles/lawmakers-grill-major-autonomous-vehicle-011500093.html)
- [Company] Waymo sent a letter to Markey and published the "Advice, not control" post in response: [TechCrunch](https://www.techcrunch.com/2026/02/22/techcrunch-mobility-waymo-makes-its-defense/); [Waymo blog](https://waymo.com/blog/shorts/advice-not-control-the-role-of-remote-assistance/)

**CPUC filing on the SF blackout (R.25-08-013, filed about Jan 30 2026)**
- [Company, regulatory filing] During the PG&E outage on **Dec 20 2025**, 829 Waymos operated in the affected area between 12 and 11 PM. The car treats dark signals as four-way stops but "may request confirmation from Remote Assistance" in blackout conditions, and **waits until RA answers**. From about 5 PM, request volume "markedly exceed[ed] typical", so RA response times grew and some cars stayed stopped at dark intersections, adding to congestion. Waymo suspended service at about 5:55 PM. There were **1,593 "stoppage events"** (stops of 120 seconds or more that need outside help). Over 96% resolved with the car continuing autonomously and the rest by manual retrieval. First responders manually moved 2 cars. Fixes: alerts when dark-signal requests spike, and a system that marks blackout regions to cut RA requests. An Incident Response team of 24/7 incident managers is backed by over 100 subject-matter experts. Waymo also notes it "cannot be determined with certainty… that assistance provided by Remote Assistance during a stop was, in fact, necessary": [CPUC filing PDF](https://docs.cpuc.ca.gov/PublishedDocs/Efile/G000/M597/K305/597305739.PDF)
- [Company, same filing] Waymo had previously claimed confidentiality over stoppage data and disclosed these figures voluntarily "in this specific instance": [CPUC filing](https://docs.cpuc.ca.gov/PublishedDocs/Efile/G000/M597/K305/597305739.PDF)
- [Independent] Coverage of the outage called it a resourcing failure: RA could not keep up with the surge: [Electrek](https://electrek.co/?p=456273)
- [Independent] A March 2026 Austin shooting incident put further attention on remote operators: [Axios, Mar 4 2026](https://www.axios.com/2026/03/04/waymo-austin-shooting-av); first-responder and roadside assistance coverage: [TechCrunch, Mar 25 2026](https://techcrunch.com/2026/03/25/waymo-robotaxi-roadside-assistance-emergency-first-responders)

**Contradictions and tensions**
- "Does not rely on remote drivers" / "vast majority resolved without assistance" [Company] vs the Dec 2025 blackout, where cars were designed to wait for human confirmation and stalled when humans were saturated [Company, CPUC]. Both statements can be true, but the blackout shows remote assistance is a hard dependency for certain scenario classes.
- In 2018, "Fleet Response Specialists monitor all vehicles in real time" [IEEE Spectrum citing DMV filing]. In 2026, remote assistance "does not continuously monitor vehicles" [Waymo blog]. Waymo's description changed, or its wording did.
- The 1:43 agent-to-car ratio is third-party arithmetic. Seventy is a count of agents on duty at one time, not total headcount, and not an intervention rate.

### Inferences
- About 70 agents for about 3,000 cars means remote assistance requests must be rare per car-hour, or very short. Waymo has published neither the rate nor the duration.
- The roughly 100 ms latency gap between US and Philippine centres is consistent with an advice-only design: Waymo implies the overseas centres would be unsuitable for remote driving.

### Gaps
- **The "CPUC filing about remote moving"**: I could not find a CPUC filing saying remote agents can move a car at low speed. The filings I found describe confirmation and advice only. CPUC advice letter 0004 (Jan 28 2026) and its disposition letter (Aug 14 2026) were not read and may contain this: [AL 0004](https://www.cpuc.ca.gov/-/media/cpuc-website/divisions/consumer-protection-and-enforcement-division/documents/tlab/av-programs/tcp0038152a-waymo-al-0004.pdf), [disposition](https://www.cpuc.ca.gov/-/media/cpuc-website/divisions/consumer-protection-and-enforcement-division/documents/tlab/av-programs/waymo-al-4-disposition-letter-20260814.pdf)
- Requests per 1,000 miles, average resolution time, and total remote assistance headcount.
- Results of any USDOT investigation requested by Rep. Carter, and any follow-up hearings later in 2026.

## 4. What does Waymo say about how quickly it can enter a new city and what work is needed? (plus maps, cities, freeways, Uber, scale)

### Takeaway
Waymo still maps every city with human-driven sensor cars and refines its AI for "local nuances", but says those local nuances are "becoming fewer with every city" and credits a "generalized" Driver for faster expansion. Phoenix took years. In 2026, cities went from testing to public riders in about 12 months. The service grew from 1 to about 15 public US metros by late 2026, with testing in London and Tokyo. Rides grew from 50k/week (May 2024) to 500k/week (Mar 2026), with a target of 1M/week by end-2026. Freeways have been the weak spot: they were paused in May 2026 and halted by a California DMV order on Nov 17 2026.

### Cited Findings
**HD maps**
- [Company] Waymo maps a new city by manually driving sensor-equipped vehicles over every street to build 3D lidar maps, annotated with lane widths, bike lanes, reversible lanes and driveways. Most of the processing is automated, and updates go through the same pipeline: [Waymo blog, Sep 2020, "Waymo Driver Handbook: Mapping"](https://waymo.com/blog/2020/09/the-waymo-driver-handbook-mapping/)
- [Independent, 2018] The service is geofenced to mapped areas, routing will not plan outside the map, and cities are re-mapped with human drivers before driverless operations: [IEEE Spectrum](https://spectrum.ieee.org/cars-that-think/transportation/self-driving/waymo-filings-give-new-details-on-its-driverless-taxis)
- [Independent] The go-to-market pattern is manual driving and mapping first, then autonomous testing with specialists, then employee rides, then public riders: [TechCrunch, Nov 2025](https://techcrunch.com/2025/11/03/waymos-robotaxi-expansion-accelerates-with-3-new-cities); examples: [LA mapping 2019](https://techcrunch.com/2019/10/07/waymo-is-creating-3d-maps-of-los-angeles-to-better-understand-traffic-congestion), [NYC 2021](https://waymo.com/blog/2021/11/introducing-waymo-driver-to-new-york/)

**Generalisation vs per-city work**
- [Company, quoted secondhand] "As needed, we then refine the Waymo Driver's AI to navigate these local nuances -- which are becoming fewer with every city". Waymo attributes rapid expansion to the "generalized approach" of its system: [TechCrunch, Nov 2025](https://techcrunch.com/2025/11/03/waymos-robotaxi-expansion-accelerates-with-3-new-cities) (original Waymo post not verified)
- [Company] Gen 6 sensors are "reconfigurable" and the AI "generalized" across vehicle platforms: [Waymo blog, Feb 2026](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver)
- [Independent] Example timeline: San Diego, Las Vegas, Tampa and Denver went rider-only for employees on Jul 8 2026, and first public riders arrived about Sep 1 2026. Detroit started fully autonomous employee driving on Oct 6 2026: [Robotaxi Atlas, Aggregator](https://www.robotaxiatlas.com/operators/waymo/)

**Cities by year** (public rider access; [Robotaxi Atlas](https://www.robotaxiatlas.com/operators/waymo/) [Aggregator, internally inconsistent dates] unless noted)
- 2020: Phoenix, opened to the public Oct 8 2020.
- 2024: SF (waitlist dropped Jun 25 2024); LA (open to all Nov 12 2024).
- 2025: Austin (Mar 4, Uber app only); Atlanta (Jun 24, Uber app only). Testing began in DC (Mar 2025), Seattle, Minneapolis, New Orleans, Baltimore, Philadelphia, Pittsburgh and St. Louis. Minneapolis, New Orleans and Tampa were announced Nov 2025: [TechCrunch, Nov 20 2025](https://techcrunch.com/2025/11/20/waymo-enters-3-more-cities-minneapolis-new-orleans-and-tampa)
- 2026: Miami (invites Jan 22; open Apr 15); Dallas, Houston, San Antonio and Orlando (launched ~Feb 24, opened to all Apr–Oct); Nashville (Apr, via Lyft from Sep 9); Denver, San Diego, Tampa (first riders Sep 1); Las Vegas (Sep 14). TechCrunch put the count at 10 cities on Feb 24 2026: [TechCrunch](https://www.techcrunch.com/2026/02/24/waymo-robotaxis-are-now-operating-in-10-us-cities/). On Oct 27 2026 Waymo added about 250 sq mi across LA, Nashville, Orlando, San Diego and the Bay Area: [Electrek](https://electrek.co/2026/10/27/waymo-expansion-250-square-miles-five-cities/)
- International: London testing with specialists from Apr 14 2026, pending UK approval: [9to5Google, Apr 2026](https://9to5google.com/2026/04/22/waymo-new-cities-features/). Tokyo testing (public rides planned 2027). Toronto (2028) and Madrid (2027) announced Oct 2026: [Robotaxi Atlas](https://www.robotaxiatlas.com/operators/waymo/)
- NYC: permits expired Mar 31 2026 and testing stopped: [Robotaxi Atlas](https://www.robotaxiatlas.com/operators/waymo/)
- DC: planned for 2026 but not public as of the latest data: [Robotaxi Atlas](https://www.robotaxiatlas.com/operators/waymo/)

**Freeways, airports, snow and weather**
- Freeway rides began in SF, LA and Phoenix on Nov 12 2025, and in Miami on Apr 15 2026. They were suspended in all four markets on May 21 2026 over construction-zone behaviour (recall 26E035000, 3,871 vehicles, Jun 13 2026). Phoenix resumed on Jul 29 and Austin was added on Sep 24. A **California DMV order on Nov 17 2026 stopped driverless freeway rides in every market**, followed by two more recalls on Nov 19 (closed freeway lanes, and police directing traffic): [Robotaxi Atlas](https://www.robotaxiatlas.com/operators/waymo/)
- Airports: SJC (Nov 2025), SFO (Jan 29 2026, limited), SAT (Mar 31 2026), LAS (Oct 21 2026), plus Phoenix Sky Harbor. Waymo's CPUC filing says it is authorised at SFO, SJC and Santa Monica: [Robotaxi Atlas](https://www.robotaxiatlas.com/operators/waymo/); [CPUC filing](https://docs.cpuc.ca.gov/PublishedDocs/Efile/G000/M597/K305/597305739.PDF)
- Snow: gen 6 is designed for "extreme winter weather" [Company]: [Waymo blog](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver). Detroit (fully autonomous employee driving Oct 2026), Denver and Minneapolis are the winter test markets. Minneapolis was flagged for the harshest winters: [TechCrunch](https://techcrunch.com/2025/11/20/waymo-enters-3-more-cities-minneapolis-new-orleans-and-tampa)
- Water and flooding: recall 26E026000 (3,791 vehicles, May 2026) covered driving into standing water. San Antonio paused after a flood incident in April 2026 and restarted Sep 17. Atlanta paused May 20–27 2026: [Robotaxi Atlas](https://www.robotaxiatlas.com/operators/waymo/). School-bus recall (3,067 vehicles, Dec 2025), with an NHTSA query opened Nov 2026: [same](https://www.robotaxiatlas.com/operators/waymo/)

**Uber and Lyft partnerships**
- Waymo runs on the Uber app only in Austin (Mar 2025) and Atlanta (Jun 2025). The Phoenix Uber tie-up ended Jun 29 2026. Lyft started matching in Nashville from Sep 9 2026: [Robotaxi Atlas](https://www.robotaxiatlas.com/operators/waymo/)

**Rides per week and fleet size**
- 50k paid rides/week in May 2024 and 100k by Aug 2024: [TechCrunch, Aug 20 2024](https://techcrunch.com/2024/08/20/waymo-is-now-giving-100000-robotaxi-rides-week). About 200k in Feb 2025: [TechCrunch, Feb 27 2025](https://techcrunch.com/2025/02/27/waymo-has-doubled-its-weekly-robotaxi-rides-in-less-than-a-year/). Over 400k in Feb 2026 [Company]: [Waymo blog](https://waymo.com/blog/shorts/advice-not-control-the-role-of-remote-assistance/). 500k across 10 cities in Mar 2026: [TechCrunch, Mar 27 2026](https://techcrunch.com/2026/03/27/waymo-skyrocketing-ridership-in-one-chart/)
- Target: over 1M paid rides/week by end-2026 (co-CEO Tekedra Mawakana): [Bloomberg, Feb 11 2026](https://www.bloomberg.com/news/articles/2026-02-11/waymo-co-ceo-outlines-path-to-1-million-weekly-trips-in-2026)
- Fleet: about 3,000 vehicles in Feb 2026 [Company]: [Waymo blog](https://waymo.com/blog/shorts/advice-not-control-the-role-of-remote-assistance/). Recall counts rose from 3,067 (Dec 2025) to 3,791 (May 2026) to 3,871 (Jun 2026). Semafor reported about 4,000 vehicles, with plans for about 8,000 by end-2026 and about 20,000 by end-2027 (Waymo did not comment): [Robotaxi Atlas](https://www.robotaxiatlas.com/operators/waymo/); [Dealroom](https://dealroom.co/news/156473-waymo-hits-4-000-robotaxis-as-texas-fleet-jumps-49-on-new-zeekr-minivans/)
- Cumulative miles: nearly 200M fully autonomous miles (Feb 2026) and over 200M (Aug 2026) [Company]: [Feb blog](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver); [Aug blog](https://waymo.com/blog/2026/08/look-under-our-trunk/)

### Inferences
- The time from start of testing to public riders shrank from about 4 years (Phoenix public testing 2017 to public 2020) to about 12 months in the 2026 cohort (Miami tested 2025 and opened Apr 2026; Denver, San Diego and Tampa tested 2025 and had riders Sep 2026). This supports Waymo's claim that the Driver generalises better. Per-city HD mapping and validation remain, though.
- Recall counts are a decent fleet-size proxy: about 3,900 by mid-2026.
- Freeways are the clearest counterexample to smooth generalisation: repeated construction-zone failures led to a nationwide stop in Nov 2026.

### Gaps
- No primary Waymo statement found on how long a new city takes in months, or on the share of per-city engineering. The "fewer local nuances" quote is secondhand.
- How dependent the 2026 Driver is on HD maps versus online perception: no technical source found this session.
- Whether Waymo hit 1M rides/week by Dec 2026: not found.
- Exact year-by-year rides and fleet for 2020–2023: not gathered.
- City dates come mostly from an aggregator (Robotaxi Atlas) whose own sections conflict. Check them against Waymo press releases.
