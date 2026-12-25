# Does forcing every reading hide a benefit at larger width?

Recorded on 24 December after seeing the original [scaling comparison](capacity-design.md) for all eight fits and the combined wider and longer condition for fits 1244–1247. No visit in this follow-up had run. Across those first four combined fits the wide network did worse with real 40 ms readings than when acting once every 80 ms in the [follow-through test](followthrough-design.md). The smaller, equally long-trained model showed the opposite pattern. This is a follow-up on existing weights. It leaves all original measurements and qualification criteria intact.

## Which assumption are we testing?

The [online training loop](../../lab/continual/loop/online.py) samples a request from the recurrent cell at each 80 ms interval. If granted, it can revise its command at 40 ms. During training, the chance of a fresh packet then is 80% and the quoted computation price varies. The main scaling study forces all revisions with fresh evidence. Here the network can use the clock it learned. As in the original deployment study, all requested readings arrive and the price input is 0.25. We are testing the decision to request a reading. We do not recreate every feature of the training distribution.

## Compare the same trained weights

Use all eight paired fits 1240–1247 of Original, Longer, Wider and Wider + longer. Use the same eight new starts per block beginning at 1170000 + 8 × block, all eleven bodies and both motor delays. Each visit contains 250 intervals of 80 ms. Every first command is sent immediately. The primary outcome is raw physical reward on the first seven bodies, averaging starts and delays equally within each training block. Report four additional bodies separately.

* **Requested** uses the learned probability and original random stream for that life.
* **Traded** reuses the [three exchanges](allocation-design.md) of requests across eight lives with matching body and delay. Each exchange keeps the exact number of calls in every life and at every time. Report how many opportunities actually differ. This is an offline intervention on a recorded schedule. It cannot run as a policy by itself.
* **Always** forces a fresh reading and a second call at every midpoint.
* **Once** holds the first command for 80 ms. This schedule and Always change the budget.

The controller receives the same price and motor noise in each condition. No weighting change, online optimization or action selector is involved. Changing the schedule also changes future observations. A benefit over Traded can reflect how the controller acquires information as well as how it processes that information. This experiment cannot demonstrate private reasoning.

## Four paired comparisons

1. Does Wider + longer improve with Requested over Always?
2. Does Wider + longer improve with Requested over Traded?
3. Does Wider + longer beat Longer with both using Requested?
4. Is the width difference more favorable with Requested than Always at the long training duration? Difference the two width effects within each fit.

Use the same [paired bootstrap, sign test and Holm adjustment](capacity-design.md) as the scaling follow-up, with these four comparisons as a separate family. A positive interaction can coexist with a worse absolute score. No checkpoint is selected by this analysis. The post hoc choice of question limits generalization even with new starts.

[Results](cadence.md) · [Code](../../lab/continual/loop/cadence.py) · [Reproduction](reproduce.md)

## Follow-up description of episode length

After six paired fits an independent check found that requests could change after the training horizon. We describe every consecutive 32-interval bin, including the last 26 intervals. We also show the archived early and late rewards under Requested and Always. Early is an approximation to the first five seconds. The final 40 ms of that window uses its containing interval's 80 ms mean. The last ten seconds align exactly. Each traded failure count in the evidence file is an average over three complete schedules and can be fractional. These descriptive checks add no new primary tests. Time, accumulated experience and the physical states visited all change together.
