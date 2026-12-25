# Follow-up on planning cost

22 December 2026. Recorded after the direct and refinement native drives and before measuring the reduced planners. This diagnostic uses the same primary starts to make paired comparisons. It cannot change the primary decisions or establish an independent replication.

## Which alternatives are worth forecasting?

Run original Rank, direct, refinement and hybrid with eleven two-step command forecasts, holding the random streams and probe directions fixed. The original sampler keeps zero and its first five symmetric pairs. The alternatives keep nine probes, generate the same ten or twelve new suggestions as before and forecast only their first two suggestions. This tests a nested subset without making assumptions about which two will be good. It also avoids crediting speedups from changing how proposals are generated.

Run two wider versions of the original sampler that retain all the normal choices, followed by either 10 or 54 more symmetric pairs. Use the same new directions in both widths. These have 40 and 128 forecasts on average. Recompute the ranker over the complete menu in a single batch. Check the original 20-command implementation against the main experiment. This is a separate comparison with a different amount of work.

Use all 12 fits, eight starts each, eleven bodies, at 0 and 40 ms, with 250 decisions per visit. Record mean reward, early and late reward, failures and the number of predictions. Compare to the same full Rank drivers in [the main study](protocol.md). Include the 11-command baseline in every interpretation of the reduced methods.

## How long does it actually take?

Use the Round 10 timing harness and four physical layouts (rover, arm, quadcopter, wheel). Time the same set of twelve blocks twice, once during other experiments and once after those jobs have finished. Randomize method order within block. Include all nine main policies, the six controls above and an additional two-batch implementation which scores the original nine probes and then restores the full random menu in its original order. Exclude loading weights, WebSocket service and drawing. Include proposal generation, forecasting, choice, simulator step and the observation update. Also report the controller alone, excluding the physics engine. Pin one logical CPU and one BLAS thread.

Compare actual elapsed time with the 80 ms decision interval. Show the difference between the estimate after the first 50 decisions and all visits including the first 50. Timing includes allocating random directions that a reduced generator could skip in a specialized implementation. A two-stage planner may save forecasts without reducing CPU time.
