# Follow-up · Do the two training stages work together?

Recorded after the W pilot at 3,072 updates on seed 1200, before any follow-up training on the twelve independent fits or any comparisons on the 420000 series. The earlier studies remain unchanged. This is a separate family of tests motivated by development, with a possible deployment decision reserved for another independent evaluation.

W scored +0.24535 on the seven development bodies with the learned requests and +0.26024 when allowed to use every fresh packet. Its strong performance could reflect its earlier prediction training, its last practice stage, or one fortunate initialization. Its adaptive schedule also lost to an equal number of randomly timed calls.

## Paired study

Use 1240–1251 with exactly matched random world draws in each goal stage. Start from the Direct and longer Pretrained files in the [pretraining study](pretraining-design.md). Continue each for 3,072 updates with the Stream objective, using a batch of 80 generated lives per update, the W pilot settings. In this experiment there is no intermediate Single pass stage. Keep all weights trainable. Use the same price and timing interventions as in [confirmation](confirmation.md).

Take eight starts per block at 420000 + 8 × block through 420007 + 8 × block. Match physical wiring, body and 0/40 ms lag for all policies. Compare the native Rank controller with:

1. Direct training followed by online practice, full rate.
2. Physics first followed by online practice, full rate.
3. Physics first followed by online practice, learned requests.

Use the same primary seven-body metric, 20 s visits, equal weights, paired block intervals and win criteria. The planned tests are the three comparisons to Rank and the full-rate **physics minus direct** comparison, all in one Holm family. Show every crash count, both timings and the extra four bodies. Preserve the earlier deployment requirements. A better average at full rate does not establish that the schedule is learned well or that explicit forecasts determine action choice.

As diagnostics, run both schedules on both checkpoints. Replay each learned schedule at shuffled and evenly spaced times with exact call-count matching. Test the value of the second reading by replacing it with a stale packet. Measure retention, sensitivity to perturbations, short-horizon calibration and latency separately. The first fit is the live example.
