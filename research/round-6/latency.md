# What happens when motors respond late?

**The 80 ms controller trained with varying delays improved average
reward both with and without a delay. We kept the 100 ms planner as
the default.** The new controller crashed the planar drone three more
times in ordinary conditions. This missed a [rule we set before
training](latency-protocol.md) at `68053b0`. Performance also fell on
the crane, one of two separate tests.

[Compare all nine bodies](http://127.0.0.1:8770/dashboard.html#overview?set=latency)
or [watch the first rover trial with the delay appearing halfway through](http://127.0.0.1:8770/live.html?body=rover&model=variable&reference=original440&seed=54000&delay=60&onset=10&stop=1).
The viewer runs the first training seed and the first visit. The
[measurement tables](latency-results.md) include all 12 training runs,
eight starts per body per run, the control comparisons and failures.

## What changed in training?

We changed one aspect of [generated physics](latency-training.md).
On half the episodes a motor kept its previous command for two extra
20 ms ticks. On the other half it responded immediately. When the
simulator forked to compare two commands, both copies inherited the
same pending input. The model received no signal giving the delay.

This uses 4,058 weights, 8,192 updates, immediate planning and the
same two-step loss. At 80 ms per step, two steps cover 160 ms. We
compare 250 decisions against 200 in the [100 ms reference](planning.md),
with 5,000 candidate commands in both cases. The faster controller
gets more feedback and does more planning calls. Both use a fixed
eight-observation window, which spans less time at 80 ms.

## What held up?

Each row compares the two controllers on the same seven bodies.
Higher mean reward is better. The 95% intervals resample complete
training runs. The 60 ms conditions were reserved until this test.

| Motor delay | Variable | Original | Change | 95% interval | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | +0.0474 | −0.0059 | +0.0533 | +0.0320 to +0.0747 | 11/12 |
| 40 ms | −0.1178 | −0.2290 | +0.1111 | +0.0936 to +0.1292 | 12/12 |
| 60 ms | −0.2410 | −0.3191 | +0.0780 | +0.0657 to +0.0896 | 12/12 |
| 60 ms from 10 s, late score | −0.1631 | −0.2210 | +0.0578 | +0.0417 to +0.0757 | 12/12 |

Ordinary reward improved in 445 of 672 paired visits. The largest
gain came on the cart, where falls dropped from 1,113 to 962. The
cart also beat zero motor commands on 53 of 96 visits with a mean
advantage of 0.0759. The quadcopter lost to zero **all 96 times**.
On the planar drone, there were 1,206 crashes against 1,203. On the
quad the totals were 974 and 979. Each crash restarts that episode's
physics and a trial can contain many crashes.

The tray and crane stay outside the seven-body average. The ordinary
tray change was +0.0204 with an interval spanning zero. The crane
change was −0.1061, with a 95% interval of −0.1768 to −0.0393.
The crane regressed in nine of 12 fits. Even without crossing our
ten-fit rule that loss warrants investigation.

## Did it learn to notice the change?

The higher score after a delay appears could come from a general
advantage that was already present. To test that, subtract each
controller's last ten seconds in an otherwise identical unchanged
trial. Both suffered. Variable training lost 0.2362 and the original
lost 0.2510. The difference of +0.0149 favored variable training in
only six of 12 fits, with a 95% interval of −0.0116 to +0.0400.
**We have no clear evidence of faster adaptation to the surprise.**

The cost of reversing motor signs over the last ten seconds also
changed little. Correct feedback on the ring goal improved performance
by 0.7234 over giving the wrong feedback. That benefit exceeded the
original by 0.1126, with a positive difference in all 12 fits.

## Does variation itself explain the improvement?

Training with some delay clearly helped the 80 ms model. At 40 ms
it gained 0.1469 over the clean 80 ms network in all 12 fits.
But training at a fixed 20 ms, the same mean training delay,
worked just as well across the two main conditions. The difference
for varying the delay was −0.0015, with a 95% interval of −0.0129
to +0.0094. Fixed 20 ms even led at an unseen 60 ms.
The 100 ms model trained entirely with 40 ms delay did best at
40 ms, at a cost in ordinary conditions.

These experiments test simulation only. They do not measure sensor
delay, jitter, real motor response or transfer to hardware. They also
leave open why the forecast still favors destabilizing commands on
the drones. The next comparison changes either the range of candidate
commands or the influence of recent feedback, holding the weights
fixed.

[Training and evaluation](../../lab/continual/latency_check.py) ·
[Analysis](../../lab/continual/latency_results.py) ·
[All measurements](./data/latency-check.json) ·
[Reproduce](reproduce.md)
