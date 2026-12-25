# How much does the original sampler leave out?

[Round 11](README.md) · [Study design](protocol.md) · [Reproduce](reproduce.md)

**The model captured 9.1% of the improvement available from adding 108 commands** on the seven main bodies. The best available reward rose by +0.008310 with a paired 95% interval of [+0.006434, +0.011203]. The reward of the command actually chosen changed by +0.000755 with interval [−0.000587, +0.002005].

On each identical physical state we extended the normal 19 or 21 commands with 10 additional symmetric pairs and then 44 more pairs. The model rescored each complete menu. All three selections were committed before any outcomes were measured. We then held each command twice for 160 ms in isolated copies.

## Changes from the original menu

Gap is the original difference between the best command found and the one selected. Best and picked show changes after adding 20 or 108 commands. Wins count blocks improving the actual choice at the largest budget.

| Bodies | States | Gap | +20 best | +20 picked | +108 best | +108 picked | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main seven | 1,344 | 0.025516 | +0.003827 | +0.000294 | +0.008310 | +0.000755 | 8/12 |
| Transfer four | 768 | 0.006473 | +0.000899 | +0.000186 | +0.001904 | +0.000221 | 8/12 |
| Telescoping arm | 192 | 0.017323 | +0.004069 | +0.002764 | +0.007753 | +0.004500 | 11/12 |
| Reaching arm | 192 | 0.083807 | +0.008336 | −0.005049 | +0.019431 | −0.004176 | 4/12 |
| Drone | 192 | 0.006415 | +0.001704 | −0.000137 | +0.004975 | −0.000219 | 7/12 |
| Cart and pole | 192 | 0.021507 | +0.001655 | +0.001105 | +0.004750 | +0.000915 | 4/12 |
| Tracker | 192 | 0.027994 | +0.008260 | +0.003065 | +0.016146 | +0.005105 | 9/12 |
| Quadcopter | 192 | 0.001382 | +0.000014 | −0.000000 | +0.000035 | +0.000003 | 8/12 |
| Rover | 192 | 0.020181 | +0.002751 | +0.000310 | +0.005083 | −0.000843 | 7/12 |
| Tilting tray | 192 | 0.003009 | +0.000311 | −0.000030 | +0.000709 | −0.000050 | 5/12 |
| Overhead crane | 192 | 0.000598 | +0.000054 | +0.000003 | +0.000107 | +0.000000 | 4/12 |
| Connected tanks | 192 | 0.011957 | +0.002139 | +0.000904 | +0.004940 | +0.001069 | 10/12 |
| Wheel | 192 | 0.010327 | +0.001094 | −0.000132 | +0.001860 | −0.000136 | 5/12 |

The larger search found a strictly better candidate on 66.7% of main states (threshold 1e−10). The reaching arm illustrates the problem. Rank could choose from substantially better options yet selected worse commands on average. Sampling and ranking both warrant separate tests.

## Scope

This diagnostic uses the older fits 1000–1011, one fresh start per fit (200000–200011), both motor delays and eight checkpoints. The intervals resample paired blocks. The selected reward is a two-command measurement on a common trajectory. It cannot measure later course corrections. The best measured option is restricted to this finite search.

[Full measurements](data/headroom.npz) · [Fixed-state test](decisions.md) · [Autonomous budget test](budgets.md)
