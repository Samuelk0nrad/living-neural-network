# 1.4 belief: measuring scripts

All scripts run from the repository root:

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.4-experiments/<script>.py ...
```

| script | what it measures |
|---|---|
| `track.py <spec> <life> <minutes> <seed>` | The belief against the truth in the tracker's lives (`blink`, `plug_sensor`, `lose_sensor`, `tracker`, `junk`). For camera, sonar and motion it compares what the inner brain is shown and what the body sent with where the target really is (and how fast the puck moves), in the brain's own scrambled coordinates: root mean square error, mean absolute error, the share of ticks the belief is closer ("wins"), separately while the target is hidden in `blink`. Also the valence, the valence while hidden, and the share of time at a wall. No learning core is needed: this is the number to steer by. |
| `inners.py` | Test brains to put inside the layer (`spec` = `belief+hand`, `none+hand`, `belief+wander`). `Hand` is the tracker's hand-written rule steering by what it is shown; it knows the life's scrambling, which a brain may never know, so it is a measuring tool only. `Wander` gives smooth random commands. `Hand` takes `noise=` (random error on its thrust). |
| `senses.py <spec> <life> <minutes> <seed>` | Any life: how often and how far the shown senses differ from the raw readings (in a precise body this should be almost never: the layer is then invisible), and in a rough life (`rough_drone`, `rough_arm`, `rough_cartpole`) how far shown and raw are from the clean reading they are a noisy copy of (`late`) and from the clean reading of this very tick (`now`, which also counts the two ticks of delay). |
| `cost.py [life] [minutes]` | Milliseconds per tick of a cheap brain (`noise`) alone and inside the layer. Run it on an idle machine. |
| `ablate.py [minutes] [seeds] [jobs] [variants...]` | Every ingredient switched off alone (`belief:<name>=False`), measured with `track.py` and `Hand` inside on `blink`, `plug_sensor` and `lose_sensor`; prints one table of means over the seeds. The table in the notes is `ablate.py 3 0,1 6`. |
| `combine.py <base> <extra> <out> [check-life ...]` | Puts the lives of one bench result file over those of another (same brain, seeds and full length are checked; every check-life must have identical per-seed numbers in both) and recomputes the scores with `lab.suite.properties`. `research/results/belief.json` is `belief-v5.json` with `blink`, `plug_sensor` and `lose_sensor` from `belief-v6-sonar.json` (see the notes for why). |
| `draft_belief.py` | The unfinished draft of the layer as it was when this branch was taken over (for comparison only; not loadable by the bench). |

`<spec>` for `track.py` and `senses.py` is a brain spec as the bench takes it (`belief`,
`"belief:fill=False"`, `"reflex:inner='belief'"`), or `outer+inner` with a test brain from
`inners.py` inside (`belief+hand`, `"belief:gap=False+hand"`, `none+hand` for the raw
readings).

The numbers in `../1.4-belief.md` that are marked "direct" come from `track.py` and
`senses.py` (one seed, 3-minute lives, with `Hand` inside unless said otherwise); the bench
numbers come from `uv run -m lab.bench` and are in `research/results/belief*.json`.
