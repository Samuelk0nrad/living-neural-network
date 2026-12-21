# Is there a useful longer-term signal in one 80 ms command?

21 December 2026. A diagnostic before trying a new training loss.
The [earlier audit](decision-horizon.md) measured two forced 100 ms
commands and controlled continuations. The [training follow-up](delayed-effect.md)
using common command sequences did poorly. The live controller now
executes only one 80 ms command before replanning. Does the difference
between first actions still matter if each branch tries to recover?

## Choose once and score separately

Use the default fit 460, ordinary timing and all sixteen [file selection
starts](file-choice.md) on the seven main bodies and four families of
generated worlds with center feedback. Reproduce the original scores.
Collect eight snapshots before commands 19, 50, 81, 112, 143, 174, 205
and 236 of every visit. Finish the visit before any alternative is
tried. The menu contains the same 19 or 21 commands as in the live test.

Each first command has a fresh copy of the body, observations, rewards
and random state. Force the command **once**. From the second decision
each branch receives only its own observations and reward and can
choose a new command. Reuse the same future options for every branch.
Keep the weights frozen and the ordinary eight-row estimate throughout.

Select four actions from the recorded state.

1. The original controller's choice.
2. The command with the best measured 160 ms return if repeated twice.
3. The best first command over 12 decisions (0.96 seconds) with fit
   460 replanning from decision two on the original sequence of menus.
4. The same over 15 decisions (1.20 seconds).

Break ties within 1e-12 in favor of the original action, then the
earliest tied menu entry. The original action followed by replanning
on the original menus must reproduce every reward exactly.

## Test what survives different subsequent choices

Score the selected first actions on two additional continuations.
One gives 460 independent future proposal menus. The other gives fit
341 those same independent menus and the same recorded prefix. Both
controllers replan after just one command. The first reward must be
identical for each command across all continuations.

The main outcome is mean reward over 15 decisions versus the original
choice and versus the perfect short choice on each new continuation.
Also report the 12-decision comparison and changes in crashes and
falls. Average over all sampled states. Separately show states outside
any reset countdown on the three bodies with failures. Those groupings
are only for reporting. For the generated data report individual
families as well as their equal mean. Repeated states in a visit share
history. No formal independent sample claim follows from these counts.

Treat longer replanned branches as a promising training target only
if the 15-decision choice beats **both** alternatives on generated
worlds and on the seven-body mean under **both** new continuations.
Inspect flight and balance separately. No oracle has access to a
physical device and no simulator copies enter the model or the viewer.
Even a positive result only demonstrates that there is information
in the simulator that might be useful to learn. No checkpoint is
selected, changed or promoted here.
