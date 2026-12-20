# Lifetime replay blocks · uniform versus gradient diversity

## Question

Does a bounded memory of measured experience help the existing learner acquire
new bodies and retain control on returning bodies? If it does, does selecting
lifetime replay blocks for diversity in their learning signals help more than
uniform reservoir sampling?

This is a development experiment with the existing 3,750-parameter GatedModel.
It does not add body labels, task boundaries, a new model component, or
simulator-derived data. All pretraining uses the existing single-switch
condition.

## Matched conditions

Use six initialization seeds, 260–265. Fit the existing single-switch model
with `memory_probe.fit_condition(init, "single")`. Each initialization is
then evaluated under four lifetime methods:

- **frozen:** no online parameter updates;
- **slow:** the existing slow learner, updating Adam on every real transition;
- **uniform:** the same slow update plus a memory replay block selected by
  uniform reservoir sampling;
- **diverse:** the same slow update plus a memory replay block selected by a
  transparent gradient-diversity rule.

Use the existing update rate, optimizer, action selection, exploration, bodies,
visits, and evaluation schedules. Compare methods within the same trained
initialization and test seed. Do not treat visits or transitions as independent
replications.

## Online update and block handling

Keep the original slow update exactly once on every actual transition. Its
16-row truncated-BPTT window and initial hidden state remain the learner's
actual state at the start of that window. Replay adds one 16-transition
sequence to that same loss batch, with the retained block's original measured
actions and changes and its original starting hidden state. Thus each replay
update batches the recent 16-row sequence with one retained measured 16-row
block; it does not replay a block as if it were recent or recompute its hidden
state after later weight changes. Both replay methods perform the same number
and shape of gradient evaluations and Adam steps. Both evaluate the
recent window on its own once more at a block boundary when replay is
active, to obtain an unmixed gradient signature. This extra pass never
changes the weights. Frozen and slow conditions
are retained as controls for update effects and for the value of replay.

Keep up to 16 non-overlapping lifetime blocks, each 16 transitions long. A
block is eligible only after it has matured outside the learner's 16-transition
recent window. A pending slot holds the just-completed block until it no longer
overlaps the recent window; pending experience is not also sampled as replay.
The reservoir and diverse conditions use the same eligibility timing and
capacity, though realized commands and therefore block contents may diverge
after their different replay updates. Both cache one compact signature
when each block is completed: the normalized flattened
GRU readout weight and bias gradient from that block's original loss. This
signature is computed once for both methods and never recomputed. It is not
used to change the learner's update.

For **uniform**, use standard reservoir admission over eligible blocks: fill
empty slots, then for the nth eligible block (one-based, n > 16) draw an
integer uniformly from `[0, n)` and replace that slot only when the draw is
below 16. The replacement probability is exactly 16/n. For **diverse**, when full, calculate
cosine similarities between the candidate signature and all retained
signatures. Identify the retained block with the greatest mean cosine similarity
to the other retained blocks (the most redundant block). Replace it only if
the candidate's mean cosine similarity to the remaining 15 signatures is lower
than that redundant block's mean similarity to those same 15 signatures.
Otherwise reject the candidate. Handle zero-norm signatures with cosine 0.
Use seeded tie-breaking. This is a deliberately small, interpretable
comparison inspired by gradient-based sample selection; it is **not** an
implementation or claim of exact reproduction of GSS.

## Evaluation

Use four paired return lives per initialization, seeds 33000–33023, following
the existing A → B → A → C → B → A route and paused-copy return control. Use
four paired arrival lives per initialization, seeds 33100–33123, with the
existing arm and delayed-arm progression. Keep opening random actions and all
command/exploration schedules matched across methods.

Report per-initialization results and paired outcomes for:

1. early return reward and actual-minus-paused-copy reward;
2. carried-minus-fresh early reward on new bodies, with arm and delayed-arm
   outcomes available separately;
3. whole visit reward, crashes, and prediction RMSE before and after each life;
4. replay block admissions, rejections, and updates so compute and exposure are
   auditable.

Primary comparisons are `uniform − slow`, `diverse − uniform`, and
`diverse − slow` for early return reward and carried-minus-fresh early arrival
reward. Frozen results show baseline control without lifetime weight changes.
An observed gain supports only this model, training family, replay budget, and
test schedule; it does not establish broad transfer or lifelong learning in
real robots.

## Research basis and limitations

Aljundi et al. formulate online replay-buffer selection as preserving diverse
parameter-gradient constraints and present a cheaper greedy approximation
([NeurIPS 2019 paper](https://proceedings.neurips.cc/paper_files/paper/e562cd9c0768d5464b64cf61da7fc6bb-Abstract.html),
[full paper](https://arxiv.org/abs/1903.08671)). This experiment borrows the
high-level idea that gradient diversity can guide memory selection, but uses a
simpler, explicitly defined block-level replacement rule. It does not claim
to implement GSS. The signatures may reflect loss scale or local dynamics
rather than useful experience; because signatures are cached at block
completion, they may also become stale as the learner changes. The equal
replay-batch design isolates memory selection at matched update count and
replay length, while the retained hidden state is necessarily the state
recorded when the block was observed.
