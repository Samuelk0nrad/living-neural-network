// The offline notebook embeds this module as a standalone data URL.
const topics = {
  control: "Control",
  coverage: "Flight and transfer",
  train: "Training",
  scale: "Scaling",
  lifetimes: "Lifetimes",
  retention: "Keeping skills",
  goals: "Changing goals",
  transfer: "New physics",
  decisions: "Decisions",
  time: "Timing",
  estimates: "Self-estimation",
  actions: "Action effects",
  plans: "Planning",
};
const policy = { physics: "Physics + practice", direct: "Direct + practice", adaptive: "Physics + requests" };
const names = { polar: "Telescoping arm", tray: "Ball on tray", rover: "Rover" };

function frame(curves, index) {
  const signed = (x) => (x > 0 ? "+" : "") + x.toFixed(3);
  const [a, b] = curves;
  const time = (index * 0.2).toFixed(1) + "–" + ((index + 1) * 0.2).toFixed(1) + " s";
  return { left: index + 0.5 + "%", time, current: signed(a[index]), old: signed(b[index]) };
}

export function moveLoopMarker(control) {
  const parent = control.closest(".loop-trace");
  const point = frame(JSON.parse(control.dataset.curves), Number(control.value));
  parent.querySelector(".loop-marker").style.left = point.left;
  for (const key of ["time", "current", "old"])
    parent.querySelector("[data-sample=" + key + "]").textContent = point[key];
  control.setAttribute("aria-valuetext", point.time);
}

function traceFigure(curves) {
  const point = frame(curves, 60);
  const line = (values) => values.map((y, i) => i + 0.5 + "," + (100 - 96 * y).toFixed(3)).join(" ");
  return `<div class="loop-trace">
    <div class="loop-readings">
      <strong data-sample="time">${point.time}</strong>
      <span>True feedback <b data-sample="current">${point.current}</b></span>
      <span>Old feedback <b data-sample="old">${point.old}</b></span>
    </div>
    <div class="loop-plot">
      <div class="loop-scale" aria-hidden="true"><span>+1</span><span>0</span><span>−1</span></div>
      <svg viewBox="0 0 100 200" preserveAspectRatio="none" role="img" aria-label="Reward with truthful and old feedback. The goal changes at ten seconds.">
        <rect x="50" y="0" width="50" height="200" fill="var(--green-soft)"/>
        <path d="M0 100H100 M50 0V200" stroke="var(--muted)" stroke-opacity="0.5" vector-effect="non-scaling-stroke"/>
        <polyline points="${line(curves[0])}" stroke="var(--green)" stroke-width="2.6" fill="none" vector-effect="non-scaling-stroke"/>
        <polyline points="${line(curves[1])}" stroke="var(--amber)" stroke-dasharray="5 4" stroke-width="2" fill="none" vector-effect="non-scaling-stroke"/>
      </svg>
      <span class="loop-marker" style="left:${point.left}"></span>
    </div>
    <div class="loop-axis"><span>0 s</span><span>10 s · goal flips</span><span>20 s</span></div>
    <input id="loop-clock" type="range" min="0" max="99" step="1" value="60" aria-label="Inspect the two reward traces" aria-valuetext="${point.time}" data-curves="${JSON.stringify(curves)}"/>
 </div>`;
}

export function loopPage(study, filters, picker, ui) {
  const {
    bars,
    bodies,
    count,
    delta,
    esc,
    figureHead,
    footnote,
    link,
    liveLink,
    num,
    openData,
    researchTrials,
    section,
    select,
    stats,
    table,
    tabs,
    valid,
  } = ui;
  const requires = {
    coverage: "coverage",
    goals: "utility",
    scale: "capacity",
    lifetimes: "lifetime",
    retention: "warmup",
    actions: "nudges",
    decisions: "consequences",
    transfer: "external",
  };
  const available = Object.fromEntries(Object.entries(topics).filter(([k]) => !requires[k] || study[requires[k]]));
  const topic = valid(filters.topic, Object.keys(available), "control");
  const key = valid(filters.first, Object.keys(policy), "physics");
  const post = study.post;
  const row = post.records[key];
  const rank = post.records.rank;
  const t = post.tests[key];
  const checks = post.guards[key];
  const name = (b) => names[b] ?? bodies[b] ?? b;
  const percent = (v) => num(v * 100, 1, false) + "%";
  const band = (t) => num(t.low, 4) + " to " + num(t.high, 4);
  const watch = (id, label, options = {}) => liveLink({ model: id, ...researchTrials[id], ...options, stop: 1 }, label);
  const note = (file, title) => link("notes?file=round-12/" + file + ".md", title);
  const feature = (content, aside) =>
    `<div class="feature trust-results loop-feature"><article class="panel">${content}</article><aside class="panel trust-outcome">${aside}</aside></div>`;
  const group = (title, body) => `<section class="panel loop-panel">${figureHead(title)}${body}</section>`;
  const caption = (text) => `<p class="dek">${text}</p>`;
  const levels = (choices, records) =>
    bars(
      Object.entries(choices).map(([k, title]) => ({ title, value: records[k].mean })),
      { label: "Mean simulator reward" },
    );
  const differences = (labels, tests, fits = study.fits) =>
    table(
      ["Comparison", "Change", "95% interval", "Runs up", "Adjusted p"],
      Object.entries(labels).map(([id, title]) => {
        const v = tests[id];
        return [esc(title), delta(v.gain), band(v), v.positive + " / " + fits, num(v.adjusted, 5, false)];
      }),
      "Paired results by independent training run",
    );
  const title = section(
    "One network, from sensing to action",
    "The same weights read the sensors, remember earlier events and send a continuous motor command. The simulator keeps moving between readings.",
  );
  const tools = `<div class="toolbar research-tools loop-tools">${picker}${topic === "control" ? select("first", "Policy", policy, key) : ""}${openData("Save Round 12")}</div>
    <div class="loop-topics">${tabs("Round 12 results", "topic", available, topic)}</div>`;
  const guide = `<nav class="more-notes loop-guide" aria-label="Round 12 notebook">${study.decision ? link("model?memory=loop", "Step through one decision") : ""}${note("README", "Summary")}${note("objective", "What gets rewarded?")}${note("architecture", "Inside the network")}${note("results", "Every training run")}${note("research", "Papers")}${note("review", "Independent review")}${note("reproduce", "Reproduce")}</nav>`;

  function latestTrial() {
    const d = study.frequency;
    if (!d) return "";
    const model = d.installed.long_changing;
    const rank = d.installed.rank;
    return group(
      "Try Long Changing in 3D",
      caption(
        "We kept one set of weights and trained with hidden goal changes in 60% of the final practice lives. The exact viewer file " +
        (d.fixedPass ? "passed" : "missed") +
        " the checks against Rank and Fit 460 on 96 separate starts. Across twelve training runs, the method " +
        (d.acrossRuns ? "passed" : "missed") +
        " the checks against Rank. Fit 460 remains the default."
      ) +
      table(["Viewer file", "Seven bodies", "After goal reversal"], [
        ["Long Changing", num(model.ordinary, 4), num(model.reversal, 4)],
        ["Rank", num(rank.ordinary, 4), num(rank.reversal, 4)],
      ], "Long Changing and Rank on the same starts") +
      '<div class="more-notes">' +
      watch("r12-long-changing", "Drive the rover") +
      liveLink({body:"hidden-slide",model:"r12-long-changing",reference:"previous",seed:1120000,stop:1},"Watch the goal change") +
      link("research?group=loop&topic=scale&goalPractice=frequency", "Training runs and transfer") +
      note("frequency-fixed", "All 21 checks") +
      "</div>",
    );
  }

  function installed() {
    if (!study.installed) return "";
    const { records, both, decisions } = study.installed;
    const labels = {
      fit460: "Fit 460",
      rank: "Rank",
      physics: "Physics + practice",
      parent: "Goal study parent",
      visible: "Visible",
      fixed: "Fixed",
      changing: "Changing",
      mixed: "Mixed",
    };
    const issues = new Set();
    for (const v of Object.values(decisions)) {
      for (const id of v.losses) issues.add(id === "reversal" ? "hidden goal reversal" : name(id));
      for (const id of v.increased) issues.add("failures on " + name(id));
    }
    return group(
      "How well do the actual viewer files work?",
      caption(
        "These are the fixed weights you can try in Live 3D. We use 96 new starts for each file. The earlier charts compare independently trained networks.",
      ) +
        table(
          ["Live file", "0 ms", "40 ms", "All seven", "Extra bodies", "Goal reversed", "Both references"],
          Object.entries(labels).map(([k, title]) => {
            const v = records[k];
            return [
              title,
              ...[...v.margins, v.mean, v.transfer, v.reversal].map((x) => num(x, 4)),
              k in both ? (both[k] ? "Passed" : "Missed") : "Reference",
            ];
          }),
          "Fixed files on fresh simulator starts",
        ) +
        footnote(
          "A pass requires higher reward and the protected checks against both Fit 460 and Rank. " +
            (issues.size ? "Across files the checks flagged " + [...issues].map(esc).join(", ") + ". " : "") +
            "The default stays Fit 460.",
        ) +
        '<div class="more-notes">' +
        note("installed", "See each comparison") +
        note("installed-design", "How the files are tested") +
        "</div>",
    );
  }

  function endurance() {
    if (!study.endurance) return "";
    const { scores, tests, visits } = study.endurance;
    const labels = {
      fit460: "Fit 460",
      rank: "Rank",
      physics: "Joint",
      mixed: "Mixed",
      long: "Long",
      long_mixed: "Long Mixed",
      long_changing: "Long Changing",
    };
    const choices = Object.fromEntries(Object.keys(scores.rank.failures).map((b) => [b, name(b)]));
    const body = valid(filters.falls, Object.keys(choices), "cartpole");
    const rows = Object.entries(labels).map(([k, title]) => {
      const { rounds, late, failures } = scores[k];
      const f = failures[body];
      return [
        title,
        num(rounds[0], 4),
        num(late, 4),
        num(f.seconds, 2, false) + " s",
        percent(f.free[2]),
        count(f.later),
      ];
    });
    const test = tests.rank;
    return group(
      "What happens if I leave it running?",
      caption(
        `We kept the same body and controller across eight rounds. Each of seven saved files ran ${count(visits / Object.keys(scores).length)} visits. Long Changing scored ${delta(test.gain)} relative to Rank over seconds 80–160. The difference was positive in ${test.positive} of 12 groups of starts.`,
      ) +
        '<div class="toolbar">' +
        select("falls", "Failure counts for", choices, body) +
        "</div>" +
        table(
          ["Fixed file", "First 20 s", "80–160 s", "First failure", "Clear at 160 s", "Later events"],
          rows,
          "First and late reward over seven bodies, then failure measures on " + name(body),
        ) +
        footnote(
          `Both reward columns average all seven bodies. The last three columns use ${esc(name(body))} only. Each file has 192 visits on this body. Time to first failure counts the full 160 seconds for a clean visit. The final column counts failures after the first in each visit.`,
        ) +
        '<div class="more-notes">' +
        note("endurance", "All eight rounds and paired tests") +
        note("endurance-design", "What stays the same") +
        note("motor-strength", "What if the motors respond less?") +
        "</div>",
    );
  }

  function flightTime(labels, delay) {
    const f = study.flight;
    if (!f) return "";
    const length = valid(filters.airTime, ["20", "60"], "20");
    const period = length + "_" + (delay ? "40" : "0");
    const list = ["zero", "hover", "expert", "parent", "familiar", "fresh", "continuous", "clear", "lag", "focus"];
    const bad = Object.entries(f.bodies).filter(([, v]) => v.low <= -0.05);
    return group(
      "Staying up or following the target?",
      caption(
        "The hover reference holds the launch point with privileged information. We score it against the same moving target. Crashes per minute exclude time spent grounded after a crash.",
      ) +
        '<div class="toolbar research-tools loop-tools">' +
        select("airTime", "Planar flight", { 20: "First 20 seconds", 60: "Full minute" }, length) +
        "</div>" +
        table(
          ["Control", "Reward", "Clear visits", "First crash", "Crashes / air min", "Target miss"],
          list.map((k) => {
            const v = f.rows[k][period];
            return [
              k === "hover" ? "Hover at launch" : esc(labels[k]),
              num(v.reward, 4),
              v.free + " / " + v.visits,
              num(v.first, 2, false) + " s",
              num(v.rate, 2, false),
              v.distance == null ? "—" : num(v.distance, 3, false),
            ];
          }),
          "Planar flight over " + length + " seconds with " + (delay ? "40" : "0") + " ms delay",
        ) +
        footnote(
          "Mean time to first crash counts the full visit when a flight stays clear. Target miss is the average distance on ticks completed in flight. The reward also counts crashes and recovery.",
        ) +
        caption(
          bad.length
            ? "Compared with Long Changing, Lag could not rule out a reward loss of 0.05 or more on " +
              bad.map(([k]) => esc(name(k))).join(", ") + "."
            : "Lag cleared the 0.05 retention margin on all ten other bodies.",
        ) +
        '<div class="more-notes">' + note("flight", "All flight measures") + note("flight-design", "What counts as time airborne?") + "</div>",
    );
  }

  function coverage() {
    const options = { practice: "Flight practice" };
    if (study.refinement) options.skills = "Retaining skills";
    if (study.recovery) options.learning = "Learning from falls";
    if (study.batching) options.order = "Practice order";
    if (study.batch_scale && study.device_effects && study.gradient_share) options.counts = "Sample count";
    if (study.rover_history) options.rover = "Rover commands";
    if (study.motor_memory) options.memory = "Old evidence";
    if (study.changing) options.changes = "Learning to adapt";
    if (study.physical_fixed) options.files = "Viewer files";
    if (study.blind) options.sealed = "Hidden bodies";
    const selected = valid(filters.physical, Object.keys(options), "practice");
    const tools =
      Object.keys(options).length < 2
        ? ""
        : '<div class="loop-topics">' + tabs("Physical experiments", "physical", options, selected) + "</div>";
    const render = { practice: initialPractice, skills: refinement, learning: flightLearning, order: practiceOrder, counts: sampleCount,
      rover: roverCommands, memory: oldEvidence, changes: changeLessons, files: physicalFiles, sealed: hiddenBodies };
    return tools + render[selected]();
  }

  function sampleCount() {
    const rows = study.batch_scale;
    const labels = {
      parent: "Long Changing", gpu_lag: "Lag", gentle: "Gentle", extended: "Extended", equal_ticks: "1,024 · equal ticks",
      equal_scaled: "1,024 · equal ticks and scaled rate",
      wide: "1,024 rows", high_rate: "1,024 · high rate", loose: "80 · loose bound",
      wide_loose: "1,024 · loose bound", scaled_clip: "1,024 · scaled clip",
      medium_clip: "320 · scaled clip", medium: "320 · lower rate", medium_scaled: "320 · scaled rate",
      wide_gentle: "1,024 · lower rate",
      step_1024: "Step 1,024 of 16,384", step_2048: "Step 2,048 of 16,384",
      step_4096: "Step 4,096 of 16,384", step_8192: "Step 8,192 of 16,384", long_run: "16,384 updates",
    };
    const checks = { visits: "Actual visits", budget: "More updates", gradient: "Gradient agreement", clips: "Clipping", device: "CPU and GPU" };
    if (study.flight_budget) checks.repeat = "Independent repeats";
    if (study.long_wiring) checks.wiring = "Reverse motors in flight";
    const current = valid(filters.sampleCheck, Object.keys(checks), "visits");
    const tools = '<div class="toolbar research-tools loop-tools">' +
      select("sampleCheck", "Measurement", checks, current) + "</div>";
    const links = '<div class="more-notes">' + note("device-design", "What stayed fixed?") +
      note("batch-scale", "All scores") + note("gradient-share", "Gradient estimates") +
      note("device-effects", "All paired runs") + "</div>";
    const print = (title, body) => group(title, tools + body + links);
    if (current === "wiring") {
      const { changes, recovery, trajectory, promising } = study.long_wiring;
      const interval = (x) => num(x.gain, 4) + " [" + num(x.low, 4) + ", " + num(x.high, 4) + "]";
      const metrics = {
        flight: "Planar flight", early: "Reversed tracker · first 2 s", late: "Reversed tracker · full 10 s",
        steady_early: "Steady tracker · first 2 s", steady_late: "Steady tracker · full 10 s", other: "Other ten bodies",
        goals: "Hidden goal changes",
      };
      return print("What if the motors reverse in midair?",
        caption(`One pair of 16,384-update files ${promising ? "met" : "did not meet"} both exploratory thresholds. We looked for at least +0.20 in the first two seconds after the tracker reversed, with a planar flight change of −0.10 or better.`) +
        table(["Measure", "Both changes minus ordinary practice [95% interval]", "Starts up"],
          Object.entries(metrics).map(([k, title]) => [title, interval(changes[k]), changes[k].positive + " / 64"]),
          "Same parent, practice time and learning rate") +
        footnote("The intervals describe 64 paired starts for one training run. Recovery on a tracker and recovery on the aircraft are separate questions.") +
        table(["Updates", "Steady · 10 s", "Reversed · 2 s", "Reversed · 10 s", "Extra gain after reversal"],
          Object.entries(trajectory).map(([n, r]) => [count(+n), ...[r.steady, r.early, r.late, r.interaction].map(interval)]),
          "Aircraft reward change between the two runs, averaged across delays") +
        footnote("The last column subtracts the steady gain from the reversed gain over seconds 10–20. Worse steady flight can make that contrast look better.") +
        table(["Practice", "Delay", "Motors", "First 2 s", "Full 10 s", "Crashes", "Stayed clear"],
          [["long_run", "Ordinary"], ["both_16384", "Both changes"]].flatMap(([k, title]) =>
            recovery[k].flatMap((modes, d) => ["steady", "switched"].map((mode) => {
              const v = modes[mode];
              return [title, 40 * d + " ms", mode === "steady" ? "Steady" : "Reversed", num(v.early, 4), num(v.late, 4),
                v.crashes, v.clear10 ? v.clear20 + " / " + v.clear10 : "—"];
            }))), "Aircraft after ten seconds, at the end of training") +
        footnote("Only flights that were crash-free at ten seconds can stay clear. Crashes include all impacts after that time. A delayed command already in the cable also changes sign when it reaches the motors.") +
        '<div class="more-notes">' + note("long-wiring-design", "What changed?") + note("long-wiring", "Every checkpoint and delay") + "</div>");
    }
    if (current === "repeat") {
      const { primary: p, sources, fits, references, labels: names } = study.flight_budget;
      const windows = (key, flight) => ["20", "60"].map((t) => {
        const { all, delays } = flight[t];
        return [names[key], t + " s", num(all.reward, 4), ...delays.map((d) => num(d.reward, 4)),
          all.clear + " / " + all.visits, count(all.crashes), all.per_minute === null ? "—" : num(all.per_minute, 2, false)];
      });
      const scores = (rows, title) =>
        table(["Controller", "Time", "Mean", "0 ms", "40 ms", "Crash-free", "Crashes", "Per active min"],
          rows.flatMap(([k, f]) => windows(k, f)), title);
      const skills = (rows, title) => table(
        ["Controller", "Other ten", "Quad", "Rover", "Steady", "Reversed", "New goal", "Stale feedback"],
        Object.entries(rows).map(([k, r]) => [names[k], ...[r.other, r.bodies.quad.reward, r.bodies.rover.reward,
          r.tracker.steady_early, r.tracker.early, r.goal[0][2], r.goal[1][2]].map((v) => num(v, 4))]), title);
      const fresh = sources.independent;
      const fixed = sources.discovery;
      const files = (rows) => Object.entries(rows).map(([k, r]) => [k, r.flight]);
      return print("Did longer flight practice help after retraining?",
        caption(`The replication ${p.passed ? "passed" : "did not pass"} the planned test. Average 20-second flight reward changed by ${num(p.gain, 4)}. The 95% interval was ${num(p.low, 4)} to ${num(p.high, 4)}.`) +
        footnote(`${p.positive} of eight gains exceeded +0.10. The one-sided sign test gave p = ${num(p.p, 6, false)}. Passing required at least seven, p below .05 and a lower interval bound above +0.10. Each pair used the same parent and eight fresh starts with both delays.`) +
        table(["Training run", "4,096 updates", "16,384 updates", "Change"], fits.map((i, j) =>
          [i, num(fresh.extended.flight["20"].blocks[j], 4), num(fresh.long_run.flight["20"].blocks[j], 4), num(p.blocks[j], 4)]),
          "Eight independent pairs") +
        scores([...files(fresh), ...Object.entries(references)], "How many flights stayed in the air?") +
        footnote("The first 20 seconds belong to the same uninterrupted minute. Crashes can end in recovery. Expert and Hover see privileged information.") +
        skills(fresh, "What happened to the earlier skills?") +
        footnote("Steady and Reversed cover the same two seconds after the tracker motors could change. The goal columns use the last ten seconds with correct feedback or feedback for the previous goal.") +
        scores(files(fixed), "Discovery files on the same 64 fresh starts") +
        skills(fixed, "Earlier skills of the discovery files") +
        footnote("Fit 1240 supplied the original observation. Its new flights do not enter the eight-run test.") +
        '<div class="more-notes">' + note("flight-budget-design", "Registered comparison") +
        note("flight-budget", "Flight, wiring and earlier skills") + "</div>");
    }
    if (current === "budget") {
      const progress = (cases, heading) => table(
        ["File", "Updates", "Flight 0 ms", "Flight 40 ms", "Other ten", "Rover", "Motor change", "Goal change"],
        cases.map((key) => {
          const r = rows[key];
          return [labels[key], count(r.steps), ...[...r.flight, r.other, r.bodies.rover, r.motor.early, r.hidden].map(v => num(v, 4))];
        }), heading);
      const last = rows.long_run.vs_extended;
      const stepGain = (row) => [num(row.gain, 4), num(row.low, 4) + " to " + num(row.high, 4)];
      return print("Did four times as much practice improve flight?",
        caption("All three schedules start at 0.0004 and reduce the rate over the full run. Each score uses the same 24 starts and the same parent.") +
        '<div class="more-notes">' + watch("r12-flight-long", "Watch 16,384 vs 4,096") +
        watch("r12-flight-long", "Try a 40 ms delay", { delay: 40 }) + "</div>" +
        progress(["gentle", "extended", "long_run"], "Separate runs with completed schedules") +
        footnote(`Across both delays, the longest run changed flight reward by ${num(last.gain, 4)} relative to Extended. The 95% interval across starts was ${num(last.low, 4)} to ${num(last.high, 4)}. The change ${last.gain > 0.10 ? "cleared" : "did not clear"} the +0.10 threshold set before training.`) +
        progress(["step_1024", "step_2048", "step_4096", "step_8192", "long_run"], "Five checkpoints on the same long run") +
        table(["Updates", "Mean flight change", "95% interval"],
          [["4,096 to 8,192", ...stepGain(rows.step_8192.vs_step_4096)],
           ["8,192 to 16,384", ...stepGain(rows.long_run.vs_step_8192)]], "Successive doublings on one training run") +
        footnote("The intermediate checkpoints have a higher learning rate than a completed shorter schedule. Comparing them shows what happened during one run. It cannot tell us how a new training run would vary."));
    }
    if (current === "gradient") {
      const points = { parent: "Parent", lag_512: "Lag after 512 updates", lag: "Lag after 1,024 updates" };
      return print("Do different worlds give the same learning signal?",
        caption("One run, 24 independent groups of rigs. Each group carried the same 80 lives through four windows. We compared the dot products between groups relative to mean squared gradient length before global clipping.") +
        table(["Fixed weights", "Training loss", "Agreement", "95% interval"],
          Object.entries(points).flatMap(([k, title]) => ["off", "normal"].map((mode) => {
            const v = study.gradient_share.records[k][mode];
            return [title, mode === "off" ? "Control and cost" : "Full objective", percent(v.share),
              percent(v.low) + " to " + percent(v.high)];
          })), "Mean alignment of gradients relative to their squared length") +
        footnote("A small value can reflect conflicting examples, noisy updates or a small mean gradient late in training. The visit scores show whether more examples helped."));
    }
    if (current === "device") {
      const endpoints = { flight_0: "Flight · 0 ms", flight_40: "Flight · 40 ms", other: "Other ten", rover: "Rover" };
      return print("How much changed when we moved training to the GPU?",
        caption("The same two recipes ran on both devices. These differences combine arithmetic and implementation changes. All subsequent training comparisons have their own GPU controls.") +
        table(["Recipe", "Score", "GPU minus CPU", "Mean absolute change"],
          Object.entries(study.device_effects).flatMap(([k, row]) => Object.entries(endpoints).map(([field, title]) =>
            [k === "lag" ? "Lag" : "Focus", title, delta(row[field].mean), num(row[field].mean_absolute, 4, false)])),
          "Twelve paired training runs with eight common starts each"));
    }
    if (current === "clips") {
      const layouts = Object.fromEntries(Object.keys(rows.gpu_lag.clips).map((k) => [k, k]));
      const layout = valid(filters.clipLayout, Object.keys(layouts), "Rig");
      return print("How much of each update reached the optimizer?",
        caption("The local limit applies to individual derivatives. The global limit caps the norm after combining them. A larger batch can change how often that cap applies.") +
        '<div class="toolbar research-tools loop-tools">' + select("clipLayout", "Practice layout", layouts, layout) + "</div>" +
        table(["Schedule", "Local limit", "Global limit", "Mean norm", "Clipped", "After clipping"],
          Object.entries(labels).filter(([k]) => rows[k].clips).map(([k, title]) => {
            const row = rows[k], v = row.clips[layout];
            return [title, row.bound, num(row.limit, 4, false), num(v.norm, 4, false), percent(v.clipped), num(v.after, 4, false)];
          }), "Mean gradient length before clipping and estimated length after clipping · " + esc(layout)));
    }
    return print("Does a larger batch help the same network fly?",
      caption("One parent, 24 familiar starts. The 1,024-row schedules with 80 updates match Lag in simulated time. The 320-row schedules match Extended. The scaled rates allow a bigger update when the network sees more examples at once.") +
      table(["Schedule", "Updates", "Flight 0 ms", "Flight 40 ms", "Clear of 24", "Other ten", "Goal change"],
        Object.entries(labels).map(([k, title]) => {
          const row = rows[k];
          return [title, k === "parent" ? "—" : count(row.steps), ...row.flight.map((x) => num(x, 4)),
            row.clear.join(" / "), num(row.other, 4), num(row.hidden, 4)];
        }), "Clear flights at 0 / 40 ms · higher reward is better") +
      footnote("All scores use 24 starts. The report also shows the original eight for comparison. At the same update count, a 1,024-row batch supplies 12.8 times as many examples as Lag. A single training run cannot establish a general gain."));
  }

  function practiceOrder() {
    const s = study.batching;
    const labels = { old: "Ten previous bodies", reversal: "After goal reversal" };
    const metric = valid(filters.batchOutcome, Object.keys(labels), "old");
    const pairs = Object.keys(s.changes);
    const title = (k) => k.split("-").map((id) => esc(s.labels[id])).join(" − ");
    const choose = (v) => v.joint ? "Gain within flight margin" : v.passed ? "Gain only" : "Inconclusive";
    const testRows = (pairs, tests, metric) => pairs.map((k) => {
      const v = tests[k + "-" + metric];
      return [title(k), delta(v.gain), band(v), v.positive + " / 12", num(v.adjusted, 5, false), choose(v)];
    });
    const columns = ["Comparison", "Reward change", "95% interval", "Runs up", "Adjusted p", "Result"];
    const milestones = { ...labels, rover: "Rover" };
    const check = valid(filters.restartOutcome, Object.keys(milestones), "rover");
    return (
      group(
        "Which examples should share a training update?",
        caption(
          "The same starting worlds, external draws and number of updates produced different trajectories. Lag practised flight four times, then ordinary tasks four times. Reversed ended with flight. Alternating switched after each update. Blended used half of each group at every update.",
        ) +
          '<div class="toolbar research-tools loop-tools">' +
          select("batchOutcome", "Earlier skill", labels, metric) +
          "</div>" +
          table(
            columns,
            testRows(pairs, s.tests, metric),
            labels[metric] + " · paired results from twelve training runs",
          ) +
          footnote(
            "The tests account for all four pairs on both outcomes. Meeting the flight margin rules out a drop of 0.05 in planar reward at each motor delay against the second file. Both files could still crash often.",
          ) +
          table(
            ["Numerical control", "Earlier skill", "95% interval"],
            Object.entries(s.sensitivity).map(([k, v]) => [title(k), delta(v[metric].gain), band(v[metric])]),
            "Split follows Alternating with the two half-batch calculations used in Blended. These checks are descriptive.",
          ),
      ) +
      group(
        "Were the first weight updates too large?",
        caption(
          "Ramped takes 128 updates to reach Lag’s learning rate. Matched sum uses a lower rate throughout, with the same sum of rates as Ramped. All three keep the original order of practice.",
        ) +
          '<div class="toolbar research-tools loop-tools">' +
          select("restartOutcome", "Restart comparison", milestones, check) +
          "</div>" +
          table(
            columns,
            testRows(Object.keys(s.restart), s.restart_tests, check),
            milestones[check] + " · six tests across three outcomes and two references",
          ) +
          footnote(s.restart_passed[check].joint
            ? "Both comparisons passed, including both flight margins."
            : s.restart_passed[check].passed
              ? "Both comparisons passed. At least one flight margin was missed."
              : "Both comparisons must pass to attribute an improvement to timing beyond a smaller total rate.") +
          '<div class="more-notes">' + note("restart-design", "How the rates were matched") + "</div>",
      ) +
      group(
        "What did each schedule keep?",
        table(
          ["Controller", "Ten previous bodies", "Rover", "After reversal", "Planar 0 ms", "Planar 40 ms", "Skills at risk"],
          ["parent", "lag", "reversed", "alternating", "blended", "split", "ramped", "matched_sum"].map((k) => [
            esc(s.labels[k]),
            ...["old", "rover", "reversal", "now", "late"].map((m) => num(s.means[k][m], 4)),
            s.below[k] ? s.below[k].map((b) => esc(name(b))).join(", ") || "None" : "Reference",
          ]),
          "96 matched starts per delay on familiar bodies",
        ) +
          footnote(
            "Skills at risk use the original Long Changing parent as the reference. The list includes each previous body where the paired interval allows a loss of 0.05 or more. The schedules share one network architecture.",
          ) +
          '<div class="more-notes">' + note("batching", "Comparisons and flight margins") +
          note("batching-design", "What stayed fixed?") + note("practice-order", "Early changes") + "</div>",
      )
    );
  }

  function oldEvidence() {
    const visits = study.motor_memory;
    const observation = visits.replication.comparison.cost;
    const result = study.state_distance;
    const h = study.wiring_reset;
    const task = valid(filters.resetBody, ["arm", "tracker", "rover"], "tracker");
    const date = valid(filters.resetWhen, ["at_switch", "later"], "at_switch");
    const section = valid(filters.resetWindow, h.windows, "10-20");
    const options = { at_switch: "At 10 s", later: "At 11.04 s" };
    const windows = { "10-12": "10–12 s", "10-20": "10–20 s", "14-20": "14–20 s" };
    const title = (k) => k === "parent" ? "Long Changing" : k[0].toUpperCase() + k.slice(1);
    const switched = (k) => h.records[k][task];
    const arms = ["parent", "familiar", "continuous", "clear", "lag", "focus", "extended", "preserve", "varied"];
    return (
      group(
        "Did longer memories make a change in wiring harder?",
        caption(
          "Continuous keeps the neural state between flight practice windows. Clear erases it at the boundaries. Both keep every memory when tested. We reversed the tracker’s two motor signs at ten seconds. The cost is reward lost over the next two seconds compared with unchanged wiring.",
        ) +
          table(
            ["Training runs", "Unchanged", "Reversed", "Difference in cost", "Higher cost", "One-sided p"],
            [["First six", "discovery"], ["Next six", "replication"], ["All twelve", "all"]].map(([label, key]) => {
              const { comparison: c, fits } = visits[key];
              return [label, num(c.steady.gain, 4), num(c.switched.gain, 4), num(c.cost.gain, 4), c.cost.positive + " / " + fits.length,
                key === "replication" ? num(c.cost.p, 6, false) : "—"];
            }),
            "Continuous minus Clear · the prediction used only the next six runs",
          ) +
          footnote((observation.passed ? "The prediction passed." : "The prediction did not pass.") +
            " Compare both reward columns. Improving on unchanged motors can raise the measured cost even without a worse response to reversed motors.") +
          '<div class="more-notes">' + note("motor-memory", "All changes and delays") + note("motor-memory-design", "What was predicted?") + "</div>",
      ) +
      group(
        "What happens if we erase the neural state once?",
        caption("We tried it at the moment the motors reversed and again in a separate run just over a second later. The same interventions on unchanged motors reveal how much a reset costs on its own. Only this diagnostic knows the timing.") +
          '<div class="toolbar research-tools loop-tools">' +
          select("resetBody", "Body", { arm: name("arm"), tracker: name("tracker"), rover: name("rover") }, task) +
          select("resetWhen", "Erase state", options, date) + select("resetWindow", "Reward window", windows, section) + "</div>" +
          table(
            ["Controller", "Reversed, intact", "Reversed, erased", "Gain on reversed", "Gain on unchanged", "Difference", "95% interval"],
            arms.map((k) => {
              const original = switched(k).intact[section];
              const v = switched(k)[date][section];
              return [title(k), num(original.switched, 4), num(v.switched, 4), num(v.switched_effect.gain, 4),
                num(v.steady_effect.gain, 4), num(v.corrected.gain, 4), band(v.corrected)];
            }),
            name(task) + " · " + options[date] + " · reward at " + windows[section],
          ) +
          footnote("A positive difference can also mean that erasing state hurts ordinary control more. The live controller never gets a scheduled reset." +
            (date === "later" && section !== "14-20" ? " This window includes the 1.04 seconds before the late reset." : "")) +
          '<div class="more-notes">' + note("wiring-reset", "Reward and paired effects") + note("wiring-reset-design", "Exactly what was erased?") + "</div>",
      ) +
      group(
        "How long do old commands still affect the state?",
        caption("Two copies of the same network watched one recorded drive. One heard the opposite command history for ten seconds. Both then received identical inputs. We compared the remaining distance between their states at 14–16 seconds with the distance just before the change.") +
          table(
            ["Controller", "Earlier runs", "Next five", "Before", "After", "Mean command gap later"],
            ["parent", "familiar", "fresh", "clear", "continuous", "lag", "focus"].map((k) => {
              const v = result.records.check.tracker[k];
              return [title(k), num(result.records.initial.tracker[k].mean, 4, false),
                ...["mean", "before", "after", "proposals"].map((m) => num(v[m], 4, false))];
            }),
            "Tracker · the first two columns give distance ratios · absolute distances use the next five",
          ) +
          footnote("Continuous had a larger ratio than Clear in " + result.check.positive +
            " of five new runs. The prediction required all five. A persistent state difference does not tell us how well the controller would drive. These proposals never reached a motor.") +
          '<div class="more-notes">' + note("state-distance", "Results by training run") + note("state-distance-design", "How replay works") + "</div>",
      )
    );
  }

  function changeLessons() {
    const s = study.changing;
    const outcome = { switched: "Reversed tracker", reversal: "Hidden goal change", old: "Ten previous bodies" };
    const target = valid(filters.practiceChange, Object.keys(outcome), "switched");
    const span = valid(filters.changeTime, ["10-12", "10-20"], "10-12");
    const keys = Object.keys(s.tests).filter((k) => k.endsWith("-" + target));
    const methods = ["parent", "lag", "rewire", "flips", "both_changes", "quiet", "fixed_offset", "new_offset"];
    const passes = Object.values(s.tests).filter((q) => q.useful).length;
    const labelPair = (pair) => pair.split("-").slice(0, 2).map((k) => s.labels[k]).join(" − ");
    const mark = (v) => v ? "Yes" : "No";
    return (
      group(
        "Can the network learn to revise a decision?",
        caption(
          "Rewire changes motor effects during flight. Flips does it in ordinary practice. Both changes combines the two. Quiet removes an auxiliary training loss during flight. The last two methods hide an offset from the apparent goal and either keep it fixed or change it once.",
        ) +
          '<div class="toolbar research-tools loop-tools">' +
          select("practiceChange", "Tested skill", outcome, target) + "</div>" +
          table(
            ["Comparison", "Reward gain", "95% interval", "Runs up", "Adjusted p", "Passed", "Kept flight", "All margins"],
            keys.map((k) => {
              const v = s.tests[k];
              return [labelPair(k), num(v.gain, 4), band(v), v.positive + " / 12", num(v.adjusted, 6, false),
                mark(v.passed), mark(v.kept_flight), mark(v.useful)];
            }),
            outcome[target] + " · " + s.tests[keys[0]].starts + " starts per run · eight tests in one family",
          ) +
          footnote(passes + " of eight tests passed with all margins. We required flight at both delays against the comparison file, plus flight, steady tracker and the ten-body average against Lag. Each margin allows a reward loss below 0.05.") +
          '<div class="more-notes">' + note("changing", "All eight comparisons") + note("changing-design", "Why expand the starts?") + "</div>",
      ) +
      group(
        "What else changed?",
        table(
          ["Controller", "Steady tracker", "Both reversed", "Hidden goal", "Rover", "Ten previous", "Flight 0 ms", "Flight 40 ms"],
          methods.map((k) => [s.labels[k], ...["steady","switched","reversal","rover","old","now","late"].map((m) => num(s.means[k][m], 4))]),
          "Tracker and goal use 384 starts per controller. The other tests use 96.",
        ) +
          footnote("We scored the first two seconds after reversing both motors. The hidden goal score averages ten seconds after the change over four families. Higher rewards are better.") +
          (target === "old" ? "" : table(
            ["Comparison", "First 8", "Runs up", "All 32", "Runs up"],
            keys.map((k) => [labelPair(k), ...["8", "32"].flatMap((n) => [num(s.sensitivity[k][n].gain, 4), s.sensitivity[k][n].positive + " / 12"])]),
            "Reward difference · the first eight starts are part of the full 32",
          )),
      ) +
      group(
        "What if only one motor reverses?",
        caption("The training change reversed both motors at once. Here we reverse just one motor at a time to see how well that experience transfers.") +
          '<div class="toolbar research-tools loop-tools">' +
          select("changeTime", "Time after the change", { "10-12": "First 2 seconds", "10-20": "Full 10 seconds" }, span) +
          "</div>" +
          table(
            ["Controller", "First motor", "Second motor", "Average", "Change from Lag", "95% interval"],
            methods.map((k) => {
              const v = s.isolated[k][span];
              return [s.labels[k], ...["motor_0", "motor_1", "average"].map((m) => num(v[m].mean, 4)),
                num(v.average.gain, 4), band(v.average)];
            }),
            "Tracker · descriptive comparisons · 32 starts in each of twelve runs",
          ),
      )
    );
  }

  function roverCommands() {
    const s = study.rover_history;
    const labels = {
      parent: "Long Changing", familiar: "Familiar", lag: "Lag", focus: "Focus",
      extended: "Extended", preserve: "Preserve", varied: "Varied", ramped: "Ramped", matched_sum: "Matched sum",
    };
    const selection = valid(filters.roverDelay, ["both", "0", "40"], "both");
    const endpoints = { both: "Both delays", 0: "0 ms", 40: "40 ms" };
    const field = (k, m) => selection === "both" ? s.records[k][m] : s.records[k].by_delay[m][selection === "0" ? 0 : 1];
    const methods = Object.keys(labels);
    const chosen = valid(filters.roverFile, methods, "focus");
    const readings = [
      ["Parent driving", field("parent", "saturation")],
      [labels[chosen] + " on parent inputs", field(chosen, "forced_saturation")],
      [labels[chosen] + " driving", field(chosen, "saturation")],
    ];
    const contrast = s.contrasts[chosen];
    return (
      group(
        "When does the rover push its motors to the limit?",
        caption(
          "Each network drove the rover from identical starts. Then we fed each network the parent’s observations, feedback and earlier commands in order. It kept its own memory. Only the autonomous drives earned reward.",
        ) +
          '<div class="toolbar research-tools loop-tools">' +
          select("roverFile", "Controller", labels, chosen) +
          select("roverDelay", "Motor delay", endpoints, selection) +
          "</div>" +
          bars(readings.map(([title, value]) => ({ title, value: value * 100, text: percent(value) })), {
            label: "Percent of motor outputs above 95% of the limit", limit: 100, signed: false,
          }) +
          table(
            ["Controller", "Reward", "Turns", "Mean squared command", "Extreme while driving", "Extreme on parent inputs", "Mean command difference on parent inputs"],
            methods.map((k) => [
              labels[k], num(field(k, "reward"), 4), num(field(k, "turns"), 2, false), num(field(k, "power"), 3, false),
              percent(field(k, "saturation")), percent(field(k, "forced_saturation")), num(field(k, "forced_mae"), 3, false),
            ]),
            "96 matched starts · 20 seconds · " + endpoints[selection],
          ) +
          footnote("Extreme means above 95% in either direction. Count every issued command including the last one still in the delay queue. Turns count all angular travel, including curves.") +
          '<div class="more-notes">' + note("rover-history", "Every comparison") + note("rover-history-design", "How replay works") + "</div>",
      ) +
      group(
        "What explains the difference from the parent?",
        caption("Compare the weights on the same inputs first. Then measure what changes as this controller follows its own path. These differences add up to the total.") +
          table(
            ["Change in extreme commands", "Percentage points", "95% interval"],
            [["Same inputs", "forced_saturation"], ["Different histories", "history"], ["Total", "saturation"]].map(([label, m]) => {
              const v = contrast[m];
              return [label, num(v.gain * 100, 2), num(v.low * 100, 2) + " to " + num(v.high * 100, 2)];
            }),
            labels[chosen] + " · both delays · twelve training runs",
          ) +
          footnote("The intervals resample paired runs. We chose the rover after seeing a large loss. The measurements cannot tell us whether extreme commands cause the loss."),
      )
    );
  }

  function flightLearning() {
    const s = study.recovery;
    const audit = s.derivative;
    const contrast = { attached: "Attached − Lag", attached_focus: "Attached Focus − Focus" };
    const passed = Object.keys(contrast).filter((k) => s.tests[k].passed);
    const tests = ["lag", "attached", "focus", "attached_focus"];
    const { rig, ordinary } = s.order;
    const matched = (v) => count(v.matches);
    const delay = valid(filters.rigLag, ["0", "40"], "0");
    const d = delay === "40" ? 1 : 0;
    const methods = Object.fromEntries(
      s.curves.filter((r) => r.step > 0).map((r) => [r.case, r.case[0].toUpperCase() + r.case.slice(1)]),
    );
    const method = valid(filters.flightPractice, Object.keys(methods), "preserve");
    const cohort = s.curves.filter((r) => r.case === method || r.case === "parent");
    const recorded = Object.keys(cohort[0].bodies);
    const body = valid(filters.practiceBody, recorded, "rover");
    const signs = [
      ["Tiny change, fall", audit.local.fall],
      ["Tiny change, no fall", audit.local.clear],
      ["5%, same contacts", audit.finite.same],
      ["5%, different contacts", audit.finite.changed],
    ];
    const gains = audit.finite.all;
    return (
      group(
        "Did learning from the impact improve flight?",
        caption(
          "A fallen body stays visible for a moment. We let the training code trace how changing an earlier command affects those readings and later actions. The observations, restart rule and network stayed the same. " +
            (passed.length ? "The comparisons that passed were " + passed.map((k) => contrast[k]).join(" and ") + "." : "Neither test established an improvement in flight."),
        ) +
          differences(contrast, s.tests) +
          footnote(
            "Each test averages both motor delays over 96 starts and pairs twelve independently trained networks. We adjusted for two comparisons. Lag alternates flight and ordinary practice. Focus practises flight throughout.",
          ) +
          table(
            ["Practice", "Planar flight", "Ten previous bodies", "Goal reversal", "Retention concerns"],
            tests.map((k) => [
              esc(s.labels[k]),
              ...["planar", "old", "reversal"].map((m) => num(s.means[k][m], 4)),
              s.below[k] ? s.below[k].map((b) => esc(name(b))).join(", ") || "None" : "Reference",
            ]),
            "Matched practice with and without the derivative through impact readings",
          ) +
          footnote("A concern means the comparison could not rule out a reward loss of 0.05 on that body.") +
          '<div class="more-notes">' + note("recovery", "Flight and retention results") + note("recovery-design", "What changed?") + "</div>",
      ) +
      group(
        "Did the training signal point the right way?",
        caption(
          "We tried increasing and decreasing the first command in the same simulated world. These counts show how often the derivative picked the better direction. A change in the moment of impact can still reverse the answer.",
        ) +
          table(
            ["Change to first command", "Comparisons", "Original correct", "Attached correct", "Tied outcomes"],
            signs.map(([label, row]) => [label, count(row.n), matched(row.original), matched(row.attached), count(row.ties)]),
            "Numerical check on shared practice worlds, before additional training",
          ) +
          footnote(
            "Three controllers shared each of 960 worlds. The tiny test left out " + count(audit.excluded) +
              " comparisons where contact timing changed. With the larger change, average reward gained over guessing was " +
              num(gains.original.gain, 6) + " originally and " + num(gains.attached.gain, 6) +
              " with the derivative restored. Counting correct directions alone ignores how much reward was at stake.",
          ) +
          '<div class="more-notes">' + note("fall-audit", "Numerical checks and limits") + "</div>",
      ) +
      group(
        "What changed during practice?",
        caption(
          "Explore one training run on the 24 starts used during development. The parent starts at zero updates. The previous skills average both delays. We kept each final file for independent testing even if an earlier one looked better.",
        ) +
          '<div class="toolbar research-tools loop-tools">' +
          select("flightPractice", "Training method", methods, method) +
          select("rigLag", "Flight delay", { 0: "0 ms", 40: "40 ms" }, delay) +
          "</div>" +
          table(
            ["Updates", "Flight reward", "Clear visits", "Crashes", "Telescoping arm", "Arm", "Ball on tray", "Rover"],
            cohort.map((r) => [
              count(r.step), num(r.air[d], 4), r.clear[d] + " / 24", count(r.events[d]),
              ...r.previous.map((v) => num(v, 4)),
              num((r.bodies.rover.reward[0] + r.bodies.rover.reward[1]) / 2, 4),
            ]),
            "Fit 1240 · " + methods[method] + " · flight at " + delay + " ms",
          ) +
          '<div class="toolbar research-tools loop-tools">' +
          select("practiceBody", "Inspect motor commands", Object.fromEntries(recorded.map((k) => [k, name(k)])), body) +
          "</div>" +
          table(
            ["Updates", "Reward at 0 ms", "Reward at 40 ms", "Extreme at 0 ms", "Extreme at 40 ms"],
            cohort.map((r) => [count(r.step), ...r.bodies[body].reward.map((v) => num(v, 4)), ...r.bodies[body].saturation.map(percent)]),
            name(body) + " · " + methods[method] + " · 24 development starts",
          ) +
          footnote("Extreme commands exceed 95% of a motor’s limit in either direction. Strong commands can be useful. Check reward for the same body and delay.") +
          '<div class="more-notes">' + note("coverage-curves", "Every intermediate file") + "</div>",
      ) +
      group(
        "Did the next four updates erase a gain?",
        caption(
          "We branched four times from each of four training runs and tried both orders on the same draws. We counted a gain as erased if the score fell back to its starting value or below.",
        ) +
          table(
            ["First four updates", "Initial gains", "Reduced by next four", "Fully erased"],
            [["Flight", rig.paired], ["Ordinary", ordinary.paired]].map(([label, v]) => [label, v.gained, v.reduced, v.erased]),
            "Short-term interference across 16 related branch points",
          ) +
          footnote("The counts select branches that had improved, so ordinary fluctuations can look like forgetting. The largest initial drops appeared with an empty optimizer.") +
          table(
            ["First four updates", "Right after restart", "Later branch points", "Later spread"],
            [["Flight", ordinary.rig_first], ["Ordinary", ordinary.ordinary_first]].map(([label, row]) => [
              label, num(row.by_start[0], 5), num(row.later_mean, 5), num(row.later_sd, 5, false),
            ]),
            "Change in ordinary reward · later mean and standard deviation at updates 8, 16 and 24",
          ) +
          '<div class="more-notes">' + note("practice-order", "Branch points and both orders") + "</div>",
      )
    );
  }

  function physicalFiles() {
    const s = study.physical_fixed;
    const labels = {
      fit460: "Fit 460", rank: "Rank", long_changing: "Long Changing", lag: "Lag", focus: "Focus",
      extended: "Extended", preserve: "Preserve", varied: "Varied",
    };
    const d = valid(filters.rigLag, ["0", "40"], "0") === "40" ? 1 : 0;
    const selected = valid(filters.flightFile, Object.keys(labels).slice(2), s.candidate);
    const file = s.files[selected];
    const compare = selected === "long_changing" ? "rank" : selected === "preserve" ? "extended" : "long_changing";
    const examples = { model: file.model, reference: s.files[compare].model, seed: 1380000, stop: 1 };
    const explain = (v) => [
      ...(!v.main ? ["0 ms"] : []),
      ...(!v.delayed ? ["40 ms"] : []),
      ...v.increased.map((k) => "more failures on " + name(k)),
      ...v.losses.map((k) => k === "long" ? "long lag" : name(k)),
    ].map(esc).join(", ") || "Clear";
    return (
      group(
        "How do the saved files perform?",
        caption(
          "Preserve " + (s.passed ? "passed" : "missed") +
          " the comparison with both references. We nominated that file before scoring the 96 starts. Each row uses one checkpoint. The other tabs compare independently trained networks.",
        ) +
          '<div class="toolbar research-tools loop-tools">' +
          select("rigLag", "Flight delay", { 0: "0 ms", 40: "40 ms" }, String(d * 40)) +
          "</div>" +
          table(
            ["Viewer file", "Seven bodies", "After reversal", "Planar flight", "Crash-free", "Both checks"],
            Object.entries(labels).map(([k, title]) => {
              const v = s.files[k];
              return [
                title, num(v.mean, 4), num(v.reversal, 4), num(v.flight.mean[d], 4), v.flight.clear[d] + " / 96",
                v.both == null ? "Reference" : v.both ? "Passed" : "Missed",
              ];
            }),
            "Exact saved controllers on 96 paired starts",
          ) +
          footnote("Only the flight score and crash-free visits change with the delay. The seven-body average includes both delays. Reversal uses the ten seconds after the goal changes."),
      ) +
      group(
        "What decided the result?",
        '<div class="toolbar research-tools loop-tools">' +
          select("flightFile", "Controller", Object.fromEntries(Object.entries(labels).slice(2)), selected) +
          "</div>" +
          table(
            ["Against", "Mean change", "95% interval", "Groups up", "Adjusted p", "Mean test", "Other checks missed"],
            ["rank", "fit460"].map((ref) => {
              const key = selected + "-" + ref;
              const test = s.tests[key];
              return [
                labels[ref], delta(test.gain), band(test), test.positive + " / 12", num(test.adjusted, 5, false),
                test.passed ? "Passed" : "Missed", explain(s.decisions[key]),
              ];
            }),
            labels[selected] + " against each earlier controller",
          ) +
          footnote("We adjust for all twelve comparisons. A file must also gain at both delays, avoid extra ordinary failures and keep 21 protected scores. These checks leave Fit 460 as the default.") +
          '<div class="more-notes">' +
          liveLink({ ...examples, body: "raw_drone", delay: d * 40 }, "Fly against " + labels[compare]) +
          note("physical-fixed", "All file comparisons") +
          note("physical-fixed-design", "What counts as a pass?") +
          "</div>",
      )
    );
  }

  function refinement() {
    const s = study.refinement;
    const methods = ["parent", "lag", "focus", "twin", "swing", "gentle", "extended", "preserve", "varied"];
    const labels = {
      tilt: "Lag − Twin · flight",
      swing: "Swing − Twin · flight",
      coupled: "Lag − Twin · crane and cartpole",
      gentle: "Gentle − Lag · ten previous bodies",
      duration: "Extended − Gentle · flight",
      retention: "Preserve − Extended · ten previous bodies",
      variety: "Varied − Preserve · ten previous bodies",
      outside: "Varied − Preserve · 14 outside tasks",
    };
    const choices = Object.fromEntries(Object.keys(s.panels).map((b) => [b, name(b)]));
    const body = valid(filters.rigBody, Object.keys(choices), "raw_drone");
    const lag = valid(filters.rigLag, ["0", "40"], "0");
    const d = lag === "40" ? 1 : 0;
    const rows = s.panels[body];
    const list = ["zero", "expert", "rank", ...methods].filter((k) => Object.hasOwn(rows, k));
    const duration = valid(filters.airTime, ["20", "60"], "20");
    const kept = methods.filter((k) => s.retained[k]).map((k) => esc(s.labels[k]));
    return (
      group(
        "Can it gain one skill without losing the others?",
        caption(
          "Gentle lowers the learning rate. Extended uses four times as much practice. Preserve also rehearses the parent’s commands on familiar worlds. Varied replaces some flight practice with two other mechanisms. Each controller still runs as one network.",
        ) +
          table(
            ["Practice", "Planar flight", "Ten previous bodies", "Goal reversal", "14 outside tasks", "6 larger tasks"],
            methods.map((k) => [
              esc(s.labels[k]),
              ...["planar", "old", "reversal"].map((m) => num(s.means[k][m], 4)),
              num(s.external.standard[k], 4),
              num(s.external.large[k], 4),
            ]),
            "Mean reward on matched tasks at both delays",
          ) +
          footnote(
            (kept.length ? "The following met" : "No continuation met") +
              " the retention criterion on all ten previous bodies" +
              (kept.length ? " (" + kept.join(", ") + ")." : ".") +
              " Each body’s lower confidence limit must stay above −0.05 relative to Long Changing. The same test can fail on one body even when the average improves.",
          ),
      ) +
      group(
        "Where did performance change?",
        '<div class="toolbar research-tools loop-tools">' +
          select("rigBody", "Test body", choices, body) +
          select("rigLag", "Motor delay", { 0: "0 ms", 40: "40 ms" }, lag) +
          "</div>" +
          bars(
            list.map((k) => ({ title: s.labels[k], value: rows[k].rewards[d] })),
            {
              label: "Mean reward on " + name(body) + " at " + lag + " ms",
            },
          ) +
          table(
            ["Controller", "Reward", "Change from parent", ...(rows.parent.events ? ["Events", "Clear visits"] : [])],
            list.map((k) => [
              esc(s.labels[k]),
              num(rows[k].rewards[d], 4),
              k === "parent" ? "—" : delta(rows[k].rewards[d] - rows.parent.rewards[d]),
              ...(rows[k].events ? [count(rows[k].events[d]), rows[k].clear[d] + " / " + s.visits] : []),
            ]),
            "Matched starts over 20 seconds on " + name(body),
          ) +
          footnote(
            "The parent is Long Changing. Twin can move sideways without tilting. Swing carries a hanging load. Both use the same anonymous inputs and outputs as the practice aircraft.",
          ),
      ) +
      (body !== "raw_drone"
        ? ""
        : group(
            "How long did it stay airborne?",
            '<div class="toolbar research-tools loop-tools">' +
              select("airTime", "Time in flight test", { 20: "First 20 seconds", 60: "Full minute" }, duration) +
              "</div>" +
              table(
                ["Control", "Reward", "Clear visits", "First crash", "Crashes / air min", "Target miss"],
                ["zero", "hover", "expert", ...methods].map((k) => {
                  const v = s.flight[k][lag + "_" + duration];
                  return [
                    k === "hover" ? "Hover at launch" : esc(s.labels[k]),
                    num(v.reward, 4),
                    v.free + " / " + v.visits,
                    num(v.first, 2, false) + " s",
                    num(v.rate, 2, false),
                    v.distance == null ? "—" : num(v.distance, 3, false),
                  ];
                }),
                "Flight at " + lag + " ms motor delay over " + duration + " seconds",
              ) +
              footnote(
                "Crashes per minute use time under control. Target miss is measured while airborne. Hover and expert have access to the true state. They provide no instructions to the network.",
              ),
          )) +
      group(
        "Which changes held up?",
        caption(
          "Each of eight comparisons has twelve pairs of independent training runs. The tests average both delays and adjust for all eight comparisons.",
        ) +
          differences(labels, s.tests) +
          '<div class="more-notes">' +
          note("refinement", "All retained skills") +
          note("refinement-design", "What changed in training?") +
          note("refinement-transfer", "Outside tasks") +
          "</div>",
      )
    );
  }

  function hiddenBodies() {
    const b = study.blind;
    const targets = { 0: "Body 0", 1: "Body 1" };
    const body = valid(filters.unseenBody, ["0", "1"], "0");
    const delay = valid(filters.rigLag, ["0", "40"], "0");
    const data = b.bodies[Number(body)];
    const primary = ["idle", "parent", "lag", "safe", "expert"];
    const title = (k) =>
      ({
        idle: "Zero command",
        random: "Random",
        safe: "Safety only",
        expert: "Privileged expert",
        parent: "Long Changing",
        fit460: "Fit 460",
        rank: "Rank",
      })[k] ?? k[0].toUpperCase() + k.slice(1);
    const row = (k) => data[k].delay[delay === "40" ? 1 : 0];
    const labels = Object.fromEntries(
      Object.keys(b.tests).map((id) => {
        const [index, ref] = id.split("-");
        return [id, targets[index] + " · Lag − " + title(ref)];
      }),
    );
    return (
      group(
        "How did it handle two bodies hidden during training?",
        caption(
          "An independent collaborator sealed the tasks first. We recorded every model’s file hash before receiving the tasks. We selected Lag in advance and asked whether it beat both its parent and zero input on each body.",
        ) +
          stats([
            ["Registered checks passed", Object.values(b.tests).filter((t) => t.passed).length + " / 4"],
            ["Training runs", "12"],
            ["Starts per body and delay", "96"],
          ]) +
          differences(labels, b.tests) +
          footnote(
            (b.passed ? "Lag passed all four checks." : "Lag did not pass all four checks.") +
              " The decision uses the full 20 seconds at both delays. The other controllers are exploratory. Future versions will need new hidden tasks.",
          ),
      ) +
      group(
        "Compare behavior on a hidden body",
        '<div class="toolbar research-tools loop-tools">' +
          select("unseenBody", "Test body", targets, body) +
          select("rigLag", "Motor delay", { 0: "0 ms", 40: "40 ms" }, delay) +
          "</div>" +
          bars(
            primary.map((k) => ({ title: title(k), value: row(k).reward })),
            { label: "Full reward on " + targets[body] + " at " + delay + " ms" },
          ) +
          table(
            ["Controller", "Reward", "Last 10 s", "Events", "Clear visits", "Events / active min", "Active reward"],
            [...primary, ...Object.keys(data).filter((k) => !primary.includes(k))].map((k) => {
              const v = row(k);
              return [
                esc(title(k)),
                num(v.reward, 4),
                num(v.late, 4),
                count(v.events),
                v.clear + " / " + v.visits,
                num(v.events_per_minute, 2, false),
                num(v.active_reward, 4),
              ];
            }),
            targets[body] + " with " + delay + " ms motor delay",
          ) +
          footnote(
            "An event-free visit counts as clear. Active measures exclude recovery after a failure. The expert and safety references have privileged information. Safety ignores the target. Neither script runs inside a learned controller.",
          ) +
          '<div class="more-notes">' +
          note("blind-design", "The sealed protocol") +
          note("blind", "All hidden results") +
          "</div>",
      )
    );
  }

  function initialPractice() {
    const c = study.coverage;
    const choices = Object.fromEntries(Object.keys(c.panels).map((b) => [b, name(b)]));
    const body = valid(filters.rigBody, Object.keys(choices), "raw_drone");
    const d = valid(filters.rigLag, ["0", "40"], "0") === "40" ? 1 : 0;
    const rows = c.panels[body];
    const event = !!rows.parent.events;
    const keys = ["zero", "expert", "rank", "parent", "familiar", "fresh", "continuous", "clear", "lag", "focus"].filter(
      (k) => Object.hasOwn(rows, k),
    );
    const reward = (k) => rows[k].rewards[d];
    const family = Object.keys(c.means).filter((k) => k !== "rank");
    const criteria = {
      family: "Fresh − Familiar · planar reward",
      duration: "Continuous − Fresh · share with no crash at 0 ms",
      latency: "Lag − Continuous · planar reward at 40 ms",
      retention: "Lag − Focus · six other bodies",
    };
    const memory = c.memory.planar;
    return (
      group(
        "Can it fly and keep its other skills?",
        caption(
          "Each run starts with Long Changing. Fresh replaces half of familiar practice with bodies that must turn to redirect force. Continuous keeps each new body and its memory for four windows. Clear keeps the body and clears memory. Lag includes motor delays. Focus spends all its practice on the new bodies.",
        ) +
          '<div class="toolbar research-tools loop-tools">' +
          select("rigBody", "Test body", choices, body) +
          select("rigLag", "Motor delay", { 0: "0 ms", 40: "40 ms" }, d ? "40" : "0") +
          "</div>" +
          bars(keys.map((k) => ({ title: c.labels[k], value: reward(k) })), {
            label: "Mean reward on " + name(body) + " at " + (d ? "40" : "0") + " ms",
          }) +
          table(
            ["Controller", "Reward", ...(rows.zero ? ["Above zero command"] : []), ...(event ? ["Events", "Clear visits"] : [])],
            keys.map((k) => [
              esc(c.labels[k]),
              num(reward(k), 4),
              ...(rows.zero ? [k === "zero" ? "—" : delta(rows[k].versus_zero[d])] : []),
              ...(event ? [count(rows[k].events[d]), rows[k].clear[d] + " / " + c.visits] : []),
            ]),
            "Same starting conditions on " + name(body),
          ) +
          footnote(
            c.visits + " visits per row. " +
              (event ? "A clear visit lasts 20 seconds without a fall or crash. " : "This body has no failure counter. ") +
              (rows.expert ? "The reference script sees hidden state. " : "") +
              (body === "raw_drone"
                ? "Training includes this kind of flight. Zero commands still produce thrust."
                : body === "quad" ? "The four-rotor body has different dynamics and measurements. Zero commands still produce thrust." : ""),
          ),
      ) +
      (body === "raw_drone" ? flightTime(c.labels, d) : "") +
      group(
        "Which changes held up across training runs?",
        caption("These four comparisons use the same twelve training runs per method, with one vote per run. Changing the controls above leaves the registered comparisons unchanged.") +
          differences(criteria, c.tests) +
          footnote(
            "As a separate memory check, keeping the recurrent state across practice windows changed planar reward by " +
              delta(memory.gain) + " relative to clearing it. The paired 95% interval runs from " + band(memory) + ".",
          ),
      ) +
      group(
        "What happened away from flight practice?",
        caption("The first three scores use the project simulator. The last two give each task equal weight in a different simulator. Compare methods within each column.") +
          table(
            ["Training", "Six other bodies", "Four additional", "New goal", "14 outside tasks", "6 larger tasks"],
            [...family, "idle"].map((k) => [
              k === "idle" ? "Zero command" : esc(c.labels[k]),
              ...["other", "additional", "reversal"].map((m) => k === "idle" ? "—" : num(c.means[k][m], 4)),
              num(c.external.standard[k], 4),
              num(c.external.large[k], 4),
            ]),
            "Control on other bodies, after a hidden goal changes, and in a second simulator",
          ) +
          '<div class="more-notes">' +
          note("coverage", "All bodies and checks") +
          note("coverage-design", "What did each model practise?") +
          note("coverage-transfer", "Outside tasks") +
          note("anchors-design", "Zero and expert controls") +
          watch("r12-lag", "Fly against Long Changing", { delay: d * 40 }) +
          watch("r12-focus", "Fly against Lag", { delay: d * 40 }) +
          liveLink({ body: "hidden-slide", model: "r12-focus", reference: "r12-lag", seed: 1300000, stop: 1 }, "Watch the goal change") +
          "</div>",
      )
    );
  }

  function control() {
    const watchId = { physics: "r12-joint", adaptive: "r12-budget", direct: "r12-practiced" }[key];
    const diff = study.bodies.map((b) => ({ title: name(b), value: row.bodies[b] - rank.bodies[b] }));
    const counts = Object.keys(row.ordinary).map((b) => [
      esc(name(b)),
      count(row.ordinary[b]),
      count(rank.ordinary[b]),
      count(row.delayed_failures[b]),
      count(rank.delayed_failures[b]),
    ]);
    const extras = {
      early: "Reversed motors · 2 s",
      reversal: "Reversed goal · 10 s",
      moving: "Moving goal",
      long: "60 ms delay",
    };
    return (
      latestTrial() +
      feature(
        figureHead("How well does it steer?") +
          caption(
            `<strong>${policy[key]}</strong> against Rank, the earlier controller that scores a list of motor commands. Higher reward is better.`,
          ) +
          levels({ [key]: policy[key], rank: "Rank" }, post.records) +
          stats([
            ["Change", delta(t.gain)],
            ["Runs improved", t.positive + " / " + study.fits],
            ["Calls per 80 ms", num(row.calls, 2, false)],
          ]) +
          footnote(
            `95% paired interval ${band(t)}. ${t.passed ? "The mean reward comparison passed." : "The mean reward comparison did not pass."} Each of ${study.fits} training runs has eight starts per body and delay. We average seven bodies and both delays equally.`,
          ),
        `<h2>Try one run</h2><p>In the viewer you can compare real commands on the same body, with the same initial conditions.</p>
     <div class="more-notes">${watch(watchId, "Watch vs Rank in 3D", { reference: "r10-rank" })}${note("live", "Live guide")}</div>
     <h3>Can it take over?</h3><p>${checks.decision.against_rank ? "It cleared the checks against Rank. Separate testing is still needed." : "It missed at least one check against Rank."} Fit 460 remains the live default.</p>`,
      ) +
      feature(
        figureHead("Which bodies improved?") +
          bars(diff.slice(0, study.main.length), { label: "Primary reward change from Rank" }) +
          "<h3>Four additional bodies</h3>" +
          bars(diff.slice(study.main.length), { label: "Transfer reward change from Rank" }) +
          footnote("Change from Rank. Zero is a tie. The extra bodies have no weight in the primary comparison."),
        `<h2>When the rules change</h2><p>An inverted motor changes how to move. A reversed goal changes where to go. The agent receives no signal announcing either change.</p>` +
          bars(
            Object.entries(extras).map(([k, title]) => ({ title, value: checks.changes[k] })),
            { label: "Change from Rank after an intervention" },
          ) +
          footnote(
            "These changes in reward use separate simulator tests. The motor test covers two seconds after the switch. The hidden goal test covers ten.",
          ),
      ) +
      group(
        "Falls and crashes",
        caption(
          "Events across all 20-second visits at each motor delay. One body can fail repeatedly. Lower is better.",
        ) +
          table(
            ["Body", "Selected · 0 ms", "Rank · 0 ms", "Selected · 40 ms", "Rank · 40 ms"],
            counts,
            "Simulator failure counts by motor delay",
          ) +
          footnote(
            `Failures are checked separately from reward. ${checks.decision.increased.length ? "More failures with ordinary motors on " + checks.decision.increased.map((b) => esc(name(b))).join(", ") + "." : "No increase on the three ordinary failure counters."}`,
          ),
      ) +
      (study.coverage ? '<div class="more-notes">' + link("research?group=loop&topic=coverage", "Compare flight, crashes and older skills") + "</div>" : "") +
      installed() +
      endurance()
    );
  }

  function equalBudget() {
    const matched = study.external?.equal;
    if (!matched) return "";
    const { records, tests } = matched;
    const equal = tests["equal-direct"];
    const more = tests["physics-equal"];
    const sorted = [...equal.blocks].sort((a, b) => a - b);
    const middle = sorted.length / 2;
    const median = (sorted[middle - 1] + sorted[middle]) / 2;
    return group(
      "Can physics replace some goal practice?",
      caption(
        "Both methods use 9,216 updates, including 3,072 of online practice. Physics first replaces the initial 2,048 goal updates with prediction under random commands.",
      ) +
        levels({ direct: "Goals first", equal: "Physics first" }, records) +
        stats([
          ["Mean gain", delta(equal.gain)],
          ["Median gain", delta(median)],
          ["Runs improved", equal.positive + " / " + equal.blocks.length],
        ]) +
        footnote(
          "95% paired interval " +
            band(equal) +
            ". Adding the 2,048 goal updates back gave a further " +
            num(more.gain, 4) +
            " on average (" +
            band(more) +
            "). Prediction uses more work per update. The two goal schedules also end at different learning rates.",
        ) +
        "<details><summary>Compare the paired runs</summary>" +
        bars(
          equal.blocks.map((value, i) => ({ title: "Run " + (i + 1), value })),
          { label: "Change in reward from replacing goal updates with physics" },
        ) +
        table(
          ["Run", "Goals first", "Physics first", "Change"],
          equal.blocks.map((v, i) => [
            String(i + 1),
            num(records.direct.blocks[i], 4),
            num(records.equal.blocks[i], 4),
            num(v, 4),
          ]),
          "Full-rate control, equal numbers of updates",
        ) +
        '</details><div class="more-notes">' +
        note("equal-design", "Training details") +
        link("research?group=loop&topic=transfer", "Check transfer to a second simulator") +
        "</div>",
    );
  }

  function training() {
    const base = study.stages;
    return (
      feature(
        figureHead("What does physics practice buy?") +
          caption(
            "First the network predicts what random commands will do. Then it learns to steer. All weights can change throughout both phases.",
          ) +
          levels({ direct: "Goals only", matched: "Equal updates", longer: "Equal goal practice" }, base.records) +
          footnote(
            "Goals only uses 6,144 updates. Equal updates replaces the first 2,048 with prediction. Equal goal practice adds 2,048 prediction updates before all 6,144 goal updates. Compute per update differs.",
          ),
        `<h2>${count(study.parameters)} weights</h2><p>Every sensor and motor pair shares the same update. The hidden state changes during a visit. The weights stay fixed.</p><p>Learning from recent observations lasts until restart. Lifelong learning remains open.</p>` +
          `<div class="more-notes">${watch("r12-physics", "Compare in 3D")}${note("pretraining-design", "Training design")}</div>`,
      ) +
      group(
        "Before online practice",
        differences({ matched: "Equal updates − goals only", longer: "Equal goal practice − goals only" }, base.tests),
      ) +
      group(
        "After 3,072 online practice updates",
        caption(
          "Both models learn from consequences while their earlier commands are still taking effect. Physics starts with 2,048 additional prediction updates. The other rows use Rank as a reference.",
        ) +
          differences(
            {
              "physics-direct": "Physics − direct",
              physics: "Physics − Rank",
              direct: "Direct − Rank",
              adaptive: "Requests − Rank",
            },
            post.tests,
          ),
      ) +
      equalBudget() +
      learningWeights() +
      learningTime() +
      motorUpdates("teaching") +
      group(
        "What changed when we added fresh readings?",
        caption(
          "In a separate study the network first learned to act directly. Stream continued training with an optional reading halfway through each cycle.",
        ) +
          levels(
            { rank: "Rank", single: "Single pass", stream: "Stream requests", full: "Stream every packet" },
            study.primary.records,
          ) +
          footnote(
            "The same Stream weights produce the last two rows. All three studies use separate test starts. Compare within each study.",
          ),
      ) +
      (study.motor_noise
        ? group(
            "How does the network tell the motors apart?",
            caption(
              "Motor wires have no names. Each gets a random number. With identical histories and inputs the mathematics gives identical commands. On the four-motor drone, tiny rounding differences could grow over time.",
            ) +
              table(
                ["Training", "Usual · 80 ms", "40 ms", "160 ms", "Fixed per motor", "Zero", "Same for all"],
                Object.entries({ direct: "Direct", physics: "Physics", mixed: "Mixed" }).map(([k, name]) => [
                  name,
                  ...["usual", "fast", "slow", "fixed", "zero", "shared"].map((m) => num(study.motor_noise[k][m], 4)),
                ]),
                "Average reward when changing only the random inputs",
              ) +
              footnote(
                "Every controller still acts on fresh readings every 40 ms. Each column changes only how the random values arrive. These are exploratory tests on the seven main bodies.",
              ) +
              '<div class="more-notes">' +
              note("motor-noise", "Single and multiple motors") +
              note("numerics", "Effect of numerical precision") +
              "</div>",
          )
        : "")
    );
  }

  function learningTime() {
    const d = study.temporal;
    if (!d) return "";
    const steps = { uniform: "Initial", first: "First 64 updates", last: "Last 64 updates", overall: "Whole run" };
    const methods = {
      parent: "Starting weights",
      motor: "Steering only",
      short: "160 ms",
      long: "1.28 s",
      uniform: "All spans equally",
      learned: "Learned spans",
      mean: "Fixed at learned mean",
      shuffled: "Shuffled",
    };
    const step = valid(filters.durationStage, Object.keys(steps), "last");
    const chosen = d.terms[step];
    const bands = Array.from({ length: 8 }, (_, j) => {
      const value = chosen.impulse.slice(4 * j, 4 * j + 4).reduce((a, b) => a + b, 0);
      return { title: j * 160 + "–" + (j + 1) * 160 + " ms", value, text: percent(value) };
    });
    return group(
      "How far ahead should the forecast look?",
      caption(
        "The network still makes one forecast per command. During training we let later steering adjust how much each of 32 possible durations matters.",
      ) +
        table(
          ["Training", "Main bodies", "Extra bodies"],
          Object.entries(methods).map(([k, label]) => [
            label,
            num(d.records[k].mean, 4),
            num(d.records[k].transfer, 4),
          ]),
          "Steering after changing the duration of a forecast",
        ) +
        '<div class="toolbar research-tools loop-tools">' +
        select("durationStage", "Show weights from", steps, step) +
        "</div>" +
        bars(bands, {
          signed: false,
          limit: 1,
          label: "Share of the predicted value that comes from each part of the future",
        }) +
        footnote(
          "Mean prediction span " +
            num(chosen.duration_ms, 0, false) +
            " ms. Each prediction averages rewards from now to its endpoint. Earlier rewards count toward more of those averages. The chart shows the resulting share of each time window.",
        ) +
        caption(
          "The optimizer learns these weights across training. A different horizon for every live decision remains an open question.",
        ) +
        '<div class="more-notes">' +
        note("temporal", "Paired scores and uncertainty") +
        note("temporal-design", "How the time weights are learned") +
        "</div>",
    );
  }

  function learningWeights() {
    const data = study.teaching;
    if (!data) return "";
    const controls = { equal: "Equal", motor: "Motor only", mean: "Mean", shuffled: "Shuffled", parent: "Parent" };
    const labels = { learned: "Learned", ...controls };
    return group(
      "Can the next batch teach us what to predict?",
      caption(
        "Each update can change how much the model practices movement, differences between actions and the other forecasts. The next batch’s steering reward supplies the teaching signal. All six controllers use the same network design.",
      ) +
        table(
          ["Training", "Seven bodies", "Four more", "Motion error", "Learned − row", "Wins in 12"],
          Object.entries(labels).map(([k, name]) => {
            const v = data.records[k];
            const d = data.tests[k]?.mean;
            return [
              name,
              num(v.mean, 4),
              num(v.transfer, 4),
              num(v.motion, 5, false),
              d ? num(d.gain, 4) : "—",
              d ? String(d.positive) : "—",
            ];
          }),
          "Real reward, prediction error and paired differences on seven bodies",
        ) +
        footnote(
          "Equal keeps all three multipliers at one. Motor only trains on return. Mean and Shuffled reuse the learned schedule from the same run. Parent has no further training. Wins count positive differences in reward on the seven main bodies.",
        ) +
        table(
          ["Multiplier", "First 64 updates", "Last 64 updates", "Overall"],
          Object.entries({ motion: "Movement", gap: "Action differences", other: "Other predictions" }).map(
            ([k, label]) => [label, ...["first", "last", "mean"].map((column) => num(data.terms[k][column], 3, false))],
          ),
          "Training multipliers averaged across twelve runs",
        ) +
        footnote(
          "Action differences already carry a factor of 64. Each learned multiplier affects training only. This experiment chooses how much to practice three existing questions.",
        ) +
        '<div class="more-notes">' +
        note("teaching-design", "How the update works") +
        note("teaching", "Training and decision results") +
        "</div>",
    );
  }

  function sameWeights(series, labels) {
    const records = study.followthrough?.[series];
    if (!records) return "";
    return group(
      "What does an extra call buy?",
      caption(
        "During an 80 ms interval the network can hold its first command, update privately at 40 ms, or update with a fresh measurement. The weights and physical time stay the same.",
      ) +
        table(
          ["Training", "Hold", "Private", "Fresh", "Extra call", "New information", "Response", "Recovery"],
          Object.entries(labels).map(([k, title]) => {
            const v = records[k];
            return [
              esc(title),
              num(v.once, 4),
              num(v.private, 4),
              num(v.fresh, 4),
              delta(v.private - v.once),
              delta(v.fresh - v.private),
              delta(v.response),
              num(v.recovery, 4),
            ];
          }),
          "One or two calls with the same weights and recovery on unfamiliar cables",
        ) +
        footnote(
          "A private call can revise the command before another reading. The last two columns come from a separate disturbance test. Response measures the benefit of reacting to a shove. Recovery is the reward over 960 ms after the hidden target becomes visible again.",
        ) +
        note("followthrough", "Paired intervals and failures"),
    );
  }

  function retention() {
    const w=study.warmup;
    const stages={warm:"First 512 goal updates",goals:"After 6,144 goal updates",online:"After online practice"};
    const stage=valid(filters.checkpoint,Object.keys(stages),"online");
    const metrics={
      main:"Reward on seven bodies",
      additional:"Reward on four additional bodies",
      failures:"Failures on three bodies",
      motion:"Movement error",
      reward:"Reward prediction error",
      order:"Ordering of action pairs",
      choice:"Following the highest forecast",
    };
    const metric=valid(filters.retained,Object.keys(metrics),"main");
    const lower=["failures","motion","reward"].includes(metric);
    const show=x=> metric==="order" ? percent(x) : metric==="failures" ? count(x) : num(x, metric==="choice" ? 6 : 4, !lower);
    const hints={
      failures:"We count every loss of control on raw drone, cartpole and quad, including repeated events in the same visit. Both motor delays are included.",
      motion:"The original physics checkpoint scored "+show(w.physics.motion)+". Every model predicts the same sensor changes on an unfamiliar cable given identical motor commands.",
      reward:"The original physics checkpoint scored "+show(w.physics.reward)+". Every model predicts the same feedback on an unfamiliar cable given identical motor commands.",
      order:"On identical histories, which command produces more reward over 160 ms? Larger differences count more. This comparison uses zero motor delay.",
      choice:"This diagnostic replaces the sent command with the highest of seven forecasts for 160 ms without motor delay. Zero means the substitution broke even. The live controller sends its own command directly.",
    };
    const scores=w.stages[stage];
    const labels=w.labels;
    const entries=Object.entries(labels);
    return feature(
      figureHead("What survives the next phase of training?")+
      caption("Six schedules start with identical physics weights. Switch the checkpoint to follow each skill through training.")+
      '<div class="toolbar research-tools loop-tools">'+select("checkpoint","Checkpoint",stages,stage)+select("retained","Measure",metrics,metric)+"</div>"+
      bars(entries.map(([k,title])=>({title,value:scores[k][metric],text:show(scores[k][metric])})),{label:metrics[metric]})+
      footnote((lower?"Lower is better. ":"Higher is better. ")+(hints[metric]??"The first two checkpoints act every 80 ms. After online practice, the network can act every 40 ms. Compare schedules at the same checkpoint.")),
      '<h2>129 weights can move first</h2><p>Motor warm-up lets the output that drives the motors learn for 512 steps while protecting the other 101,511 parameters. Gradual release increases their learning rate over 1,024 steps.</p>'+
      '<p>Both rehearsal schedules add trajectories with random motor commands after step 512. They require extra computation. All six schedules finish with the same online practice.</p>'+
      '<div class="more-notes">'+note("warmup-design","What changes")+note("warm-measurements","How we tested it")+"</div>",
    )+
    group("Did the warm-up help steering?",
      caption("Final reward over twelve paired training runs. Within each row, both versions received the same amount of physics practice.")+
      differences({"freeze-joint":"Warm-up − immediate joint","rehearse-joint_rehearse":"Same comparison with rehearsal"},w.tests,12)+
      '<h3>Transfer to another simulator</h3>'+
      table(["Training","14 tasks","6 larger tasks"],entries.map(([k,title])=>[title,num(w.transfer[k].standard,4),num(w.transfer[k].large,4)]),"Mean native reward over domains")+
      footnote("The other simulator has its own reward scale. Only the final controllers ran these tasks.")+
      '<div class="more-notes">'+note("warmup","All six schedules")+note("warm-transfer","Every transfer task")+"</div>")+
    stability();
  }

  function stability() {
    if (!study.stability) return "";
    const choices={duration_fixed:"Long vs Long Mixed · viewer",frequency_fixed:"20% vs 60% changes · viewer",duration:"Longer training · all runs",frequency:"More changes · all runs"};
    const which=valid(filters.stabilitySet,Object.keys(choices),"duration_fixed");
    const s=study.stability[which];
    const labels={short:"Original",long:"Long",long_visible:"Long Visible",long_mixed:"Long Mixed",long_changing:"Long Changing"};
    const fixed=which.endsWith("_fixed");
    const variation=which.startsWith("frequency");
    const pair=variation?"long_changing-long_mixed":"long_mixed-long";
    const [a,b]=pair.split("-");
    const change=s.changes[pair];
    const both=(v,key)=>count(v.ordinary[key]+v.delayed_failures[key]);
    return group("Do the models lose control more often?",
      caption("A controller can earn more reward and still fail more often. Each row totals the same number of 20-second visits at both delays. One visit can contain several failures.")+
      '<div class="toolbar research-tools loop-tools">'+select("stabilitySet","Compare",choices,which)+"</div>"+
      table(["Controller","Raw drone","Cartpole","Quad","Total","Reward¹"], Object.entries(s.records).map(([k,row])=>[labels[k],both(row,"raw_drone"),both(row,"cartpole"),both(row,"quad"),count(row.total),num(row.primary,4)]),"Failures at both motor delays and mean reward")+
      footnote("¹ Reward covers seven bodies. The three bodies with failure counts have 576 visits in total per controller. "+(fixed?"One checkpoint per controller, with uncertainty across starting conditions.":"Twelve independently trained controllers per method, each on eight starting conditions."))+
      '<p><strong>'+labels[a]+" − "+labels[b]+"</strong> · "+num(change.total.gain,4)+" failures per visit, 95% interval "+band(change.total)+". Primary reward changed by "+num(change.primary.gain,4)+".</p>"+
      '<div class="more-notes">'+note("stability","Failures by body and delay")+note("stability-design","Counting rules")+
      (variation ? liveLink({body:"hidden-contact",model:"r12-long-changing",reference:"r12-long-mixed",seed:1120005,stop:1},"Compare after a collision") : liveLink({body:"cartpole",model:"r12-long-mixed",reference:"r12-long",seed:1090000,stop:1},"Check a matching start"))+"</div>");
  }

  function durationComparison() {
    const choices = { duration: "Visible goals vs 20% changes", frequency: "20% vs 60% changes" };
    const experiment = study.frequency ? valid(filters.goalPractice, Object.keys(choices), "duration") : "duration";
    const followup = experiment === "frequency";
    const d = study[experiment];
    if (!d) return "";
    const names = { rank: "Rank", short: "Original", long: "Longer", short_visible: "Original + visible", short_mixed: "Original + mixed", long_visible: "Longer + visible", long_mixed: "Longer + mixed", mixed: "Installed Mixed", fit460: "Fit 460", short_changing:"Original + frequent", long_changing:"Longer + frequent", changing:"Installed Changing" };
    const target = followup ? "long_changing" : "long_mixed";
    const tests = followup ? {versus_short:"Ordinary vs original + frequent",versus_mixed:"Reversal vs longer + mixed",versus_rank:"Ordinary vs Rank",reversal_rank:"Reversal vs Rank"} : {versus_short:"Ordinary vs original + mixed",versus_visible:"Reversal vs longer + visible",versus_rank:"Ordinary vs Rank"};
    const tasks = { ordinary: "Seven main bodies", reversal: "After the hidden reversal", previous: "Stale feedback after reversal", additional: "Four more bodies", standard: "Second simulator · 14 tasks", large: "Second simulator · 6 larger tasks" };
    const metric = valid(filters.growth, Object.keys(tasks), "ordinary");
    const entries = Object.entries(d.records).filter(([, row]) => Number.isFinite(row[metric]));
    const yes = (pass) => pass ? "passed" : "missed";
    return group(
      "Can one controller keep both improvements?",
      caption(followup ? "The first longer-trained Mixed file lost to Rank after a reversal. We tested the same training with three in five lives containing a hidden change, up from one in five. This follow-up uses fresh starts." : "We repeated the comparison over twelve training runs. We took both the original and the longer-trained model and gave each the same amount of extra practice. Visible keeps the goal aligned with the sensor readings. Mixed includes hidden changes in one life out of five.") +
      '<div class="toolbar research-tools loop-tools">' + (study.frequency ? select("goalPractice","Goal practice",choices,experiment) : "") + select("growth", "Test", tasks, metric) + "</div>" +
      bars(entries.map(([k, row]) => ({title:names[k], value:row[metric], text:num(row[metric], 4)})), {label:tasks[metric]}) +
      footnote(metric === "standard" || metric === "large" ? "The six networks use the same files on these tasks. The scale of reward differs across simulators. Rank was outside this paired comparison." :
        metric === "previous" ? "After the goal changes, we keep telling the network how well it met the previous goal. We still score it on the new goal." :
        "Each run includes eight fresh starts. The reversal score covers the ten seconds following the change.") +
      differences(tests, d.tests, 12) +
      '<h3>Which file can I try?</h3>' +
      caption("The live viewer uses the first training seed. We checked these specific files on 96 separate starts. " + names[target] + " " + yes(d.fixedPass) + " the fixed-file checks and " + yes(d.acrossRuns) + " the checks against Rank across training runs.") +
      table(["File", "Ordinary", "After reversal"], Object.entries(d.installed).map(([k,row]) => [names[k],num(row.ordinary,4),num(row.reversal,4)]), "Exact viewer checkpoints on separate simulator starts") +
      '<div class="more-notes">' + watch("r12-long", "Compare training duration") +
      liveLink({body:"hidden-slide", model: followup ? "r12-long-changing" : "r12-long-mixed",reference:"previous",seed:followup ? 1120000 : 1090000,stop:1}, "Change the goal") +
      note(experiment,"All training runs") + note(experiment+"-transfer","Other bodies") + note(experiment+"-fixed","Viewer checks") + "</div>",
    );
  }

  function readingTimeline(d, keys, names) {
    const options = Object.fromEntries(keys.filter((k) => k !== "longer").map((k) => [k, names[k]]));
    const k = valid(filters.clockChoice, Object.keys(options), "expanded");
    const series = [d.timeline.longer, d.timeline[k]];
    const points = (values) =>
      values.map((value, i) => {
        const y = (192 - 184 * value).toFixed(3);
        return (i * 32) + "," + y + " " + Math.min((i + 1) * 32, 250) + "," + y;
      }).join(" ");
    return (
      "<h3>Does it keep asking for readings?</h3>" +
      caption("The shading marks the original 2.56-second training visit inside a 20-second test on the seven main bodies.") +
      select("clockChoice", "Compare with longer training at width 128", options, k) +
      `<div class="loop-trace">
        <div class="loop-readings"><strong>First → last interval group</strong>
          <span>Longer <b>${percent(series[0][0])} → ${percent(series[0].at(-1))}</b></span>
          <span>${esc(names[k])} <b>${percent(series[1][0])} → ${percent(series[1].at(-1))}</b></span>
        </div>
        <div class="loop-plot">
          <div class="loop-scale" aria-hidden="true"><span>100%</span><span>50%</span><span>0%</span></div>
          <svg viewBox="0 0 250 200" preserveAspectRatio="none" role="img" aria-label="Fraction of midpoint readings requested in consecutive groups of 32 intervals. Exact values follow.">
            <rect x="0" y="0" width="32" height="200" fill="var(--green-soft)"/>
            <path d="M0 100H250" stroke="var(--muted)" stroke-opacity="0.5" vector-effect="non-scaling-stroke"/>
            <polyline points="${points(series[0])}" stroke="var(--green)" stroke-width="2.6" fill="none" vector-effect="non-scaling-stroke"/>
            <polyline points="${points(series[1])}" stroke="var(--amber)" stroke-dasharray="5 4" stroke-width="2" fill="none" vector-effect="non-scaling-stroke"/>
          </svg>
        </div>
        <div class="loop-axis"><span>0 s</span><span>10 s</span><span>20 s</span></div>
      </div>` +
      footnote("Each step covers 32 opportunities for a reading, with 26 in the last step. A change over time could reflect the states the controller visits.") +
      "<details><summary>Requests by interval</summary>" +
      table(["Intervals", "Longer", names[k]], series[0].map((x,i) => [String(i*32+1) + "–" + Math.min(250,(i+1)*32), percent(x), percent(series[1][i])]), "Midpoint requests on seven bodies") +
      "</details>"
    );
  }

  function practiceLength(keys, names) {
    if (!study.practiceLength) return "";
    const groups = { all: "All generated worlds", stationary: "No continuous target drift", stabilize: "Stabilization only" };
    const subset = valid(filters.practiceWorlds, Object.keys(groups), "all");
    const metric = valid(filters.practiceMetric, ["reward", "requests"], "reward");
    const fmt = metric === "reward" ? (v) => num(v, 5) : percent;
    const policies = keys.filter((k) => study.practiceLength[k]);
    const late = study.laterReadings?.[subset];
    return (
      "<h3>What if the training worlds keep running?</h3>" +
      caption("We kept the same physics, weights and memories past the usual 2.56 seconds. Each model saw the same 3,840 starting worlds. We checked every initial reward and request against a separate short visit.") +
      '<div class="toolbar research-tools loop-tools">' +
      select("practiceWorlds", "Generated worlds", groups, subset) +
      select("practiceMetric", "Show", {reward: "Physical reward", requests: "Requests per opportunity"}, metric) +
      "</div>" +
      table(["Training", "First 2.56 s", "Full 20 s", "Last 10 s"], policies.map((k) => {
        const values = study.practiceLength[k][subset][metric];
        return [names[k], fmt(values.prefix), fmt(values.full), fmt(values.late)];
      }), "Continuing the training worlds") +
      footnote("Six of the eight paired runs suggested this check. Later states can be harder, and we scheduled no extra goal changes. A change in requests alone cannot tell us why performance changed.") +
      (late && metric === "reward" ?
        "<h3>Would more readings help later?</h3>" +
        caption("For the two original models we kept the first 2.56 seconds exactly the same. From then on we allowed every midpoint or skipped them all. The table shows reward over the last ten seconds. With zero commands from the start, the same worlds scored " + num(late.idle,5) + ".") +
        table(["Training","Requested","Always after","Once after"], ["longer","expanded"].map((k) => [names[k], ...["requested","always","once"].map((arm) => num(late[k][arm], 5))]), "Effect of the later reading schedule") +
        footnote("More readings also allow more computation and earlier motor changes. This test combines those effects.") +
        note("later-readings","Reading intervention") : "") +
      '<div class="more-notes">' + note("practice-length", "Full time course") + note("practice-length-design", "How we continued each life") + "</div>"
    );
  }

  function continuity() {
    const d = study.continuity;
    if (!d) return "";
    return group("What should carry over during practice?",
      caption("Long visits let the learner encounter older memories and the physical consequences of earlier decisions. We varied those two things separately. Every model began the final test with empty memory and ran without interruption.") +
      table(["Practice", "First 20 s", "Full visit", "Last half", "Extra bodies"], ["s64","hold","clear","s4096","exchange"].map(k => [
        d.labels[k], ...["early","mean","late","extra"].map(f=>num(d.scores[k][f],4))
      ]),"Separating physical and recurrent training history") +
      footnote("Carry memory resets the body and previous readings every 2.56 seconds. Carry body clears only the neural state. Long keeps both. Exchange takes memory from another body at each restart. Short starts over each time.") +
      differences(d.comparisons,d.tests,8) +
      footnote("The memory and physical effects average across both settings of the other factor. Short and Long reuse the lifetime study controls, so the two experiments share evidence.") +
      '<div class="more-notes">' + note("continuity","All five treatments") + note("continuity-design","How we matched the controls") + "</div>");
  }

  function olderMemory() {
    const d = study.historyProbe;
    if (!d) return "";
    const models = { longer: "Longer", expanded: "Wider + longer" };
    const sets = { main: "Seven main bodies", extra: "Four additional bodies" };
    const fields = { mean: "Next 20 seconds", prefix: "First 2.56 seconds", late: "Last ten seconds", requests: "Midpoint requests", crashes: "New crashes" };
    const model = valid(filters.historyModel, Object.keys(models), "expanded");
    const suite = valid(filters.historySet,Object.keys(sets),"main");
    const m = valid(filters.historyMetric, Object.keys(fields), "mean");
    const rows = d.records[model][suite];
    const show = (x) => m === "requests" ? percent(x) : num(x,4,m !== "crashes");
    return group("Does older memory help the next twenty seconds?",
      caption("At each age we made three copies of the same situation. Full kept all memory. Empty cleared it once. Recent rebuilt it from the previous 2.56 seconds of actual inputs and commands. All three kept the same body, pending command and random draws.") +
      '<div class="toolbar research-tools loop-tools">' +
      select("historyModel","Original model",models,model) +
      select("historySet","Test on",sets,suite) +
      select("historyMetric","Measure",fields,m) +
      "</div>" +
      table(["Age at start","Full","Empty","Recent"],d.age.map((age,j)=>[
        age + " s",...["actual","empty","recent"].map((arm)=>show(rows[arm][m][j]))
      ]),"Frozen controller after one change of memory") +
      footnote("At the first age, Recent reconstructs the visit from birth and must match Full exactly. At later ages, the physical state and recent commands can still carry older information. We never clear memory on a schedule in the live controller.") +
      '<div class="more-notes">' + note("history","Paired differences") + note("history-design","How the copies work") + "</div>");
  }

  function lifetimes() {
    const { names: labels, records, seconds, tests } = study.lifetime;
    const cases = Object.keys(labels);
    const groups = Object.fromEntries(Object.keys(records.s64.groups).map((b) => [
      b, b === "main" ? "Seven main bodies" : b === "extra" ? "Four additional bodies" : name(b),
    ]));
    const metrics = { reward: "Mean reward", calls: "Midpoint requests", crashes: "Crashes per minute" };
    const chosen = valid(filters.lifePractice, cases, "varied");
    const others = Object.fromEntries(Object.entries(labels).filter(([k]) => k !== chosen));
    const control = valid(filters.lifeReference, Object.keys(others), chosen === "s64" ? "expanded" : "s64");
    const body = valid(filters.lifeBody, Object.keys(groups), "main");
    const metric = valid(filters.lifeMetric, Object.keys(metrics), "reward");
    const fmt = (v) => metric === "calls" ? percent(v) : num(v, metric === "reward" ? 4 : 2, metric === "reward");
    const values = (k) => records[k].groups[body][metric].map((v,i) => metric === "crashes" ? v * 60 / seconds[i] : v);
    const [a,b] = [values(chosen), values(control)];
    const all = [...a,...b];
    const bottom = Math.floor(Math.min(...all) * 20) / 20;
    const top = Math.max(bottom + .05, Math.ceil(Math.max(...all) * 20) / 20);
    const horizontal = (i) => 800 * Math.log2(seconds[i]/seconds[0]) / Math.log2(seconds.at(-1)/seconds[0]);
    const vertical = (v) => 196 - 192*(v-bottom)/(top-bottom);
    const points = (line) => line.map((v,i) => horizontal(i) + "," + vertical(v)).join(" ");
    const axis = (v) => metric === "calls" ? num(v*100,0,false)+"%" : num(v,2,false);
    const chart = `<div class="loop-trace loop-life">
       <div class="loop-readings"><strong>${metrics[metric]}</strong>
         <span>${esc(labels[chosen])} <b>${fmt(a.at(-1))}</b></span>
         <span>${esc(labels[control])} <b>${fmt(b.at(-1))}</b></span>
       </div>
       <div class="loop-plot">
         <div class="loop-scale" aria-hidden="true"><span>${axis(top)}</span><span>${axis(bottom)}</span></div>
         <svg viewBox="0 0 800 200" preserveAspectRatio="none" role="img" aria-label="Cumulative ${esc(metrics[metric].toLowerCase())} over 655.36 seconds. The shaded period exceeds the longest training life. Exact values follow.">
           <rect x="600" y="0" width="200" height="200" fill="var(--green-soft)"/>
           <path d="${seconds.map((_,i) => "M"+horizontal(i)+" 0v200").join(" ")}" stroke="var(--line)" vector-effect="non-scaling-stroke" />
           <polyline points="${points(a)}" stroke="var(--green)" stroke-width="2.6" fill="none" vector-effect="non-scaling-stroke"/>
           <polyline points="${points(b)}" stroke="var(--amber)" stroke-dasharray="5 4" stroke-width="2.2" fill="none" vector-effect="non-scaling-stroke"/>
         </svg>
       </div>
       <div class="loop-axis"><span>2.56 s</span><span>40.96 s</span><span>655.36 s</span></div>
     </div>`;
    const passed = Object.keys(tests).filter((k) => tests[k].passed);
    return group(
      "Can it keep going for eleven minutes?",
      caption("We varied how long the same wide controller could practice before starting over. Each run saw the same bodies, external events and 175 hours of simulated experience. During testing its memory stayed active for 655.36 seconds, four times the longest training life.") +
      '<div class="toolbar research-tools loop-tools">' +
      select("lifePractice","Practice length",labels,chosen) +
      select("lifeReference","Compare with",others,control) +
      select("lifeBody","Test on",groups,body) +
      select("lifeMetric","Show",metrics,metric) +
      "</div>" +
      chart +
      footnote("Each point averages from the start. Equal distances on the time axis mark equal multiples of time. Shading begins at 163.84 seconds, the longest life in training. The legend shows final averages.") +
      table(["Elapsed",labels[chosen],labels[control]], seconds.map((s,i) => [s + " s",fmt(a[i]),fmt(b[i])]),"Two practice schedules on " + groups[body]) +
      caption("Longer is the original smaller model. Wider + longer is the unchanged parent of all five continuations. Mixed lengths divides practice time equally across the four durations.")
    ) + group(
      "Which changes held up across runs?",
      caption((passed.length ? "Practice schedules that passed included " + passed.map((k) => esc(labels[k])).join(", ") + "." : "No longer schedule passed all three statistical checks.") + " The planned test compares each row with 2.56 seconds of practice on the seven main bodies, across eight independent runs. It always uses full-visit reward.") +
      differences(Object.fromEntries(Object.keys(tests).map((k) => [k,labels[k]])), tests, 8) +
      footnote("A pass requires a positive mean difference, a 95% interval above zero and an adjusted p below 0.05. Resetting both body and memory means this experiment cannot isolate memory alone.") +
      "<h3>What transferred?</h3>" +
      table(["Practice", "Last half", "Extra bodies","14 tasks","6 larger tasks"], cases.map((k) => {
        const r = records[k];
        return [labels[k],num(r.groups.main.late,4),num(r.groups.extra.reward.at(-1),4),num(r.transfer.standard,4),num(r.transfer.large,4)];
      }), "Sustained control and independent physics") +
      footnote("Last half covers the final 327.68 seconds on seven main bodies. Extra bodies use the entire visit. The two task suites use their own eight-second rewards in a separate simulator. Compare models within one column.") +
      '<div class="more-notes">' + note("lifetime","All lifetime measurements") + note("lifetime-design","How we matched experience") + link("research?group=loop&topic=scale&clockStudy=exposure","What changes with longer gradient credit?") + "</div>"
    ) + continuity() + olderMemory();
  }

  function cadence(labels, fits) {
    if (!study.cadence) return "";
    const studies = { cadence: "Network width", refit: "Online training settings", ...(study.exposure ? {exposure:"Time in each world"} : {}) };
    const which = study.refit ? valid(filters.clockStudy, Object.keys(studies), "cadence") : "cadence";
    const d = study[which];
    const refit = which === "refit";
    const exposure = which === "exposure";
    const keys = exposure ? ["longer","expanded","brief","cut","continuous"] : refit ? ["longer", "expanded", "half", "reliable", "both"] : ["baseline", "longer", "wider", "expanded"];
    const names = { ...labels, half: "Half rate", reliable: "Reliable readings", both: "Both", brief:"Short visits", cut:"Long visits, cut", continuous:"Long visits, full" };
    const menus = { mean: "Seven main bodies", transfer: "Four additional bodies" };
    const metric = valid(filters.readings, Object.keys(menus), "mean");
    const calls = metric === "mean" ? "calls" : "extra_calls";
    return group(
      "What if the network chooses when to read again?",
      caption(
        "Each controller sends a command immediately. It can ask for another reading 40 ms later. The same weights drive all four schedules on the same starts.",
      ) +
        (study.refit ? select("clockStudy", "Compare", studies, which) : "") +
        (refit ? caption("The wide models share the same starting weights. Half rate uses smaller learning steps. With reliable readings, every requested packet arrives during training, up from 80%. All requests are granted in the test.") : "") +
        (exposure ? caption("We gave the same wide model three kinds of extra training with equal numbers of steps. Short visits last 2.56 seconds. Both long visits last 10.24 seconds. Cut keeps the memory but stops learning signals from crossing each 2.56-second boundary. Full lets them cross.") : "") +
        select("readings", "Test on", menus, metric) +
        table(
          ["Training", "Requested", "Traded", "Always", "Once", "Calls"],
          keys.map((k) => [
            names[k],
            ...["requested", "traded", "always", "once"].map((arm) => num(d.records[k][arm][metric], 4)),
            num(d.records[k].requested[calls], 3, false),
          ]),
          "Reward and requested call count by training method",
        ) +
        footnote(
          "The last column counts average updates per 80 ms under Requested. Traded moves requests between lives, preserving each life’s total and the number at every instant. Always takes the extra reading every time. Once holds the first command for 80 ms.",
        ) +
        readingTimeline(d, keys, names) +
        "<h3>Seven main bodies</h3>" +
        caption(
          exposure ? "Only the two long visits match training worlds exactly. Both start from the same weights. The short visits cover four times as many starts." :
          refit ? "These five comparisons use the network’s own requests and fresh starts. Six earlier runs motivated this test." :
          "For the wider model with more training, trading moved " + percent(d.traded.expanded) +
            " of all midpoint decisions. We chose this follow-up after seeing four of the original runs and tested it on fresh starts.",
        ) +
        differences(
          exposure ? {
            age: "Long visits with cuts vs short visits",
            together: "Full long visits vs short visits",
            gradient: "Full long visits vs long visits with cuts",
            parent: "Full long visits vs the wide parent",
            smaller: "Full long visits vs the smaller model",
          } : refit ? {
            half: "Half rate vs wider + longer",
            reliable: "Reliable readings vs wider + longer",
            both: "Both vs wider + longer",
            smaller: "Both vs 4× experience at the original width",
            interaction: "Change in the half-rate gain with reliable delivery",
          } : {
            always: "Requested vs always, wider + longer",
            traded: "Requested vs traded, wider + longer",
            width: "Wider vs original width, more training and requested readings",
            interaction: "Change in width effect, requested vs always",
          },
          d.tests,
          fits,
        ) +
        '<div class="more-notes">' + note(which, "Every training run") + note(which + "-design", "How the schedules work") + "</div>" +
        practiceLength(keys, names),
    );
  }

  function scale() {
    const c = study.capacity;
    const labels = {
      baseline: "Original",
      longer: "4× experience",
      wider: "Wider network",
      retain: "Keep forecasting",
      expanded: "Wider + longer",
    };
    const keys = Object.keys(labels);
    const supported = Object.entries(c.tests)
      .filter(([, v]) => v.passed)
      .map(([k]) => labels[k]);
    return (
      feature(
        figureHead("What do more data and more parameters buy?") +
          caption(
            "Each network acts every 40 ms. We change one aspect of training at a time, then test more experience and more parameters together. Each comparison uses eight independent training runs.",
          ) +
          levels(labels, c.records) +
          footnote(
            "Mean reward on seven bodies, split evenly between ordinary and delayed motors. Both wider models have " +
              count(c.parameters.wider) +
              " parameters. The other three have " +
              count(c.parameters.baseline) +
              ".",
          ),
        `<h2>Which single changes helped?</h2><p>${supported.length ? esc(supported.join(", ")) + " met the criteria for higher reward." : "None of the single changes met all criteria for higher reward."}</p>
        <p>More experience means four times as many new lives and training updates. The wider model gets the original training duration. Keep forecasting continues to practice predicting outcomes while learning to act.</p>
        <div class="more-notes">${note("scaling", "All eight runs")}${note("capacity-design", "Design")}</div>`,
      ) +
      group(
        "Change from the original training",
        differences({ longer: labels.longer, wider: labels.wider, retain: labels.retain }, c.tests, c.fits) +
          footnote(
            "Each run contributes one paired difference. The sign tests account for three comparisons. This smaller study cannot qualify a replacement for the live default.",
          ),
      ) +
      group(
        "Does a wider network gain more from practice?",
        caption(
          "We added the combined test after seeing the first run. It has a separate correction for three comparisons.",
        ) +
          differences(
            {
              experience: "More training at width 256",
              width: "More parameters with 4× training",
              interaction: "Difference in training gains",
            },
            c.interactions,
            c.fits,
          ) +
          footnote(
            "The last row subtracts the gain from longer training at width 128 from that gain at width 256. A positive value means the wider model benefited more.",
          ),
      ) +
      cadence(labels, c.fits) +
      group(
        "Does the motion forecast survive goal training?",
        caption(
          "A lower motion error means the network can better predict what a random command does on unfamiliar cables. We measure the same cables twice, before and after the network practices goals.",
        ) +
          table(
            ["Training", "Initial error", "After goals", "Goal reward", "Online reward", "Four extra bodies"],
            keys.map((k) => {
              const v = c.training[k];
              return [
                labels[k],
                num(v.physics_error, 5, false),
                num(v.goal_error, 5, false),
                num(v.goals, 4),
                num(c.records[k].mean, 4),
                num(c.records[k].transfer, 4),
              ];
            }),
            "Motion prediction and control after each training stage",
          ) +
          footnote(
            "Goal reward uses the 80 ms controller. Online reward and the four extra bodies use the final model after 40 ms practice. These rewards are measured on different tasks from the motion errors.",
          ),
      ) +
      group(
        "Does it know which command will help?",
        caption(
          "All models see the same histories and estimate the effect of the same seven commands. The percentages weight larger reward differences more heavily.",
        ) +
          table(
            ["Training", "40 ms", "160 ms", "40 ms · delayed", "160 ms · delayed"],
            keys.map((k) => [labels[k], ...c.training[k].ordering.map((x) => (x === null ? "All tied" : percent(x)))]),
            "Correct command ordering on common trajectories",
          ) +
          footnote(
            "Time starts when the command is sent. With 40 ms of lag no command can affect the first 40 ms. These controllers trained on that short horizon.",
          ),
      ) +
      durationComparison() + sameWeights("capacity", labels)
    );
  }

  function purposeChange(labels, order) {
    const data = study.purposes;
    if (!data) return "";
    const targets = {
      seek: "Approach a point",
      reflect: "Approach its reflection",
      avoid: "Move away",
      ring: "Keep a distance",
      combined: "Approach and avoid",
    };
    const selected = valid(filters.purpose, Object.keys(targets), "avoid");
    const wrong = data.wrong[selected];
    return group(
      "What if only the purpose changes?",
      caption(
        "Each controller starts on the same body, with the same wiring and no task label. Only the score it receives changes. Pick one purpose and see how well each behavior serves it.",
      ) +
        select("purpose", "Score all visits for", targets, selected) +
        table(
          ["Controller", "Matching feedback", "Different feedback", "Muted", "Gain over muted"],
          order.map((k) => {
            const r = data.records[k];
            const own = r[selected][selected],
              mute = r.muted[selected];
            return [labels[k], num(own, 4), num(r[wrong][selected], 4), num(mute, 4), num(own - mute, 4)];
          }),
          "Reward on the same objective with three feedback streams",
        ) +
        footnote(
          "Different feedback rewards “" +
            targets[wrong] +
            "”. Muted sends zero. With the selected scoring rule, zero commands scored " +
            num(data.records.idle.muted[selected], 4) +
            " and random commands scored " +
            num(data.records.random.muted[selected], 4) +
            ". Compare within one purpose.",
        ) +
        (selected === "combined"
          ? table(
              ["Controller", "Both with combined feedback", "Both with approach feedback", "Difference"],
              order.map((k) => {
                const r = data.records[k];
                return [
                  labels[k],
                  percent(r.combined.both),
                  percent(r.seek.both),
                  num(100 * (r.combined.both - r.seek.both), 1) + " pp",
                ];
              }),
              "Time satisfying both distance limits at once",
            ) +
            footnote(
              "Both means within 0.6 of one point and at least 1.2 from the other. The score changes smoothly with distance. Time inside the limits can increase even if the score falls. Differences are percentage points.",
            )
          : "") +
        "<details><summary>What did the bodies do?</summary>" +
        table(
          [
            "Controller",
            "Distance to point",
            "Distance to reflection",
            "Radius error",
            "Both constraints",
            "Wall contact",
          ],
          order.map((k) => {
            const r = data.records[k][selected];
            return [
              labels[k],
              num(r.distance, 3, false),
              num(r.reflected_distance, 3, false),
              num(r.ring_error, 3, false),
              percent(r.both),
              percent(r.wall),
            ];
          }),
          "Measured behavior with matching feedback",
        ) +
        footnote(
          "Keep a distance rewards staying 0.75 units from the point. Both constraints counts frames within 0.6 units of that point and at least 1.2 units from its reflection. Moving away can earn reward at the wall.",
        ) +
        "</details>" +
        note("purposes", "Per-body results and paired uncertainty") +
        note("purposes-design", "Scoring rules"),
    );
  }

  function goals() {
    const g = study.utility;
    const labels = {
      rank: "Rank",
      parent: "Parent",
      visible: "Visible",
      fixed: "Fixed",
      changing: "Changing",
      mixed: "Mixed",
    };
    const keys = Object.keys(labels);
    const order = keys.filter((k) => k !== "rank");
    const measure = (key, kind = "reversal") => g[kind][key];
    const recovery = (key, kind) => measure(key, kind).true.last_ten;
    const tableOf = (ids, kind) =>
      table(
        ["Training", "Before", "Next 2 s", "Final 10 s", "Old feedback", "Benefit"],
        ids.map((k) => {
          const v = measure(k, kind);
          return [
            labels[k],
            num(v.true.before, 3),
            num(v.true.first_two, 3),
            num(v.true.last_ten, 3),
            num(v.previous.last_ten, 3),
            delta(v.difference.last_ten),
          ];
        }),
        "Recovery and the effect of truthful feedback",
      );
    const primary = g.tests["changing-visible"];
    const example = g.example;
    const families = { slide: "Slide", lattice: "Lattice", rotors: "Rotors", contact: "Contact" };
    const family = valid(filters.goalWorld, Object.keys(families), "slide");
    const controller = valid(filters.goalPolicy, keys, "changing");
    const hidden = (model, reference, title) =>
      liveLink({ body: "hidden-" + family, model, reference, seed: example.seed, stop: 1 }, title);
    const follow =
      controller === "rank"
        ? hidden("r12-changing", "r10-rank", "Watch Changing and Rank in 3D")
        : hidden("r12-" + controller, "previous", "Watch both feedback streams in 3D");
    const volatility = study.volatility;
    const schedules = { parent: "Parent", fixed: "Fixed", changing: "Changing", single: "Once", hazard: "Variable" };
    const changing = volatility
      ? group(
          "Can it adapt a second time?",
          caption(
            "During practice, Once gets one hidden change in each eligible life. Variable can get none or several. The average and the chance of a change at each event are the same.",
          ) +
            table(
              ["Training", "Stable", "One change", "Two changes", "Memory benefit after two", "Ordinary control"],
              Object.entries(schedules).map(([k, title]) => {
                const v = volatility.scores[k];
                return [
                  title,
                  ...[v.stable.mean, v.redraw.mean, v.repeated.mean, v.repeated.memory, volatility.records[k].mean].map(
                    (x) => num(x, 4),
                  ),
                ];
              }),
              "Reward over four seconds with stable and changing hidden goals",
            ) +
            footnote(
              "A change at ten seconds sets a new goal. The two-change condition also shifts the goal at five seconds. Memory benefit compares the intact model with a copy whose state was erased just before the new feedback. Ordinary control covers separate 20-second visits.",
            ) +
            differences(
              { repeated: "Two changes · Variable − Once", stable: "Stable · Variable − Once" },
              volatility.tests,
            ) +
            '<div class="more-notes">' +
            note("volatility", "Memory and native results") +
            note("volatility-design", "How the timing is matched") +
            "</div>",
        )
      : "";
    return (
      feature(
        figureHead("Can it discover a new goal from feedback?") +
          caption(
            "After ten seconds the best position reverses. The sensor readings give no warning. We score the next ten seconds on the new goal.",
          ) +
          bars(
            keys.map((k) => ({ title: labels[k], value: recovery(k) })),
            { label: "Simulator reward after a hidden goal reversal" },
          ) +
          footnote(
            `Changing versus Visible improved in ${primary.positive} of ${study.fits} new training runs. The mean difference was ${num(primary.gain, 4)} with a 95% interval of ${band(primary)}.`,
          ),
        `<h2>One change in training</h2><p>We start from the same pretrained parent in each run. Each continuation gets the same amount of practice on the same physical worlds.</p>
        <p><strong>Visible</strong> always rewards the apparent goal. <strong>Fixed</strong> moves it out of sight in 60% of training lives. <strong>Changing</strong> also moves that hidden goal again. <strong>Mixed</strong> reduces exposure from 60% to 20%.</p>
        <div class="more-notes">${watch("r12-changing", "Watch ordinary control in 3D")}${note("utility-design", "Training design")}${note("results", "Every test")}</div>`,
      ) +
      group(
        "Follow a single goal change",
        caption(
          "Both copies start from the same world. After ten seconds one still receives the old score. The plot always shows how well each is doing on the current goal.",
        ) +
          `<div class="toolbar research-tools loop-tools">${select("goalWorld", "World", families, family)}${select("goalPolicy", "Training", labels, controller)}</div>` +
          traceFigure(example.series[family][controller]) +
          '<div class="more-notes">' +
          follow +
          hidden("r12-changing", "r12-visible", "Compare Changing and Visible") +
          "</div>" +
          footnote(
            `Move the slider to inspect each 200 ms average. One recorded visit, seed ${example.seed}, using training run ${controller === "rank" ? example.rank : example.init}. The table below includes all runs.`,
          ),
      ) +
      group(
        "How much does truthful feedback help?",
        caption(
          "Both copies are measured against the changed goal. One receives a score for the old goal. Benefit compares the last ten seconds with correct and outdated feedback.",
        ) +
          tableOf(keys, "reversal") +
          "<h3>A new goal chosen independently</h3>" +
          tableOf(order, "cable") +
          footnote(
            "The second test uses new cable systems with five sensors and three motors. Each training block gets 256 of them. The preferred position changes independently of its starting value.",
          ),
      ) +
      group(
        "What happens to ordinary control?",
        caption(
          "The seven original bodies have their usual goals. Check control at both motor delays and count falls and crashes separately.",
        ) +
          table(
            ["Training", "0 ms", "40 ms", "All", "Failures · 0 ms", "Failures · 40 ms"],
            keys.map((k) => {
              const row = g.records[k];
              const totals = (v) => Object.values(v).reduce((a, b) => a + b, 0);
              return [
                labels[k],
                ...row.margins.map((x) => num(x, 4)),
                num(row.mean, 4),
                count(totals(row.ordinary)),
                count(totals(row.delayed_failures)),
              ];
            }),
            "Native reward and total counted failures",
          ) +
          footnote(
            "The mean gives equal weight to all seven bodies and both timings. Failure counts add the events on the raw drone, cartpole and quad. The decision to replace an installed model checks each body separately.",
          ),
      ) +
      group(
        "Which results held up across runs and live files?",
        caption(
          "The first two checks compare twelve independently trained networks with Rank. The file test repeats the exact viewer weights on new starts against Rank and Fit 460.",
        ) +
          table(
            ["Training", "Ordinary gain", "Runs won", "Protected tests", "Live file"],
            order.map((k) => {
              const check = g.ordinary[k];
              const status = (passed) => (passed ? "Passed" : "Missed");
              return [
                labels[k],
                status(check.passed),
                count(check.positive),
                status(g.guards[k].decision.against_rank),
                study.installed ? status(study.installed.both[k]) : "—",
              ];
            }),
            "Historical requirements by controller",
          ) +
          footnote(
            "The ordinary gains use a separate retrospective correction for the five comparisons. The protected tests cover both delays, failure counts and 21 other outcomes. Passing them cannot guarantee reliable transfer.",
          ),
      ) +
      group(
        "Six planned comparisons",
        differences(
          {
            "changing-visible": "Reversal · Changing − Visible",
            "changing-fixed": "Reversal · Changing − Fixed",
            "changing-rank": "Reversal · Changing − Rank",
            "mixed-visible": "Reversal · Mixed − Visible",
            feedback: "Feedback benefit · Changing − Visible",
            cable: "Cable · Changing − Visible",
          },
          g.tests,
        ),
      ) +
      changing +
      purposeChange(labels, order)
    );
  }

  function transfer() {
    const z = study.external;
    const rows = z.records;
    const labels = {
      idle: "Zero command",
      random: "Random",
      rank: "Rank",
      rank40: "Rank at 40 ms",
      direct: "Direct + practice",
      physics: "Physics + practice",
      parent: "Goal study parent",
      visible: "Visible",
      fixed: "Fixed",
      changing: "Changing",
      mixed: "Mixed",
    };
    const options = Object.fromEntries(Object.entries(labels).filter(([k]) => !["idle", "rank"].includes(k)));
    const domain = {
      acrobot: "Acrobot",
      ball_in_cup: "Ball in cup",
      cartpole: "Cartpole",
      finger: "Finger",
      pendulum: "Pendulum",
      point_mass: "Point mass",
      reacher: "Reacher",
    };
    const id = valid(filters.transferModel, Object.keys(options), "physics");
    const picked = rows[id];
    const comparisons = Object.fromEntries(
      Object.keys(z.tests).map((k) => [
        k,
        k
          .split("-")
          .map((x) => labels[x])
          .join(" − "),
      ]),
    );
    const names = { ...labels, equal: "Equal updates", affine: "Affine", sparse: "Sparse", varied: "Varied" };
    const diffName = (k) =>
      k
        .split("-")
        .map((x) => names[x])
        .join(" − ");
    const interval = (a) => a.map((v) => num(v, 4)).join(" to ");
    return (
      feature(
        figureHead("Does it transfer to another physics engine?") +
          caption(
            "These are untouched tasks from the DeepMind Control Suite in MuJoCo. The model sees a shuffled list of native sensor readings and reward. It has never trained on these tasks.",
          ) +
          levels(labels, rows) +
          footnote(
            "The score averages seven domains equally. Each uses the original reward from zero to one. Higher is better. The scale differs from the project simulator.",
          ),
        "<h2>One interface, 14 tasks</h2><p>Eight seconds per trial. Each task has 96 starts and two motor delays. Each controller gets the same wiring and starting conditions. No weights change.</p>" +
          "<p>Staying still can earn reward on a balance task. Some swing-up tasks pay little until the mechanism reaches its target. Check the zero-command score before interpreting a gain.</p>" +
          '<div class="more-notes">' +
          note("external-design", "How the test works") +
          note("external", "All training variants") +
          "</div>",
      ) +
      group(
        "Compare a controller with doing nothing",
        select("transferModel", "Controller", options, id) +
          bars(
            z.domains.map((k) => ({ title: domain[k], value: picked.domains[k] - rows.idle.domains[k] })),
            { label: "Native score change from zero command" },
          ) +
          table(
            ["Task", labels[id], "Zero command", "Rank", "Any reward"],
            z.tasks.map(([b, k], j) => [
              domain[b] + " · " + esc(k.replaceAll("_", " ")),
              ...[picked, rows.idle, rows.rank].map((v) => num(v.tasks[j], 4, false)),
              percent(picked.positive[j]),
            ]),
            "Reward on the external tasks",
          ) +
          footnote(
            "Any reward is the share of selected controller visits with at least one positive 40 ms average. It is not a task success rate.",
          ),
      ) +
      group(
        "Seven paired comparisons",
        differences(comparisons, z.tests) +
          footnote(
            "Differences use the same starts and motor delays. Intervals resample the twelve independent training blocks.",
          ),
      ) +
      (z.response
        ? group(
            "Does it matter what zero means?",
            caption(
              "Keep the real scoring rule and change how the controller hears each reward. These follow-up trials use fresh starts. The original measurements above stay unchanged.",
            ) +
              table(
                ["Controller", "Signal 0 to 1", "Signal −½ to ½", "Signal −1 to 1", "No signal"],
                Object.entries(z.response.external.methods).map(([k, v]) => [
                  names[k],
                  ...["positive", "centered", "signed", "muted"].map((m) => num(v.means[m], 5, false)),
                ]),
                "Original external scores under different feedback ranges",
              ) +
              note("response-design", "How we tested the feedback range"),
          )
        : "") +
      (z.equal
        ? group(
            "Was it just more training?",
            caption(
              "On the project bodies, Equal and Direct each use 9,216 updates. Equal spends the first 2,048 learning to predict movement under random commands. Physics gets those 2,048 updates in addition to the full goal training.",
            ) +
              table(
                ["Controller", "Seven main bodies", "Four extra bodies", "Failures on main bodies"],
                ["direct", "equal", "physics"].map((k) => {
                  const v = z.equal.records[k];
                  return [names[k], num(v.mean, 4), num(v.transfer, 4), String(v.failures)];
                }),
                "Matched updates on the project simulator",
              ) +
              table(
                ["Comparison", "Gain", "95% interval", "Runs ahead"],
                Object.entries(z.equal.tests).map(([k, v]) => [
                  diffName(k),
                  num(v.gain, 4),
                  band(v),
                  v.positive + " / " + study.fits,
                ]),
                "Paired gains on the project simulator",
              ) +
              footnote(
                "Equal used an earlier checkpoint from a longer learning-rate schedule. Prediction and control also cost different amounts per update.",
              ) +
              note("scaling", "See every training seed") +
              note("equal-design", "Training details"),
          )
        : "") +
      (z.crossed
        ? group(
            "The same 48 starts for every training run",
            caption(
              "This separate MuJoCo test pairs every training run on the same starts. The interval varies both the training runs and the starts. The last column shows how the average changes when any one domain is left out.",
            ) +
              table(
                ["Comparison", "Gain", "95% interval", "Runs ahead", "Omit one domain"],
                Object.entries(z.crossed.tests).map(([k, v]) => {
                  const omit = Object.values(v.omit);
                  return [
                    diffName(k),
                    num(v.gain, 4),
                    interval(v.both_interval),
                    v.fits + " / " + z.crossed.fits,
                    interval([Math.min(...omit), Math.max(...omit)]),
                  ];
                }),
                "Transfer sensitivity to training and starting conditions",
              ) +
              note("crossed-design", "How we paired the trials"),
          )
        : "") +
      (z.unseen
        ? group(
            "Six tasks on larger bodies",
            caption(
              "These four additional domains were held out until we fixed the teaching conditions. Each body has four to six motors and 15 to 44 scalar readings. Motors and sensors arrive without names.",
            ) +
              table(
                [
                  "Controller",
                  "Mean",
                  "Over zero commands",
                  "First half",
                  "Second half",
                  ...z.unseen.domains.map((k) => k[0].toUpperCase() + k.slice(1)),
                ],
                Object.entries(z.unseen.records).map(([k, v]) => [
                  names[k],
                  num(v.mean, 4, false),
                  num(v.mean - z.unseen.records.idle.mean, 4),
                  num(v.early, 4, false),
                  num(v.late, 4, false),
                  ...z.unseen.domains.map((d) => num(v.domains[d], 4, false)),
                ]),
                "Scores on unfamiliar larger bodies",
              ) +
              footnote(
                "Affine changes the scale and origin of the feedback during training. Sparse hides lower rewards. Varied mixes both changes. These training runs use the same physical tasks and objective as Mixed.",
              ) +
              note("unseen", "Scores for each task") +
              note("feedback", "Effect of changing the training data"),
          )
        : "")
    );
  }

  function time() {
    const a = study.allocation;
    const wins = Object.values(a.tests).every((t) => t.passed);
    const slots = a.records.learned.calls;
    const t = study.latency;
    return (
      feature(
        figureHead("Can it choose when to look?") +
          caption(
            "We let the network request a second reading at 40 ms. During training it sees what changes if the same request is granted or denied.",
          ) +
          levels(
            {
              learned: "Requested",
              shuffled: "Shuffled",
              even: "Evenly spaced",
              twice: "Every reading",
              once: "Once per cycle",
            },
            a.records,
          ) +
          footnote(
            `The first three rows use exactly the same number of calls in each life. Every reading uses two calls per cycle. The test spans ${study.allocation_starts} starts and ${study.fits} training runs.`,
          ),
        `<h2>${num(slots, 2, false)} calls per cycle</h2><p>The policy used ${percent(slots - 1)} of its optional readings.</p><p>${wins ? "It beat both matched schedules across training runs." : "It did not establish a benefit over both matched schedules."}</p><p>Accepting a fresh observation is a different question from thinking longer on the same evidence.</p><div class="more-notes">${watch("r12-value", "Compare in 3D")}${note("allocation-design", "How we tested timing")}</div>`,
      ) +
      group(
        "Equal-call comparisons",
        differences({ shuffled: "Requested − shuffled", even: "Requested − even" }, a.tests) +
          footnote(
            "The interval and sign test use training runs as independent units. Both controls know each life’s total call budget.",
          ) +
          caption(
            `An extra check preserves the number of requests at every instant across all starts in each block. This controls for spending more calls near the beginning. The learned schedule scored ${num(study.exchange.effect.gain, 4)} relative to that control, with an interval of ${band(study.exchange.effect)}.`,
          ),
      ) +
      group(
        "What did the next reading add?",
        levels(
          { learned: "New reading", stale: "Old reading", repeat: "Internal update", erased: "Memory erased" },
          a.records,
        ) +
          footnote(
            "The schedule stays fixed. The second call receives fresh data, a stale packet, no new packet, or a fresh packet with its hidden state cleared.",
          ),
      ) +
      (study.requests
        ? group(
            "Can it recognize which body needs the call?",
            caption(
              "At the same instant, on the same kind of body, another call can help one life and hurt another. We try giving and denying it from the exact same state. Later requests run normally.",
            ) +
              table(
                ["Training", "Extra call", "Mean net value", "Matched order", "Allocation gain"],
                Object.entries({ benefit: "Estimate call benefit", trajectory: "Learn through acting" }).flatMap(
                  ([k, name]) =>
                    ["fresh", "private"].map((kind) => {
                      const v = study.requests[k][kind];
                      return [
                        esc(name),
                        kind === "fresh" ? "New reading" : "No new reading",
                        num(v.net, 6),
                        percent(v.order),
                        num(v.time_matched.gain, 6),
                      ];
                    }),
                ),
                "Local effect of granting one extra call, holding body and time constant",
              ) +
              footnote(
                "Allocation gain compares the network’s request probabilities with permuting those probabilities at the same instant. It covers the next four cycles, including call costs. Matched order gives more weight to larger differences in benefit.",
              ) +
              note("request-design", "How we tested individual decisions"),
          )
        : "") +
      group(
        "CPU time per packet",
        table(
          ["Controller", "Budget", "Median", "99th percentile", "Late packets"],
          Object.entries({
            rank: "Rank",
            joint: "Physics + practice",
            ...(t["long-changing"] ? { "long-mixed": "Long Mixed", "long-changing": "Long Changing" } : {}),
            budget: "Physics + requests",
            ongoing: "Private projections",
            "no-extra": "Projections off",
          }).map(([k, label]) => {
            const z = t[k];
            return [
              esc(label),
              z.deadline + " ms",
              num(z.median, 3, false) + " ms",
              num(z.p99, 3, false) + " ms",
              count(z.misses) + " / " + count(z.n),
            ];
          }),
          "Single-thread processing time in the synchronous simulator",
        ) +
          footnote(
            "Timing samples include the work the simulator performs before sending a command. Browser rendering and physics are excluded. Physics + requests uses the earlier training objective. This is a replay on one CPU thread.",
          ),
      )
    );
  }

  function estimates() {
    const [now, lag] = study.calibration;
    const targets = {
      w3072: "Parent",
      bm3072: "40 ms · outcome",
      bp3072: "40 ms · change",
      bn3072: "160 ms · outcome",
      bo3072: "160 ms · change",
      bu3072: "Outcome · sensitive",
      bv3072: "Change · sensitive",
      bw3072: "Change · exchanged",
    };
    return (
      feature(
        figureHead("Does it know when it will do better?") +
          caption(
            "Before seeing the next outcome, the network estimates the chance of beating a random command over the next 40 ms. We replay six alternatives privately. Ties count as half a win.",
          ) +
          table(
            ["Motor delay", "Predicted", "Observed", "Tied"],
            [now, lag].map((c, i) => [study.delays[i] + " ms", percent(c.p), percent(c.wins), percent(c.ties)]),
            "Forecast against observed wins",
          ) +
          footnote(
            "Physics + practice at full rate. We check eight decisions in each visit. The alternatives never enter the controller.",
          ),
        `<h2>The delay test</h2><p>With a 40 ms motor delay, a new command cannot affect the next 40 ms of reward. Every action ties.</p><p>The right estimate is 50%. The average prediction was <strong>${percent(lag.p)}</strong>.</p>${note("diagnostics", "All estimates")}`,
      ) +
      group(
        "How useful is the estimate?",
        caption(
          "A Brier score measures squared probability error. Lower is better. Each baseline uses only other training runs.",
        ) +
          table(
            ["Motor delay", "Network", "One constant", "By body", "Cost of shuffling"],
            [now, lag].map((c, i) => [
              study.delays[i] + " ms",
              num(c.brier, 5, false),
              num(c.rate_brier, 5, false),
              num(c.body_brier, 5, false),
              num(c.shuffle_cost, 6),
            ]),
            "Forecast error and baselines",
          ) +
          footnote(
            "The evaluator alone knows which body is being tested. We shuffle predictions among starts that share the same body, timing, decision and trained model. A positive cost means that the forecast carries information about the particular situation.",
          ),
      ) +
      (study.effects
        ? group(
            "What changes after 160 ms?",
            caption(
              "Each pilot estimates what one command will do. In the matched test they all assess the same commands from the same histories. We check whether they put each pair of commands in the right order.",
            ) +
              table(
                ["Training target", "Lag", "Correct order", "Matched", "Matched, weighted", "Brier", "By body"],
                Object.entries(targets)
                  .filter(([k]) => study.effects[k])
                  .flatMap(([k, label]) =>
                    study.delays.map((delay) => {
                      const v = study.effects[k][delay];
                      const fmt = (value) => (value === null ? "—" : percent(value));
                      return [
                        label,
                        delay + " ms",
                        fmt(v.ordering.accuracy),
                        fmt(v.common.ordering.accuracy),
                        fmt(v.common.ordering.weighted),
                        num(v.brier, 5, false),
                        num(v.body_brier, 5, false),
                      ];
                    }),
                  ),
                "Command order and confidence on each policy and matched histories",
              ) +
              footnote(
                "One shared parent, sixteen new starts. Change targets subtract the expected outcome of random actions. Weighted ordering emphasizes large differences in reward. The 40 ms models are tested beyond their training horizon. The Brier baseline uses the other starts of the same body and timing.",
              ) +
              note("effect-design", "Read the experiment"),
          )
        : "") +
      (study.sensor
        ? group(
            "Can a forecast replace a missing reading?",
            caption(
              "One copy of the parent controller receives a predicted reading and another repeats the previous reading. The next 160 ms of reward tell us whether that forecast helped. Both copies get the same outdated feedback at the intervention.",
            ) +
              table(
                ["Training", "Full visit", "Error · 0 ms", "Gain · 0 ms", "Error · 40 ms", "Gain · 40 ms"],
                Object.entries(study.sensor).map(([k, row]) => [
                  targets[k],
                  num(row.control, 4),
                  ...row.matched.flatMap((v) => [num(v.error, 5, false), num(v.gain, 6)]),
                ]),
                "Using one predicted observation under the same controller",
              ) +
              footnote(
                "Sensitive training asks which sensor errors change later reward. Exchanged gives each body another body’s importance weights. Error and gain use the parent’s history. Full visit uses each model’s own commands, real readings and both delays.",
              ),
          )
        : "") +
      group(
        "What survives an interruption?",
        caption(
          "Two copies see opposite goal cues. We then match their movements, disturbances and final inputs. The first difference below measures what the correct memory adds when we exchange their hidden states.",
        ) +
          table(
            ["Hidden intervals", "Memory benefit", "Free steering", "Response to shove", "Recovery"],
            study.cue.map((v) => [
              v.gap + " × 80 ms",
              delta(v.change),
              num(v.free),
              delta(v.response),
              num(v.recovery),
            ]),
            "Matched memory and free steering tests",
          ) +
          footnote(
            "In the separate free steering test, response compares steering after a shove with replaying commands from an undisturbed twin. Recovery covers 960 ms after the goal becomes visible again.",
          ),
      )
    );
  }

  function searchPlot(rows, names, ordered) {
    if (!rows) return "";
    const chosen = valid(filters.searchModel, Object.keys(rows), "parent");
    const lag = valid(filters.searchLag, ["0", "1"], "0");
    const r = rows[chosen];
    const pair = ordered?.[chosen]?.[lag];
    const bestTwo = pair
      ? "<h3>Can it separate the two best actions?</h3>" +
        table(
          ["All 21 pairs", "Actual best two", "Lost before final choice", "Lost in final choice"],
          [
            [
              pair.all === null ? "Tied" : percent(pair.all),
              pair.top === null ? "Tied" : percent(pair.top),
              num(pair.shortlist, 6),
              num(pair.final, 6),
            ],
          ],
          "Accuracy weighted by reward differences and missed reward over the next 160 ms",
        ) +
        footnote(
          "The first loss measures how much reward was already out of reach among the model’s two highest forecasts. The second comes from picking the wrong one. Keeping the better of these two would score " +
            num(pair.advantage, 6) +
            " relative to keeping the better of the direct command and one random alternative. Only the evaluator can see these outcomes.",
        ) +
        note("shortlist", "Both delays and common histories")
      : "";
    const curves = [r.realized[lag], r.possible[lag], r.predicted[lag]];
    const colors = ["green", "ink", "amber"];
    const dashes = ["", "2 4", "8 5"];
    const upper = Math.max(...curves.flat(), 0.000001),
      lower = Math.min(0, ...curves.flat());
    const span = upper - lower;
    const y = (a) => (8 + (184 * (upper - a)) / span).toFixed(3);
    const plot = curves
      .map(
        (line, i) =>
          `<polyline points="${line.map((v, j) => j * 100 + "," + y(v)).join(" ")}" fill="none" stroke="var(--${colors[i]})" stroke-width="${i === 0 ? 3 : 2}" stroke-dasharray="${dashes[i] || "none"}" vector-effect="non-scaling-stroke"/>`,
      )
      .reverse()
      .join("");
    const n = r.targeted_realized[lag];
    return group(
      "Does looking at more actions help?",
      caption(
        "Keep the model’s first command available. Add one to six random alternatives, then compare the promised reward with what the best forecast actually earned over 160 ms. We try every subset of each size.",
      ) +
        '<div class="toolbar research-tools loop-tools">' +
        select("searchModel", "Model", names, chosen) +
        select("searchLag", "Motor lag", { 0: "None", 1: "40 ms" }, lag) +
        "</div>" +
        `<div class="loop-trace loop-search"><div class="loop-readings"><strong>Gain at six alternatives</strong>
        <span>Measured <b>${num(curves[0][6], 6)}</b></span><span>Best possible <b>${num(curves[1][6], 6)}</b></span><span>Predicted <b>${num(curves[2][6], 6)}</b></span>
      </div>
      <div class="loop-plot">
        <div class="loop-scale" aria-hidden="true"><span>${num(upper, 5)}</span><span>${num(lower, 5)}</span></div>
        <svg viewBox="0 0 600 200" preserveAspectRatio="none" role="img" aria-label="Measured, possible and predicted gain over the original action. The table below lists all values.">
          <path d="M0 ${y(0)}H600" stroke="var(--muted)" stroke-opacity="0.6" vector-effect="non-scaling-stroke"/>
          ${plot}
        </svg>
      </div>
      <div class="loop-axis">${curves[0].map((_, i) => "<span>" + i + "</span>").join("")}</div></div>` +
        footnote(
          "The horizontal line marks zero improvement. These are isolated choices on recorded histories. The live controller always acts directly.",
        ) +
        caption(
          "At each probe time, try six alternatives on just half the starts. Either choose them at random or pick the half where the model is least confident. The remaining starts keep their first command.",
        ) +
        table(
          ["How to choose starts", "Gain over keeping the command"],
          [
            ["At random", num(r.random_vs_direct[lag], 6)],
            ["Lowest confidence", num(r.targeted_vs_direct[lag], 6)],
          ],
          "Average over all decisions, including those without a search",
        ) +
        footnote(
          `Targeting low confidence changes the measured gain by ${num(n, 6)} compared with random allocation. If every search found the true best action, the difference would be ${num(r.targeted_possible[lag], 6)}. Both strategies can lose to keeping the command.`,
        ) +
        "<details><summary>All gains by number of alternatives</summary>" +
        table(
          ["Additional actions", "Measured", "Best possible", "Predicted"],
          curves[0].map((_, i) => [i, ...curves.map((a) => num(a[i], 6))]),
          "Gain in the next 160 ms over keeping the first command",
        ) +
        "</details>" +
        note("breadth", "Show both delays and all training runs") +
        bestTwo,
    );
  }
  function uncertainty(rows, names) {
    if (!rows) return "";
    return group(
      "Can it recognize its own mistakes?",
      caption(
        "The model estimates its chance of beating a random command and how far its forecast will miss. Each number below is a reduction in squared error. Positive values favor the model.",
      ) +
        table(
          ["Training", "Horizon", "Chance vs average", "Chance vs shuffled", "Size vs average", "Size vs shuffled"],
          Object.entries(rows).map(([k, v]) => [
            esc(names[k]),
            v.ms + " ms" + (v.stale ? " · stale" : ""),
            ...[v.probability_vs_constant, v.probability_vs_reassigned].map((a) => num(a, 6)),
            ...[v.error_vs_constant, v.error_vs_reassigned].map((a) => num(a, 8)),
          ]),
          "Predicting the chance of success and absolute forecast error",
        ) +
        footnote(
          "Average uses other starts on the same body. Shuffled swaps estimates between starts at the same moment. Stale means the last stage of training did not rehearse these predictions. At 40 ms with delayed motors, every possible command still ties.",
        ) +
        note("assessment", "Check the actual errors, body weights and intervals"),
    );
  }

  function motorUpdates(series) {
    const records = study.actor?.[series];
    if (!records) return "";
    return group(
      "Would the predictions teach a useful movement?",
      caption(
        "Both teaching signals can change the very same command. One comes from the network’s prediction. The other comes from the simulator. The first two columns compare their directions. One means perfect agreement and zero means perpendicular.",
      ) +
        table(
          ["Training", "Motor direction", "Weight direction", "Simulator step", "Forecast step", "Reassigned step"],
          Object.entries(records).map(([k, q]) => [
            k[0].toUpperCase() + k.slice(1).replaceAll("_", " "),
            num(q.command, 3),
            num(q.parameters, 3),
            ...["real", "forecast", "reassigned"].map((t) => num(q[t] * 1e6, 3)),
          ]),
          "Gradient agreement and changes in reward in millionths",
        ) +
        footnote(
          "The final three columns show changes in reward in millionths on fresh practice worlds. Reassigned gives the forecast’s motor direction to a different life. Only the current action can change. Rows include each newly trained 160 ms forecast.",
        ) +
        note("actor", "Lengths, uncertainty and numerical checks"),
    );
  }

  function horizonTest() {
    if (!study.horizons) return "";
    const sources = { main: "Seven main bodies", extra: "Four more bodies", practice: "Generated practice" };
    const which = valid(filters.horizonWorld, Object.keys(sources), "main");
    const windows = { 4: "160 ms", 8: "320 ms", 16: "640 ms", 32: "1.28 s" };
    const span = valid(filters.horizon, Object.keys(windows), "32");
    const selected = study.horizons[which][span];
    const labels = {
      forecast: "Highest forecast",
      best4: "Best at 160 ms",
      best8: "Best at 320 ms",
      best16: "Best at 640 ms",
      best32: "Best at 1.28 s",
    };
    return group(
      "Does the quickest win last?",
      caption(
        "Keep every movement after the first under the same controller. Which of the seven opening commands would help? Change the time we allow to see the consequences.",
      ) +
        '<div class="toolbar research-tools loop-tools">' +
        select("horizonWorld", "Worlds", sources, which) +
        select("horizon", "Score after", windows, span) +
        "</div>" +
        bars(
          Object.entries(labels).map(([k, title]) => ({ title, value: selected[k], text: num(selected[k], 5) })),
          { label: "Change in mean reward relative to keeping the original command" },
        ) +
        table(
          ["Choose using", ...Object.values(windows)],
          Object.entries(labels).map(([k, label]) => [
            label,
            ...Object.keys(windows).map((t) => num(study.horizons[which][t][k], 5)),
          ]),
          "Reward difference when the same opening action is judged after different amounts of time",
        ) +
        footnote(
          "Amplified, twelve training runs. Only the first row uses a forecast. The other rows use hindsight. We replace one action and then let each copy respond to the consequences. Zero means the original action did just as well.",
        ) +
        '<div class="more-notes">' +
        note("lasting", "Project bodies and uncertainty") +
        note("time-credit", "Practice worlds") +
        "</div>",
    );
  }

  function decisions() {
    const series = study.consequences;
    const current = valid(filters.decisionSet, Object.keys(series), "first");
    const calibration = study.assessment?.[current];
    const choices = Object.fromEntries(
      Object.keys(series).map((k) => [
        k,
        { first: "Learning the effects of commands", combined: "Combined training", scaled: "More practice" }[k] ?? k,
      ]),
    );
    const { records, tests, ordering, recovery } = series[current];
    const names = Object.fromEntries(
      Object.keys(records).map((k) => [k, k[0].toUpperCase() + k.slice(1).replaceAll("_", " ")]),
    );
    const pairs = (tests) =>
      Object.fromEntries(
        Object.keys(tests).map((k) => [
          k,
          k
            .split("-")
            .map((n) => names[n])
            .join(" − "),
        ]),
      );
    const entries = Object.entries(records);
    return (
      (Object.keys(series).length > 1
        ? '<div class="toolbar research-tools loop-tools">' +
          select("decisionSet", "Comparison", choices, current) +
          "</div>"
        : "") +
      feature(
        figureHead("Does a better prediction improve the next move?") +
          caption(
            "These are actual scores for driving, balancing and reaching. Every model sends its first command directly, without comparing a list of options.",
          ) +
          levels(names, records) +
          footnote(
            "Twelve independent training runs. Every controller uses the same real readings and time budget. The body can respond differently to each one.",
          ),
        "<h2>One decision, seven possible outcomes</h2><p>We copy the situation and test the original command and six alternatives. The network predicts which choices help. The simulator then measures what happens.</p>" +
          "<p>We report how often it gets the order right, how much the top forecast would help and how well the controller actually acts. These can disagree.</p>" +
          '<div class="more-notes">' +
          note("consequences", "Paired results") +
          note("consequence-design", "How training differs") +
          note("selection", "Which methods advanced") +
          (current === "scaled"
            ? watch("r12-action-long", "Compare the delayed arm in 3D") +
              liveLink({ body: "hidden-slide", model: "r12-changes-long", reference: "r12-changes-short", seed: 575000, stop: 1 }, "Watch the goal reverse") +
              liveLink({ body: "hidden-slide", model: "r12-action-long", reference: "r12-changes-long", seed: 575000, stop: 1 }, "Compare the extra lessons")
            : "") +
          "</div>",
      ) +
      group(
        "Do the predictions transfer?",
        caption(
          "Practice and native columns compare forecasts on identical parent visits within each test. A larger reward gap gives a question more weight. A coin flip scores 50%.",
        ) +
          table(
            [
              "Training",
              "Practice order",
              "Native order",
              ...(calibration ? ["Equal body weight"] : []),
              "Top forecast gain",
              "Direct reward",
              "Extra bodies",
            ],
            entries.map(([k, v]) => [
              esc(names[k]),
              percent(v.practice),
              percent(v.order),
              ...(calibration ? [percent(calibration[k].equal)] : []),
              num(v.own_gain, 6),
              num(v.mean, 4),
              num(v.transfer, 4),
            ]),
            "Command ranking, hypothetical intervention and actual control",
          ) +
          (calibration
            ? footnote(
                "Equal body weight first computes the native order score separately on each body. This limits how much a single body with large reward gaps can change the result.",
              )
            : "") +
          footnote(
            "Top forecast gain asks what would happen on the controller’s own visits if it followed the highest forecast once. Negative means its direct action was better over the next 160 ms. An external selector is never used in ordinary control.",
          ),
      ) +
      group(
        "Can it recognize a better alternative?",
        caption(
          "Fifteen of the 21 pairs compare two random actions. Here each comparison starts with the action the model actually chose. Keep always predicts that its original action wins.",
        ) +
          table(
            ["Training", "Lag", "Accuracy", "Keep", "Upside", "Downside", "One switch gain"],
            entries.flatMap(([k, v]) =>
              v.challengers.map((z, j) => [
                esc(names[k]),
                j ? "40 ms" : "0 ms",
                ...[z.weighted, z.keep, z.upside, z.downside].map((t) => (t === null ? "No difference" : percent(t))),
                num(z.single_gain, 6),
              ]),
            ),
            "Distinguishing actual improvements from harmful changes",
          ) +
          footnote(
            "Upside measures the share of the available improvement recognized. Downside measures the share of harm recognized. One switch gain compares following the forecast for one random challenger with keeping the original command. We measure the next 160 ms in private copies.",
          ) +
          note("corrections", "Tests of small corrections"),
      ) +
      searchPlot(study.breadth?.[current], names, study.shortlist?.[current]) +
      uncertainty(calibration, names) +
      motorUpdates(current) +
      (current === "first" ? horizonTest() : "") +
      group(
        "Did it remember which way the motors work?",
        caption(
          "Two bodies move identically. We reverse every motor and send opposite commands, ending with both at zero. Only the history of earlier motor commands can distinguish the wirings.",
        ) +
          table(
            [
              "Training",
              "Memory gain · 0 ms",
              "Memory gain · 40 ms",
              "Forecast · 0 ms",
              "Forecast · 40 ms",
              "Motor · 0 ms",
              "Motor · 40 ms",
            ],
            entries.map(([k, v]) => [
              esc(names[k]),
              ...v.benefit.map((a) => num(a, 5)),
              ...v.wire.map(percent),
              ...v.motor.map(percent),
            ]),
            "Correct versus exchanged motor memory, with and without a delay",
          ) +
          footnote(
            "Memory gain compares each controller with a copy given the other wiring’s memory. Forecast asks which of two opposite pulses it predicts will do better. Motor asks which pulse lies closer to the command it actually sent. Both percentages weight larger differences more heavily and cover 160 ms, including later corrections.",
          ) +
          note("wiring-design", "How the paired bodies work"),
      ) +
      group(
        "Does it also adapt to a hidden change?",
        caption(
          "The same trained weights face the hidden goal reversal. A copy keeps receiving old feedback. The benefit compares both over the final ten seconds.",
        ) +
          table(
            ["Training", "Before", "Next 2 s", "Final 10 s", "Old feedback", "Benefit"],
            entries.map(([key, { goal: v }]) => [
              esc(names[key]),
              ...[v.before, v.early, v.after, v.old].map((z) => num(z, 4)),
              delta(v.benefit),
            ]),
            "Recovery with current and old feedback",
          ) +
          (Object.keys(recovery).length ? differences(pairs(recovery), recovery) : ""),
      ) +
      sameWeights(current, names) +
      group("Changes in control", differences(pairs(tests), tests)) +
      group("Changes in ordering", differences(pairs(ordering), ordering))
    );
  }

  function actions() {
    const names = {
      w3072: "Parent",
      bm3072: "40 ms outcome",
      bn3072: "160 ms outcome",
      bo3072: "160 ms change",
      bp3072: "40 ms change",
      bu3072: "Outcome · sensitive",
      bv3072: "Change · sensitive",
      bw3072: "Change · exchanged",
      bx3072: "Stronger gaps",
      by3072: "Learn slope",
      bz3072: "Use own slope",
      ca3072: "Use simulator slope",
      cb3072: "Use exchanged slope",
    };
    const labels = Object.fromEntries(Object.entries(names).filter(([k]) => study.nudges[k]));
    const rows = Object.entries(labels);
    const selected = ["w3072", "bo3072", "bx3072", "by3072", "bz3072", "ca3072", "cb3072"].filter((k) => labels[k]);
    const interactions = study.interactions;
    const losses = {
      w3072: "Parent",
      cm3072: "Only practice",
      bo3072: "Relative effects",
      bx3072: "Stronger gaps",
      ce3072: "Two calls",
      cv3072: "Two calls + history",
      cz3072: "More weight",
      cx3072: "Learn order",
      da3072: "Weight sensors",
      db3072: "Exchange weights",
    };
    const transfer = study.order
      ? group(
          "Can it use the best forecast?",
          caption(
            "Every model predicts the consequences of seven commands on the parent’s histories. Compare fresh practice worlds with independent simulators. Then measure what would happen if the controller followed its highest forecast on its own visits.",
          ) +
            table(
              [
                "Training",
                "Practice order",
                "Native · 0 ms",
                "Native · 40 ms",
                "Gain · 0 ms",
                "Gain · 40 ms",
                "Direct control",
              ],
              Object.entries(losses).map(([k, title]) => {
                const v = study.order[k];
                return [
                  title,
                  percent(v.practice),
                  ...v.fixed.map(percent),
                  ...v.gain.map((x) => num(x, 5)),
                  num(v.control, 4),
                ];
              }),
              "Gap-weighted prediction accuracy, one-decision gain and real control",
            ) +
            footnote(
              "Each gain is the 160 ms effect of following the highest forecast once, compared with sending the direct command. Negative means the direct command did better. Actual control always uses the direct command. Each pilot starts from the same parent.",
            ) +
            '<div class="more-notes">' +
            note("order", "All training variations") +
            note("credit", "Memory and decision quality") +
            note("order-design", "How the losses work") +
            "</div>",
        )
      : "";
    const variants = {
      bx3072: "Gaps · single",
      cd3072: "Gaps · prepare",
      ce3072: "Gaps · joint",
      cj3072: "Gaps · local",
      by3072: "Slope · single",
      cf3072: "Slope · prepare",
      cg3072: "Slope · joint",
      ck3072: "Slope · local",
      bz3072: "Guided · single",
      ch3072: "Guided · prepare",
      ci3072: "Guided · joint",
      cl3072: "Guided · local",
    };
    function examplePanel() {
      const samples = study.interaction_examples;
      if (!samples?.length) return "";
      const choices = Object.fromEntries(samples.map((v, i) => [String(i), name(v.body) + " · " + v.lag + " ms"]));
      const pick = valid(filters.corner, Object.keys(choices), "0");
      const v = samples[pick];
      const columns = {
        w3072: "Parent",
        bz3072: "Single",
        ch3072: "Prepare",
        ci3072: "Joint",
        cl3072: "Local",
        ci3072_local: "Joint with messages blocked",
      };
      const signed = (x) => (Math.abs(x) <= 0.00001 ? "Tiny" : num(x, 6));
      const values = [
        ["Simulator", v.actual],
        ...Object.entries(columns)
          .filter(([id]) => v.predicted[id])
          .map(([id, title]) => [title, v.predicted[id]]),
      ];
      return group(
        "Inspect a pair of motors",
        '<div class="toolbar research-tools loop-tools">' +
          select("corner", "Body and delay", choices, pick) +
          "</div>" +
          caption(
            "Switch motor " +
              v.motor +
              " from −0.7 to +0.7. The two columns show how much that change helps or hurts with motor " +
              v.other +
              " set high and low. Positive favors +0.7. Negative favors −0.7.",
          ) +
          table(
            ["160 ms reward change", "Other motor +0.7", "Other motor −0.7", "Preference flips"],
            values.map(([label, [a, b]]) => [
              label,
              signed(a),
              signed(b),
              Math.min(Math.abs(a), Math.abs(b)) <= 0.00001 ? "Unclear" : Math.sign(a) !== Math.sign(b) ? "Yes" : "No",
            ]),
            "Effect of the same motor change under two simultaneous commands",
          ) +
          footnote(
            (v.flipped
              ? "First measured reversal for this body and delay. Selection ignores all forecasts."
              : "No measured reversal passed the threshold on this body and delay. Showing the first probe.") +
              " Start " +
              v.start +
              ", " +
              (v.cycle * 0.08).toFixed(2) +
              " s into the visit. Tiny means an absolute change of 0.00001 or less. The numbers are local motor indices for this wiring.",
          ),
      );
    }
    const pairTable = interactions
      ? group(
          "Can one motor change what another should do?",
          caption(
            "Imagine a steering adjustment that helps under thrust and hurts when braking. The original score adds up each motor’s contribution, so it cannot express that reversal. With a second pass the motors can share their proposed values.",
          ) +
            table(
              [
                "Training · exchange",
                "0 ms error",
                "40 ms error",
                "Flips caught · 0 ms",
                "Flips caught · 40 ms",
                "Steering",
              ],
              Object.entries(variants)
                .filter(([k]) => interactions[k])
                .map(([k, label]) => {
                  const v = interactions[k];
                  const both = study.delays.map((delay) => v.lags[delay]);
                  return [
                    label,
                    ...both.map((q) => num(q.mae, 6, false)),
                    ...both.map((q) => (q.robust_both === null ? "—" : percent(q.robust_both))),
                    num(v.control, 4),
                  ];
                }),
              "Prediction of joint motor effects over 160 milliseconds and separate control reward",
            ) +
            footnote(
              "The table shows wide changes in force. Lower interaction error is better. A flip counts as caught if the model correctly predicts both opposing preferences with gaps above 0.00001. Steering measures separate visits. All rows use one set of recurrent weights per model.",
            ) +
            caption(
              "Prepare adds a pass without the command. Local sees each motor’s command twice but withholds other proposed values. Joint passes every motor’s new information on to the next update. Guided training uses the predicted slope to teach the motor output.",
            ) +
            '<div class="more-notes">' +
            note("interactions", "Every interaction test") +
            note("coupling-design", "Why width alone cannot fix this") +
            "</div>",
        )
      : "";
    return (
      feature(
        figureHead("Would a little more force help?") +
          caption(
            "A training slope estimates how a small change in a command changes later reward. The bars show actual control after training, with every network sending its own commands.",
          ) +
          bars(
            selected.map((k) => ({ title: labels[k], value: study.nudges[k].control })),
            { label: "Full-visit score on seven bodies" },
          ) +
          footnote(
            "One shared parent and 16 new starts. Every controller uses the same architecture at test time. This is an exploratory comparison.",
          ),
        `<h2>Where does the advice come from?</h2><p>We teach the network to predict the effect of changing a motor command. Then we let that prediction guide its own training.</p>
       <p>Two checks give it either the actual simulator slope or a prediction from another life. No simulator derivative is available when it acts.</p>
       <div class="more-notes">${note("decisions", "Full comparison")}${note("slope-design", "How it learns")}${note("interference", "Gradient audit")}</div>`,
      ) +
      transfer +
      examplePanel() +
      pairTable +
      group(
        "Would the predicted change beat the original action?",
        caption(
          "The parent drives. Every model predicts the consequences of opposite small changes in force. We try both changes privately and record the next 160 ms of reward.",
        ) +
          table(
            ["Training", "Lag", "Order", "Over random", "Over original", "Best possible", "Neither helped"],
            rows.flatMap(([k, label]) =>
              study.delays.map((delay) => {
                const v = study.nudges[k].lags[delay];
                return [
                  label,
                  delay + " ms",
                  v.weighted === null ? "—" : percent(v.weighted),
                  num(v.random, 7),
                  num(v.original, 7),
                  num(v.best, 7),
                  percent(v.neither),
                ];
              }),
            ),
            "Choosing the better of two small changes to the same action",
          ) +
          footnote(
            "Order gives larger gaps more weight. Over random measures the value of correctly choosing a direction. Over original compares that choice with leaving the command alone. Best possible is the gain from knowing which of the two changes would work better. Sometimes both changes make things worse.",
          ) +
          note("direction-design", "See the paired test"),
      ) +
      group(
        "Does the training help on other bodies?",
        table(
          ["Training", "Main seven", "Four extra bodies"],
          rows.map(([k, label]) => [label, num(study.nudges[k].control, 4), num(study.nudges[k].transfer, 4)]),
          "Direct motor control on two sets of bodies",
        ) +
          footnote(
            "All visits use fresh measurements. The network receives no external selection, forks or privileged feedback.",
          ),
      )
    );
  }

  function timingReplication(timing) {
    if (!timing) return "";
    const names = {
      metered: "Learned timing",
      exchanged: "Both budgets matched",
      none: "No extra calls",
      one: "One extra call",
      two: "Two extra calls",
      practice: "Direct practice",
      parent: "Parent",
    };
    const pairs = Object.fromEntries(
      Object.keys(timing.tests).map((k) => [k, "Learned − " + names[k.slice("metered-".length)]]),
    );
    return group(
      "Can it learn when to think between readings?",
      caption(
        "Twelve networks trained with a cost for updating their memory after the motor command was already sent. Extra calls cannot change that command or see any new readings. The next reading always arrives after 40 ms.",
      ) +
        table(
          ["Training and schedule", "Extra calls per reading", "Reward", "After cost", "Other bodies after cost"],
          Object.entries(names).map(([k, title]) => {
            const { main, transfer } = timing.records[k];
            return [title, num(main.calls, 2, false), num(main.mean, 5), num(main.net, 5), num(transfer.net, 5)];
          }),
          "Full visits with fixed sensing and different private computation budgets",
        ) +
        footnote(
          "The matched exchanges spend the same number of calls in every visit and at each moment. Direct practice trains the same parent on the same worlds without spare calls. Each extra call costs 0.0025.",
        ) +
        "<details><summary>All five comparisons after charging for computation</summary>" +
        differences(pairs, timing.tests) +
        "</details>" +
        '<div class="more-notes">' +
        watch("r12-private", "Watch on the cart and pole") +
        watch("r12-skip", "Try a delayed arm") +
        note("private-timing", "Independent runs and delays") +
        "</div>",
    );
  }
  function silentDecision() {
    const groups = study.silent_value;
    if (!groups) return "";
    return group(
      "What did one extra decision about time buy?",
      caption(
        "At a single instant we made three copies of the world. The network could update memory zero, one or two times before receiving its next measurement. All three copies started with exactly the same motor command.",
      ) +
        table(
          ["Bodies", "Follow-up", "Over reassigned", "Over zero", "Over one", "Over two", "Behind best possible"],
          Object.entries(groups).flatMap(([k, windows]) =>
            Object.entries(windows).map(([ms, v]) => [
              k === "main" ? "Main" : "Additional",
              ms + " ms",
              ...["reassigned", "none", "one", "two"].map((s) => num(v[s], 6)),
              num(-v.hindsight, 6, false),
            ]),
          ),
          "Net value of the learned choice for one decision",
        ) +
        footnote(
          "Reassignment preserves the average initial cost at exactly the same age. Later actions and calls can differ. The best possible choice is only available after seeing the results.",
        ) +
        note("silent-value", "Raw reward, cost and uncertainty"),
    );
  }
  function measuredDepth() {
    const d = study.depth;
    if (!d) return "";
    const labels = { metered: "Original gradient", measured: "Measured outcomes", reassigned: "Reassigned outcomes" };
    const chosen = valid(filters.depthMethod, Object.keys(labels), "measured");
    const rows = d.rows[chosen];
    const schedules = {
      requested: "Network requests",
      exchanged: "Matched exchanges",
      shuffled: "Shuffled",
      even: "Even spacing",
      age: "Same age",
      none: "No updates",
      one: "Always one",
      two: "Always two",
      practice: "Practice, no extra calls",
    };
    return group(
      "Can the network learn when thinking is worth the cost?",
      caption(
        "We checked " +
          count(d.decisions) +
          " training decisions. For the first update the original training signal agreed with the measured direction " +
          percent(d.estimates.first.agreement) +
          " of the time. For the second it agreed " +
          percent(d.estimates.second.agreement) +
          " of the time. Larger effects count more.",
      ) +
        caption(
          "In the new training runs we measured the consequences of allowing zero, one or two updates. One control received another body's measurements. Each trained network still has to decide for itself.",
        ) +
        table(
          ["Training", "Updates per packet", "Reward", "After cost", "Extra bodies after cost"],
          Object.entries(labels).map(([k, label]) => {
            const q = d.rows[k].requested;
            return [label, num(q.calls, 3, false), num(q.mean, 4), num(q.net, 4), num(q.transfer, 4)];
          }),
          "Control and private computation under three training signals",
        ) +
        "<details" +
        (filters.depthMethod === chosen ? " open" : "") +
        '><summary>Test the same network with different schedules</summary><div class="toolbar research-tools loop-tools">' +
        select("depthMethod", "Training", labels, chosen) +
        "</div>" +
        table(
          ["Schedule", "Updates per packet", "After cost", "Extra bodies after cost"],
          Object.entries(schedules).map(([k, label]) => [
            label,
            num(rows[k].calls, 3, false),
            num(rows[k].net, 5),
            num(rows[k].transfer, 5),
          ]),
          "Changing the schedule while keeping the trained model fixed, with Practice as a separate reference",
        ) +
        footnote(
          "The same weights make every choice for the selected training method. Practice is an independent controller trained for the same number of updates. Matched exchanges preserve the count in each visit and the distribution at each instant.",
        ) +
        "</details>" +
        '<div class="more-notes">' +
        note("depth-audit", "Check the original training signal") +
        note("depth-return", "All paired results") +
        "</div>",
    );
  }

  function plans() {
    const spareLabels = {
      available: "Available",
      metered: "Metered",
      interrupted: "Interrupted",
      limited: "Limited",
      marked: "Marked",
      damped: "Damped",
      marked_limited: "Marked, limited",
      damped_limited: "Damped, limited",
    };
    const p = study.planning;
    const effect = p.impact;
    const d = p.intervention;
    const rows = Object.entries(p.events);
    const repeats = Object.entries(p.repeated ?? {});
    const without = Object.entries(p.private ?? {});
    const pilots = {
      w: "W · 80%",
      bt: "BT · 0%",
      bl: "BL · 100%",
      aq: "AQ · 80%",
      br: "BR · 20%",
      bq: "BQ · 0%",
      bs: "BS · 0%",
    };
    return (
      timingReplication(study.private_timing) +
      silentDecision() +
      measuredDepth() +
      feature(
        figureHead("Does projecting several futures help?") +
          caption(
            "One copy of the network can carry three paths through the same weights. It sends a command immediately, then each path can request another step. A real reading can replace the imagined one.",
          ) +
          levels(
            {
              learned: "Requested steps",
              "extra-0": "No private steps",
              shuffled: "Shuffled",
              flat: "Repeat observations",
              exact: "Simulator supplied",
            },
            Object.fromEntries(Object.entries(p.scores).map(([k, mean]) => [k, { mean }])),
          ) +
          footnote(
            "Development model AG, one training seed. Simulator supplied uses privileged measurements for a diagnostic only. All other rows rely on the same weights and available observations.",
          ),
        `<h2>Do the paths influence the choice?</h2><p>In a separate test, model AF advanced two alternatives far enough to compare them in <strong>${d.usable} of ${d.total}</strong> cases.</p>
     <p>Correcting the predicted advantage instead of crossing it changed reward by ${num(d.all.advantage, 7)} on average. Multiple paths alone tell us little about useful planning.</p>
     <div class="more-notes">${watch("r12-ongoing", "Turn projections on and off")}${note("prediction-design", "Forecast tests")}</div>`,
      ) +
      group(
        "Did the promising result repeat?",
        caption(
          "A longer forecast looked useful in a development test. We froze that model and repeated the same comparison on more starts.",
        ) +
          table(
            ["Starts", "Requested", "No private steps", "Shuffled"],
            [
              [16, p.short],
              [64, p.fresh],
            ].map(([n, v]) => [count(n), num(v.learned, 4), num(v["extra-0"], 4), num(v.shuffled, 4)]),
            "Action-conditioned forecasts on original and fresh starts",
          ) +
          footnote(
            "Development model AV. Every row uses the same weights across all schedules. The repeat uses fresh physical starts and the same training seed.",
          ),
      ) +
      group(
        "Memory and motion can disagree",
        caption(
          "Change in performance when the same development network can use extra projections. Compare keeping a goal in memory with steering while the body is disturbed.",
        ) +
          bars(
            Object.entries({ cue: "Isolated memory", free: "Free steering", recovery: "Recovery" }).map(
              ([k, title]) => ({ title, value: effect[k].mean }),
            ),
            { label: "Effect of extra projections on AG" },
          ),
      ) +
      group(
        "What if new information arrives early?",
        caption(
          "A fresh packet can arrive between private steps. Compare models trained to predict the next packet with those that simply continue the same recurrent computation.",
        ) +
          table(
            ["Variant", "Clock", "Requested", "Shuffled", "None", "Every step"],
            rows.flatMap(([k, clocks]) =>
              Object.entries(clocks).map(([clock, z]) => [
                esc(
                  k.toUpperCase() +
                    " · " +
                    ({ ay: "one predicted", az: "one latent", ba: "three predicted", bb: "three latent" }[k] ?? ""),
                ),
                esc(clock),
                ...["learned", "shuffled", "none", "all"].map((n) => num(z[n].score, 4)),
              ]),
            ),
            "Control under regular or irregular interruptions",
          ) +
          footnote(
            "Exploratory results from one training seed and 12 starts. All visits last 20 seconds. An irregular interval lasts 20 to 80 ms. A regular interval lasts 40 ms.",
          ),
      ) +
      (repeats.length
        ? group(
            "Four new arrival sequences",
            caption(
              "Repeat the three-path test on 48 new starts. The last column counts groups in which the model did better with private steps than without them.",
            ) +
              table(
                ["Variant", "Clock", "Requested", "Shuffled", "None", "Wins vs none"],
                repeats.flatMap(([k, clocks]) =>
                  Object.entries(clocks).map(([clock, z]) => [
                    k === "ba" ? "Predicted" : "Latent",
                    esc(clock),
                    ...["learned", "shuffled", "none"].map((m) => num(z[m].score, 4)),
                    z.none.wins + " / 4",
                  ]),
                ),
                "Repeating the arrival experiment on four groups of starts",
              ) +
              footnote(
                "The irregular tape changes for each group. Each group also runs on the same regular clock. All groups use the same two trained networks.",
              ),
          )
        : "") +
      (study.between
        ? group(
            "Can more work help the next decision?",
            caption(
              "The motor always receives a command as soon as the network reads a packet. We allow extra memory updates while that command moves the body. Every model still sees the same number of readings and sends 500 commands.",
            ) +
              table(
                ["Depth in training", "None", "One", "Two", "Four", "Variable"],
                Object.entries({
                  motor_only: "None",
                  joint_amplify: "None + effects",
                  vary: "Varies each time",
                  vary_effects: "Varies + effects",
                  hold: "Fixed per life",
                  hold_effects: "Fixed + effects",
                }).map(([k, name]) => [name, ...study.between[k].rewards.map((v) => num(v, 4))]),
                "Reward at fixed or varying numbers of internal updates",
              ) +
              footnote(
                "Read across each row to compare identical weights. All six variants got the same driving practice. The effects objective teaches the same hidden state to predict what each action changes. Four updates exceed the training range. One initialization per row.",
              ) +
              note("between", "Inspect the command intervention"),
          )
        : "") +
      (study.spare
        ? group(
            "Can it choose when to update its memory?",
            caption(
              "The model sends each command first. It can ask for more time between readings to update its memory. No extra measurements or motor changes are allowed.",
            ) +
              table(
                [
                  "Training",
                  "Extra calls per reading",
                  "Learned",
                  "Shuffled",
                  "Even",
                  "Same age",
                  "No extra calls",
                  "Four other bodies",
                ],
                Object.entries(spareLabels).map(([k, name]) => {
                  const v = study.spare[k];
                  return [
                    name,
                    num(v.learned.extra, 2, false),
                    ...["learned", "shuffled", "even", "age", "none"].map((m) => num(v[m].mean, 4)),
                    num(v.learned.transfer, 4),
                  ];
                }),
                "What the model earns with different memory update schedules",
              ) +
              footnote(
                "Shuffled and even schedules match calls per life. Same age matches calls across lives at each instant. One training seed. The last column shows learned timing on different bodies.",
              ) +
              note("spare", "Prices and longer budgets"),
          )
        : "") +
      (study.spare_exchange
        ? group(
            "Does it spend those calls on the right occasions?",
            caption(
              "Swap spare calls between visits while preserving the number of short and long pauses for every visit and at each moment. A positive gain means the learned timing did better.",
            ) +
              table(
                [
                  "Training",
                  "Reassigned",
                  "Gain on seven bodies",
                  "Gain on four others",
                  "Four others vs no extra calls",
                ],
                Object.entries(spareLabels).map(([k, name]) => {
                  const v = study.spare_exchange[k],
                    a = study.spare[k];
                  return [
                    name,
                    percent(v.main.changed),
                    num(v.main.gain, 4),
                    num(v.transfer.gain, 4),
                    num(a.learned.transfer - a.none.transfer, 4),
                  ];
                }),
                "Learned timing against matched exchanges and against no spare calls",
              ) +
              footnote(
                "Reassigned is the fraction of readings on the seven main bodies whose spare call count changed. Each row averages three exchanges for one trained model.",
              ) +
              note("spare-exchange", "View timing and transfer checks"),
          )
        : "") +
      (without.length
        ? group(
            "Can it use time without a reading?",
            caption(
              "The first command is already moving the body. After 40 ms a requested update can change the command and memory using only information it already has. All rows pay 0.005 per extra call, averaged over cycles.",
            ) +
              table(
                ["Pilot · data in training", "Requested", "Shuffled", "Exchanged", "None", "Always"],
                without.map(([k, a]) => [
                  pilots[k],
                  ...["requested", "shuffled", "exchange", "none", "all"].map((m) => num(a[m], 4)),
                ]),
                "Reward after the cost of private steps",
              ) +
              footnote(
                "Percentages give the chance of a new reading on a granted update during training. During this test it was always zero. The exchanged schedules preserve both the budget per visit and the number of calls at each instant.",
              ) +
              (study.private_calls
                ? caption(
                    `BQ’s high-priority opportunities were worth ${num(study.private_calls.probe.high, 5)} on average against ${num(study.private_calls.probe.low, 5)} for the lower half. Making requests more decisive by scaling their logit fivefold yielded ${num(study.private_calls.sharp, 5)} net for a whole visit, versus ${num(study.private_calls.sharp_exchange, 5)} on its matched exchange control.`,
                  )
                : "") +
              note("private-design", "What each pilot learned"),
          )
        : "")
    );
  }
  return (
    title +
    tools +
    { control, coverage, train: training, scale, lifetimes, retention, goals, transfer, decisions, time, estimates, actions, plans }[topic]() +
    guide
  );
}

function wireIndex(t, raw) {
  const i = Number(raw);
  return raw !== undefined && String(i) === String(raw) && Number.isInteger(i) && i >= 0 && i < t.current.u.length
    ? i
    : t.split + 1;
}

function wireTime(t, i) {
  return ((i * t.ms) / 1000).toFixed(2) + " s";
}

function wireReadings(t, i, motor, { num, table, footnote }) {
  const signed = (v) => num(v, 3);
  const meter = (v, old) =>
    '<div class="wire-meter' +
    (old ? " prior" : "") +
    '"><div aria-hidden="true"><i style="left:' +
    (50 + Math.min(0, v) * 50) +
    "%;width:" +
    Math.abs(v) * 50 +
    '%"></i></div><b>' +
    signed(v) +
    "</b></div>";
  const row = (k, title) => {
    const d = t[k],
      old = k === "old";
    return (
      '<div class="wire-side"><h3>' +
      title +
      "</h3><dl><div><dt>Feedback received</dt><dd>" +
      signed(d.r[i]) +
      "</dd></div>" +
      d.u[i].map((v, j) => "<div><dt>Motor " + (j + 1) + "</dt><dd>" + meter(v, old) + "</dd></div>").join("") +
      "<div><dt>Reward 40 ms later</dt><dd>" +
      signed(d.actual[i]) +
      "</dd></div></dl></div>"
    );
  };
  const jointly =
    i < t.split
      ? "Both copies still have the original goal. They receive the same readings and make the same movements."
      : i === t.split
        ? "The goal changes as this command takes effect. Neither copy has seen a consequence of the change yet."
        : i === t.split + 1
          ? "The sensor readings and incoming memory are identical. Only the feedback differs. Watch how the commands change."
          : "The copies have received different feedback. Their movements, memory and subsequent sensor readings can now diverge.";
  const d = t.current;
  const rows = d.x[i].map((x, s) => {
    const w = d.weight[i][motor][s],
      v = d.value[i][motor][s];
    return ["Sensor " + (s + 1), signed(x), num(100 * w, 1, false) + "%", signed(v), num(w * v, 4)];
  });
  const total = d.value[i][motor].reduce((sum, v, j) => sum + v * d.weight[i][motor][j], 0);
  return (
    '<p class="wire-why">' +
    jointly +
    '</p><div class="wire-compare">' +
    row("current", "Current feedback") +
    row("old", "Old feedback") +
    "</div>" +
    '<div class="wire-explain"><h3>Inside motor ' +
    (motor + 1) +
    " · current feedback</h3>" +
    '<p class="dek">Each sensor and motor pair keeps ' +
    t.width +
    " memory values. The same weights update every pair. The network learns how much each pair contributes to this motor.</p>" +
    table(["Source", "Reading", "Weight", "Output", "Weight × output"], rows, "How the network formed this command") +
    '<p class="wire-formula">Sum <b>' +
    num(total, 4) +
    "</b> <span>→</span> tanh <span>→</span> motor " +
    (motor + 1) +
    " <b>" +
    signed(d.u[i][motor]) +
    "</b></p>" +
    footnote(
      "Each output combines memory, readings, feedback, timing, the previous command and a random motor input. The table shows how the outputs combine. A large weight alone cannot tell us what caused a movement. Values are rounded.",
    ) +
    footnote(
      "Memory change for this motor was " +
        num(d.change[i][motor], 4, false) +
        " with current feedback and " +
        num(t.old.change[i][motor], 4, false) +
        " with old feedback. This is the root mean square change across its " +
        t.width * t.sensor_count +
        " memory values.",
    ) +
    "</div>"
  );
}

export function wirePage(t, filters, controls, ui) {
  const n = t.current.u.length,
    i = wireIndex(t, filters.packet);
  const motor =
    Number(
      ui.valid(
        filters.motor,
        Array.from({ length: t.motor_count }, (_, j) => String(j + 1)),
        "1",
      ),
    ) - 1;
  const graph = (d) => d.actual.map((v, j) => j + 0.5 + "," + (100 - v * 98).toFixed(3)).join(" ");
  const jump = (k, name) => '<button type="button" class="button" data-wire="' + k + '">' + name + "</button>";
  const choices = Object.fromEntries(t.current.u[i].map((_, j) => [String(j + 1), "Motor " + (j + 1)]));
  return (
    ui.section(
      "Inside one moving body",
      "The same " +
        ui.count(t.parameters) +
        " weights turn five anonymous readings and a reward signal into three motor commands every 40 ms. The two visits below start with identical bodies and identical memory.",
    ) +
    controls +
    '<section class="panel loop-panel wire-view" data-motor="' +
    motor +
    '">' +
    ui.figureHead(
      "One goal change, two feedback signals",
      ui.liveLink(
        { body: t.body, model: t.model, reference: "previous", seed: t.seed, stop: 1 },
        "Watch this pair in 3D",
      ),
    ) +
    '<p class="dek">At 10 seconds the hidden goal reverses. One copy receives the new reward. The other keeps getting feedback for the old goal. Both lines show actual reward for the new goal after the switch.</p>' +
    '<div class="loop-trace"><div class="loop-readings"><strong data-wire-time>' +
    wireTime(t, i) +
    "</strong><span>Current feedback</span><span>Old feedback</span></div>" +
    '<div class="loop-plot"><div class="loop-scale" aria-hidden="true"><span>+1</span><span>0</span><span>−1</span></div>' +
    '<svg viewBox="0 0 ' +
    n +
    ' 200" preserveAspectRatio="none" role="img" aria-label="Reward after each 40 ms command with current and old feedback">' +
    '<rect x="' +
    t.split +
    '" y="0" width="' +
    (n - t.split) +
    '" height="200" fill="var(--green-soft)"/>' +
    '<path d="M0 100H' +
    n +
    " M" +
    t.split +
    ' 0V200" stroke="var(--muted)" stroke-opacity=".5" vector-effect="non-scaling-stroke"/>' +
    '<polyline points="' +
    graph(t.current) +
    '" stroke="var(--green)" stroke-width="2.6" fill="none" vector-effect="non-scaling-stroke"/>' +
    '<polyline points="' +
    graph(t.old) +
    '" stroke="var(--amber)" stroke-dasharray="6 4" stroke-width="2" fill="none" vector-effect="non-scaling-stroke"/>' +
    '</svg><span class="loop-marker" style="left:' +
    (100 * (i + 0.5)) / n +
    '%"></span></div>' +
    '<div class="loop-axis"><span>0 s</span><span>10 s · goal flips</span><span>20 s</span></div>' +
    '<input id="wire-clock" type="range" min="0" max="' +
    (n - 1) +
    '" step="1" value="' +
    i +
    '" aria-label="Command time" aria-valuetext="' +
    wireTime(t, i) +
    '"/></div>' +
    '<div class="toolbar wire-tools">' +
    jump(0, "First command") +
    jump(t.split, "Goal flips") +
    jump(t.split + 1, "First new feedback") +
    jump(t.split + 50, "2 s later") +
    ui.select("motor", "Inspect", choices, String(motor + 1)) +
    "</div>" +
    "<div data-wire-output>" +
    wireReadings(t, i, motor, ui) +
    "</div>" +
    ui.footnote(
      "Recorded visit · Changing, training seed " +
        t.fit +
        " · Slide, world " +
        t.seed +
        ". Weights stay fixed. A single visit illustrates the mechanism. The full study covers twelve training runs.",
    ) +
    '<div class="more-notes">' +
    ui.link(ui.comparisons, "Compare all runs") +
    ui.link("notes?file=round-12/architecture.md", "How the update works") +
    ui.link("notes?file=round-12/live.md", "About the viewer") +
    "</div></section>"
  );
}

export function moveWire(t, control, ui) {
  const view = control.closest(".wire-view");
  const i = wireIndex(t, control.value);
  view.querySelector("[data-wire-time]").textContent = wireTime(t, i);
  control.setAttribute("aria-valuetext", wireTime(t, i));
  view.querySelector(".loop-marker").style.left = (100 * (i + 0.5)) / t.current.u.length + "%";
  view.querySelector("[data-wire-output]").innerHTML = wireReadings(t, i, Number(view.dataset.motor), ui);
  return i;
}
