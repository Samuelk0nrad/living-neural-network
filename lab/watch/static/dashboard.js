import {
  bars,
  bodies,
  count,
  delta,
  esc,
  generated,
  icon,
  labBodies,
  link,
  num,
  rule,
  select,
  stats,
  table,
  tabs,
  tasks,
} from "./study-ui.js";
import { mountRover, roverPlot, roverState } from "./study-rover.js";
import { illustration } from "./study-figure.js";
import { markdown } from "./markdown.js";

let snapshot = null;
const repository = "https://github.com/Samuelk0nrad/living-neural-network";
const researchLink = (path) => (snapshot ? `${repository}/blob/main/research/${path}` : `/api/notes/${path}`);

export const pages = {
  overview: "Overview",
  model: "How it works",
  memory: "Learning & memory",
  control: "Body control",
  scale: "Pretraining",
  experiments: "Model tests",
  notes: "Notebook",
};
const valid = (value, choices, fallback) => (choices.includes(value) ? value : fallback);
const options = (keys, labels) => Object.fromEntries(keys.map((k) => [k, labels[k]]));
const entries = (dict) => Object.entries(dict);
const section = (name, description) => `<header class="intro"><h1>${name}</h1><p>${description}</p></header>`;
const figureHead = (title, controls = "") => `<header class="panel-head"><h2>${title}</h2>${controls}</header>`;
const footnote = (msg) => `<p class="caption">${msg}</p>`;
const openData = (label = "View data") =>
  `<button type="button" class="button" id="export">${icon("download")}${label}</button>`;

function liveLink(config) {
  if (snapshot) return "";
  return `<a class="arrow watch-now" href="live.html?${esc(new URLSearchParams(config).toString())}">Watch live in 3D ↗</a>`;
}

function overview(data, filter) {
  const panel = valid(filter.set, ["lab", "generated"], "lab");
  const names = panel === "lab" ? labBodies : generated;
  const body = valid(filter.body, names, names[0]);
  const lab = panel === "lab";
  const evidence = data.studies["center-check"].panels;
  const comparison = (name) => {
    if (!lab) {
      const { motion, neutral } = data.control[name].methods;
      return { model: motion, neutral, difference: motion.difference, href: "control?body=" + name };
    }
    const index = evidence.findIndex((p) => p.body === name);
    const p = evidence[index],
      model = p.rows[p.focus];
    return {
      model,
      neutral: p.rows[p.base],
      difference: model.gain,
      href: "experiments?study=center-check&panel=" + index,
    };
  };
  const rows = names.map((k) => ({
    title: bodies[k],
    value: comparison(k).difference,
    symbol: k,
    key: k,
  }));
  const outcome = data.control[body];
  const { model, neutral, href } = comparison(body);
  const wins = rows.filter((r) => r.value > 0).length;
  const focal = data.confirm.memory.cable["switch_gru/slow"].vs_gru;
  const source = data.scale;
  const rover = data.studies.fresh.panels.find((p) => p.title === "Learned reward · slow · Returns").rows[
    "Learned memory"
  ];
  return `${section("Research overview", "Can one neural network learn to control different bodies and remember what it learned?")}
  <section class="feature">
    <article class="panel comparisons">
      ${figureHead("Does the model help?", tabs("Body group", "set", { lab: "Lab bodies", generated: "Generated" }, panel))}
      <p class="dek">The model with ${lab ? "learned signal weights" : "fixed history"} beat zero motor input on <strong>${wins} of ${names.length} ${panel === "lab" ? "lab" : "generated"} bodies</strong>. Select a body to inspect the result.</p>
      ${bars(rows, { selected: body, filter: "body", limit: lab ? 0.75 : 1.5 })}
      <div class="legend"><span>Worse</span><strong>Change in mean reward</strong><span>Better</span></div>
      ${footnote(`${lab ? "Sensor test · 4,058 weights" : "First tests · 4,010 weights"} · ${model.n} matched trials per body · 20 seconds each`)}
    </article>
    <aside class="panel detail" aria-label="Selected body">
      <div class="drawing">${illustration(body)}</div>
      <div class="detail-body">
        <h2>${esc(bodies[body])}</h2>
        <p>${outcome.sensors} readings · ${outcome.motors} motor${outcome.motors === 1 ? "" : "s"}</p>
        <dl class="pairs"><div><dt>Model reward</dt><dd>${num(model.mean)}</dd></div><div><dt>No motor input</dt><dd>${num(neutral.mean)}</dd></div>
        <div><dt>Trials won</dt><dd>${model.wins} / ${model.n}</dd></div></dl>
        ${link(href, "Compare approaches")}
        ${lab ? liveLink({ body, model: "centered", seed: 27100 }) : ""}
      </div>
    </aside>
  </section>
  <aside class="rover-link"><div>${icon("model")}<p><strong>Unseen rover</strong> · Learned memory beat fixed history on ${rover.wins} of ${rover.n} return trials.</p></div>${link("model?memory=rover", "Watch both paths")}</aside>
  <div class="section-title"><h2>Three research questions</h2>${link("experiments", "Explore model tests")}</div>
  <section class="questions">
    <a href="#memory"><div>${icon("memory")}<h3>Does it remember?</h3>${icon("arrow")}</div>
      <p>Seeing body changes during training helped a recurrent network on ${focal.wins} of ${focal.n} new lifetimes. Some earlier skill was still lost.</p></a>
    <a href="#experiments?study=center-check"><div>${icon("control")}<h3>Which signals matter?</h3>${icon("arrow")}</div>
      <p>Comparing sensor scores before weighting them helped on the arm and tracker. Flight and balance still need work.</p></a>
    <a href="#scale"><div>${icon("scale")}<h3>Does a bigger model help?</h3>${icon("arrow")}</div>
      <p>Increasing the model from ${count(source.small.parameters)} to ${count(source.large.parameters)} weights improved prediction. Control still depended on the body.</p></a>
  </section>
  <footer class="explain"><strong>How to read these scores</strong><p>Each simulator assigns a reward. Higher is better within the same body. Each tab uses a different model and set of trials. Zero on the chart means the network matched the reward from sending no motor commands. An improvement can still mean poor control.</p></footer>`;
}

function memoryState(d, filter) {
  const part = valid(filter, ["before", "after", "change"], "after");
  const rows = d.state.map((v, i) => {
    const label = i < 2 ? `Motor ${i + 1}` : `Reading ${i - 1}`;
    const values = v.map((before, j) => {
      const after = d.next_state[i][j];
      const x = part === "before" ? before : part === "after" ? after : after - before;
      const tint = x < 0 ? "var(--state-low)" : "var(--state-high)";
      const amount = 100 * Math.min(1, Math.abs(x));
      return `<td style="background:color-mix(in srgb, ${tint} ${amount}%, var(--paper))" title="${label}, value ${j + 1}: ${num(x, 5)}">${num(x, 2, false)}</td>`;
    });
    return `<tr><th scope="row">${label}</th>${values.join("")}</tr>`;
  });
  return `<section class="panel">
    ${figureHead("What did it remember?", tabs("Memory at the chosen action", "state", { before: "Before", after: "After", change: "Change" }, part))}
    <p class="dek">Each wire has eight numbers that carry information forward. The same learned rule updates them all. Switch between the moments just before and after the chosen action.</p>
    <div class="table-wrap" role="region" aria-label="Internal memory of each signal" tabindex="0">
      <table class="heat"><thead><tr><th scope="col">Wire</th>${d.state[0].map((_, i) => `<th scope="col">${i + 1}</th>`).join("")}</tr></thead>
      <tbody>${rows.join("")}</tbody></table>
    </div>
    <div class="heat-key"><span>Negative</span><i></i><span>Positive</span></div>
    ${footnote("These are the recorded internal values for the chosen command. Color shows sign and magnitude. The columns have no preset meanings, and larger numbers do not mean better control.")}
    ${link("memory?view=joint", "Compare memory across lifetimes")}
  </section>`;
}

function timelineVisit(timeline, f) {
  const values = timeline.visits.map((_, i) => String(i + 1));
  const visit = valid(f.visit, values, "1");
  const current = timeline.visits[Number(visit) - 1];
  const previous = timeline.visits[Number(visit) - 2];
  const n = current.rewards.length;
  const step = valid(
    f.step,
    current.rewards.map((_, i) => String(i + 1)),
    "1",
  );
  return { visit, current, previous, n, index: Number(step) - 1 };
}

function eventDetails(v, i, ms) {
  const crash = v.crash_count[i] > (v.crash_count[i - 1] || 0);
  const event = crash ? ` · Crash ${v.crash_count[i]}` : "";
  return `<div class="readout"><strong>${(((i + 1) * ms) / 1000).toFixed(1)} s · Command ${i + 1}</strong>
    <span>${v.exploration[i] ? "Random exploration" : "Model choice"}${event}</span></div>
    ${stats([
      ["Predicted reward", num(v.predictions[i])],
      ["Actual reward", num(v.rewards[i])],
      ["Motor commands", v.commands[i].map((x) => num(x, 2)).join(" / ")],
    ])}`;
}
function timelinePage(timeline, f, controls) {
  const { visit, current: v, previous, n, index } = timelineVisit(timeline, f);
  const otherShape = previous && (previous.sensors !== v.sensors || previous.motors !== v.motors);
  const state = !previous
    ? "The model starts with pretrained weights and empty memory. The first eight actions are random."
    : otherShape
      ? `The number of readings changed from ${previous.sensors} to ${v.sensors}. The model cleared its short-term memory. It kept the weights and optimizer after ${count(v.updates)} updates.`
      : `The number of wires stayed the same. The learner carried its memory, weights and optimizer across the switch after ${count(v.updates)} updates. It received no change signal.`;
  const x = (i) => (100 * i) / (n - 1);
  const path = (series) => series.map((val, i) => `${i},${(1 - val).toFixed(6)}`).join(" ");
  const crashes = v.crash_count.flatMap((c, i) => (c > (v.crash_count[i - 1] || 0) ? [i] : []));
  const visits = Object.fromEntries(
    timeline.visits.map((r, i) => [
      String(i + 1),
      `${i + 1} · ${{ arm: "Arm", raw_drone: "Drone", tracker: "Tracker" }[r.name]}`,
    ]),
  );
  return `${section("One lifetime", "Follow a network through six visits to three simulated bodies. Every 100 ms it acts, sees the result and updates its weights.")}
    ${controls}
    <section class="panel life">
      ${figureHead(`${bodies[v.name]} · Visit ${visit} of ${timeline.visits.length}`, openData("Save lifetime"))}
      ${tabs("Choose a visit", "visit", visits, visit)}
      <p class="dek"><strong>${v.sensors} readings · ${v.motors} motors.</strong> ${state}</p>
      <div class="life-key"><span>Actual reward</span><span>Predicted</span>${crashes.length ? `<span>${v.summary.crashes} crashes</span>` : ""}</div>
      <div class="timeplot" aria-hidden="true">
        <span class="time-scale"><span>+1</span><span>0</span><span>−1</span></span>
        <svg viewBox="0 0 ${n - 1} 2" preserveAspectRatio="none">
          <polyline points="${path(v.predictions)}" class="forecast" vector-effect="non-scaling-stroke" />
          <polyline points="${path(v.rewards)}" class="outcome" vector-effect="non-scaling-stroke" />
        </svg>
        ${crashes.map((i) => `<i class="impact" style="left:${x(i)}%"></i>`).join("")}
        <i id="timecursor" style="left:${x(index)}%"></i>
      </div>
      <div class="life-input"><input type="range" min="1" max="${n}" value="${index + 1}" id="step" data-filter="step" aria-label="Command within this visit" aria-describedby="life-event"/>
      <div aria-hidden="true"><span>0.1 s</span><span>10 s</span><span>20 s</span></div></div>
      <div id="life-event" aria-live="polite">${eventDetails(v, index, timeline.step_ms)}</div>
      <div class="event-buttons"><button class="button" type="button" data-jump="error">Largest prediction error</button>
      ${crashes.length ? '<button class="button" type="button" data-jump="crash">Next crash</button>' : ""}</div>
      ${footnote("Drag the slider or use the arrow keys to inspect each command. The dashed line shows the predicted reward for the command sent. Random actions bypass the planner.")}
    </section>
    <section class="panel"><h2>Did the model remember?</h2>
      <p class="dek">${v.summary.no_gap === null ? "This is the first encounter with this body. There is no earlier visit to compare." : "A copy paused at the end of the last visit to this body. It started with the same body and exploration schedule when the continuing learner returned."}</p>
      ${stats([
        ["First five seconds", num(v.summary.early)],
        ["Paused copy", num(v.summary.no_gap)],
        ["Full visit", num(v.summary.mean)],
      ])}
      ${footnote(`Trial ${timeline.seed} · first recorded lab lifetime for the 4,002-weight model trained on switches. One trajectory can be unusual. Use the paired comparisons for conclusions.`)}
      ${link("memory?view=joint", "Compare all 24 paired lives")}
    </section>`;
}
function jumpToEvent(v, i, what) {
  if (what === "error") {
    const errors = v.rewards.map((r, j) => Math.abs(r - v.predictions[j]));
    return errors.indexOf(Math.max(...errors));
  }
  const hits = v.crash_count.flatMap((n, j) => (n > (v.crash_count[j - 1] || 0) ? [j] : []));
  return hits.find((j) => j > i) ?? hits[0] ?? i;
}

function roverPage(replay, f, controls) {
  const state = roverState(replay, f);
  const { visit, fixed, learned, updates } = state;
  const labels = Object.fromEntries(
    replay.cases.fixed_slow.map((v, i) => [i + 1, `${i + 1} · Rover ${"ABC"[v.summary.body]}`]),
  );
  const back = fixed.no_gap !== null;
  const title = `Rover ${"ABC"[fixed.body]}${fixed.body === 1 ? " · 100 ms delay" : ""}`;
  return `${section("The two-wheel test", "Two networks control the same three rovers in turn. They get the goal offset and a reward. They have to infer how the wheels respond.")}
    ${controls}
    <article class="panel rover">
      ${figureHead(title, select("updates", "Weight updates", { slow: "Slow", frozen: "Off" }, updates))}
      ${tabs("Choose a visit", "visit", labels, String(visit))}
      ${roverPlot(state)}
      ${footnote("Each square is 25 cm. The numbers show distance to the goal. The arrows show the true heading, hidden from the networks. Small circles mark the starts.")}
    </article>
    <article class="panel">
      ${figureHead(`Visit ${visit} of 6`, openData("Save paths"))}
      <p class="dek">${back ? "This rover resumed where each model left it. A saved copy from the previous visit shows how that model would have done if it had skipped the other bodies." : "This is each model’s first visit to this rover. They start at the same place with the same wiring and exploration commands."} ${updates === "frozen" ? "Memory changes with every step even when weights are frozen." : "Each model updates its weights after every command."}</p>
      ${table(
        ["Memory", "First 5 s", ...(back ? ["Paused copy"] : []), "Full 20 s"],
        [
          [fixed, "Fixed history"],
          [learned, "Learned memory"],
        ].map(([row, name]) => [name, num(row.early), ...(back ? [num(row.no_gap)] : []), num(row.mean)]),
        "Mean reward on this visit",
      )}
      ${footnote(`Both models trained through switches. Trial ${replay.seed} is the first of 48 paired lives, shown regardless of outcome. This is measured motion in simulation.`)}
      <div class="more-notes">${link("experiments?study=fresh&panel=" + (updates === "frozen" ? "12" : "8"), "Compare all 48 lives")}${link("notes?file=rover.md", "How the rover moves")}</div>
    </article>`;
}

function modelPage(data, f) {
  const examples = {
    fixed: "Fixed history",
    learned: "Learned memory",
    centered: "Signal weights",
    life: "One lifetime",
    rover: "Rover replay",
  };
  const mode = valid(f.memory, Object.keys(examples), "fixed");
  const trials = {
    fixed: { body: "arm", model: "motion", method: "slow", seed: data.decision.seed },
    learned: { body: "arm", model: "wire", method: "slow", seed: data.wire_decision.seed },
    centered: { body: "tracker", model: "centered", seed: data.centered_decision.seed },
    life: { body: "lab", model: "wire", method: "slow", seed: data.timeline.seed },
    rover: {
      body: "rovers",
      model: "learned",
      reference: "fixed",
      method: f.updates === "frozen" ? "frozen" : "slow",
      seed: data.rover.seed,
    },
  };
  const controls = `<div class="toolbar">${tabs("Model example", "memory", examples, mode)}${liveLink(trials[mode])}</div>`;
  if (mode === "rover") return roverPage(data.rover, f, controls);
  if (mode === "life") return timelinePage(data.timeline, f, controls);
  const learned = mode === "learned";
  const centered = mode === "centered";
  const d = centered ? data.centered_decision : learned ? data.wire_decision : data.decision;
  const ranked = d.forecasts
    .map(([first, second], i) => ({ i, first, second, score: first + second }))
    .sort((a, b) => b.score - a.score);
  const title = "Inside one decision";
  const rank = valid(
    f.rank,
    ranked.map((_, i) => String(i)),
    "0",
  );
  const proposal = ranked[Number(rank)];
  return `${section(title, centered ? "On the tracker, this network gives each signal a weight based on how it moved. Its first choice comes after the random opening commands." : "The network learns what follows a command. This is the first choice it made after eight random commands on a simulated arm.")}
    ${controls}
    <section class="panel diagram">
      <div class="sequence">${[
        [
          "01",
          "Observe",
          learned
            ? "Eight scrambled readings and eight memory values per wire."
            : `${d.readings.length} scrambled readings and the last ${d.history} command outcomes.`,
        ],
        ["02", "Predict", `A shared model with ${count(d.parameters)} weights forecasts the next two steps.`],
        [
          "03",
          "Choose",
          `It compares ${d.proposals.length} proposals and sends the one with the highest total predicted reward.`,
        ],
        [
          "04",
          centered ? "Adapt" : "Learn",
          centered
            ? "It keeps its network weights fixed and fits a temporary reward estimate to the eight latest outcomes."
            : "After 100 ms it observes the result and adjusts the same weights.",
        ],
      ]
        .map(([n, k, x]) => `<div><span class="step">${n}</span><h2>${k}</h2><p>${x}</p></div>`)
        .join("")}</div>
      ${footnote("The controller holds each candidate constant in imagination. Only the chosen action supplies a real training example.")}
    </section>
    ${
      centered
        ? `<section class="panel">
       ${figureHead("How strongly did each signal count?")}
       <p class="dek">The network compares each signal’s score with the average score before choosing a weight from zero to two. At one, a signal keeps its original strength.</p>
       ${bars(
         d.gains.map((v, i) => ({ title: "Reading " + (i + 1), value: v })),
         { limit: 2, signed: false, label: "Sensor weights at this decision" },
       )}
       ${footnote("After the visit we checked the wiring. Readings 1 and 2 measured velocity. Readings 3 and 4 measured distance to the target along each axis. The network saw only the numbers.")}
       <div class="more-notes">${link("experiments?study=assignment", "What happened when we moved the weights?")}${link("experiments?study=center-check", "See the independent comparison")}</div>
    </section>`
        : ""
    }
    <section class="panel">
      ${figureHead(centered ? "What happened on the tracker?" : "What happened on the arm?", openData("Save decision"))}
      <div class="decision">
        <figure><div class="plane">
        <span class="ylabel">Motor 2</span><span class="xlabel">Motor 1</span>
        ${ranked
          .map(({ i }, k) => {
            const [x, y] = d.proposals[i];
            const label = `Rank ${k + 1} · ${num(x, 2)}, ${num(y, 2)}`;
            return `<button type="button" class="dot ${k === 0 ? "chosen" : ""}" aria-pressed="${String(k) === rank}" aria-label="${label}" title="${label}" data-choice="rank" data-value="${k}" style="left:${50 + x * 43}%;top:${50 - y * 43}%"></button>`;
          })
          .join(
            "",
          )}</div><figcaption>Each dot is a proposed pair of motor commands. The diamond marks the chosen pair.</figcaption></figure>
        <div class="decision-detail">
        ${select("rank", "Command pair", Object.fromEntries(ranked.map((v, i) => [i, `${i + 1} of 25${i === 0 ? " · Chosen" : ""}`])), rank)}
        <dl class="pairs">
          <div><dt>Motor 1 / motor 2</dt><dd>${d.proposals[proposal.i].map((v) => num(v, 2)).join(" / ")}</dd></div>
          <div><dt>Predicted at 100 ms</dt><dd>${num(proposal.first)}</dd></div>
          <div><dt>Predicted at 200 ms</dt><dd>${num(proposal.second)}</dd></div>
          <div><dt>Predicted total</dt><dd>${num(proposal.score)}</dd></div>
          <div><dt>Actual at 100 ms</dt><dd>${rank === "0" ? num(d.observed) : "Untried"}</dd></div>
        </dl></div>
      </div>
      ${footnote(`Trial ${d.seed}, decision ${d.step}. ${ranked[0].score < 0 ? "The network expected a negative total even for its preferred action. " : ""}Predictions for rejected commands have no measured outcome.`)}
      <details><summary>Inspect all ${ranked.length} proposals</summary>
      ${table(
        ["Rank", "Motor 1", "Motor 2", "At 100 ms", "At 200 ms", "Predicted total"],
        ranked.map(({ i, first, second, score }, idx) => [
          i === d.chosen ? "1 · Chosen" : String(idx + 1),
          ...d.proposals[i].map((v) => num(v)),
          num(first),
          num(second),
          num(score),
        ]),
        "Commands ranked by predicted total reward",
      )}</details>
      <details><summary>Compare the ${d.readings.length} readings before and after the action</summary>
      ${table(
        ["Sensor", "Before", "After", "Change"],
        d.readings.map((v, i) => [String(i + 1), num(v), num(d.next[i]), num(d.next[i] - v)]),
        "Observed sensors",
      )}</details>
    </section>
    ${learned ? memoryState(d, f.state) : ""}
    <section class="explain"><strong>What is still fixed?</strong><p>The simulator defines reward. We set the planning horizon, number of candidates, exploration rate and size of the memory. The network learns the relationships between actions, readings and reward. It has no body labels.</p>${link(centered ? "notes?file=balanced.md" : learned ? "notes?file=integration.md&section=can-one-learner-combine-recurrence-and-flexible-wiring" : "notes?file=ports.md", "Read the architecture notes")}</section>`;
}

function jointMemory(result, f, nav) {
  const route = valid(f.route, ["lab", "generated"], "lab");
  const method = valid(f.updates, ["slow", "frozen"], "slow");
  const { models, comparisons } = result[route][method];
  const comparison = comparisons.learned;
  const matched = comparisons.fixed_switch;
  const gains = Object.values(matched.by_init).filter((v) => v > 0).length;
  const labels = {
    fixed: "Fixed history",
    fixed_switch: "Fixed + switches",
    learned: "Learned memory",
    learned_switch: "Learned + switches",
    neutral: "No motor input",
  };
  const names =
    route === "lab"
      ? ["Arm", "Drone", "Arm", "Tracker", "Drone", "Arm"]
      : ["Slide", "Discs", "Slide", "Rotors", "Discs", "Slide"];
  const rows = entries(labels).map(([k, title]) => ({ title, value: models[k].return }));
  return `${section("Learning & memory", "Can one learned memory handle any number of wires and still control a body when it returns?")}
    <div class="toolbar">${nav}</div>
    <section class="panel">
      ${figureHead("One memory rule for every wire", openData("Save scores"))}
      <p class="dek">The network replaces the last eight samples on each wire with eight numbers it learns to update. Both versions learn to predict reward without a body name or a goal label.</p>
      <div class="toolbar">${tabs("Route", "route", { lab: "Lab bodies", generated: "Generated" }, route)}${select("updates", "During the test", { slow: "Slow updates", frozen: "Frozen weights" }, method)}</div>
      <p class="caption">${names.join(" → ")}</p>
      ${bars(rows, { limit: 1, label: "Early reward on returns with flexible wiring" })}
      ${footnote("Mean reward in the first five seconds of the three returns. Higher is better. Models marked “+ switches” experienced body changes during training. All four saw the same physical transitions.")}
      <p class="dek"><strong>With switches during training,</strong> replacing fixed history with learned memory changed return reward by ${delta(matched.difference)}. It helped in ${gains} of ${Object.keys(matched.by_init).length} training runs.${route === "lab" ? ` The drone crashed ${num(models.learned_switch.crashes, 1, false)} times per life with learned memory and ${num(models.fixed_switch.crashes, 1, false)} with fixed history.` : ""}</p>
      ${table(
        ["Memory", "Returns", "Crashes", "Vs. paused", "Parameters"],
        entries(labels).map(([k, title]) => {
          const row = models[k];
          return [title, num(row.return), num(row.crashes, 1, false), delta(row.gap.difference), count(row.parameters)];
        }),
        "Memory comparisons on matched lifetimes",
      )}
      ${footnote("Development · 24 paired lives across six training runs. Crashes cover a two-minute life. “Vs. paused” compares return reward with a copy that skipped the other bodies.")}
    </section>
    <section class="panel">
      <h2>Did learning through changes help?</h2>
      <p class="dek">These differences compare learned memory trained on switches with each alternative. Positive values favor learned memory trained on switches.</p>
      ${table(
        ["Compared with", "Difference", "Wins", "Training runs won"],
        entries(comparisons).map(([k, r]) => [
          labels[k],
          delta(r.difference),
          `${r.wins} / ${r.n}`,
          `${Object.values(r.by_init).filter((v) => v > 0).length} / ${Object.keys(r.by_init).length}`,
        ]),
        "Paired differences against learned memory trained on switches",
      )}
      ${footnote("For the cleanest comparison, look at learned memory with ordinary training. Those two networks differ only in the order of the examples. The fixed-history version has eight more parameters.")}
      ${seedTable(comparison, "Training through changes vs. ordinary training by seed")}
      <details><summary>Inspect all six visits</summary>
      ${table(
        ["Visit", ...Object.values(labels)],
        names.map((name, i) => [
          `${i + 1}. ${name}`,
          ...Object.keys(labels).map((k) => num(models[k].visits[i].early)),
        ]),
        "Early rewards on each visit",
      )}</details>
    </section>
    <aside class="explain"><strong>What changes between bodies?</strong>
      <p>${route === "lab" ? "The arm and drone share a wire count. The tracker changes it, so incompatible memory is cleared." : "All three bodies present five readings and three motors. The learner gets no indication that the body has changed."} The model keeps its weights throughout the two-minute life.</p>
      ${link("model?memory=learned", "Inspect the learned memory on an arm")}
    </aside>`;
}

function memoryPage(data, f) {
  const modes = {
    check: "New family",
    repeat: "Fresh trials",
    returns: "First tests",
    arrivals: "New bodies",
    joint: "Flexible wires",
  };
  const mode = valid(f.view, Object.keys(modes), "check");
  const controls = tabs("Memory study", "view", modes, mode);
  if (mode === "joint") return jointMemory(data.joint, f, controls);
  const validation = mode === "check" || mode === "repeat";
  const arrivals = mode === "arrivals";
  const list = arrivals
    ? data.progression
    : validation
      ? data.confirm.memory[mode === "check" ? "cable" : "original"]
      : data.memory;
  const key = valid(f.rule, Object.keys(list), arrivals ? "base/fast_only" : "switch_gru/slow");
  const r = list[key];
  const options = Object.fromEntries(entries(list).map(([k]) => [k, rule(k)]));
  const names =
    mode === "check"
      ? ["Tether", "Arm", "Tether again", "Drone", "Arm again", "Tether again"]
      : ["Arm", "Delayed arm", "Arm again", "Drone", "Delayed again", "Arm again"];
  const rows = r.visits.map((v, i) => ({
    title: arrivals ? `New arm ${i + 1}` : `${i + 1}. ${names[i]}`,
    key: String(i),
    value: arrivals ? v.carried - v.fresh : v.early,
  }));
  const score = arrivals ? r : r.gap;
  const subtitle = arrivals
    ? "Both copies try each new body with the same eight opening actions. Only one keeps its prior experience."
    : "The same learner visits three bodies in two minutes. Each paused body keeps its pose, goal and wiring while the learner is away.";
  return `${section("Learning & memory", subtitle)}
    <div class="toolbar">${controls}</div>
    ${validation ? memoryFinding(list, mode) : ""}
    <section class="panel" id="visits">
      ${figureHead(arrivals ? "Does experience help on the next body?" : "How well does it control each body?", openData("Save data"))}
      <div class="rule-choice">${select("rule", "Learning rule", options, key)}</div>
      <p class="dek">${
        arrivals
          ? "Change in reward against a fresh copy. Each visit uses a new arm, alternating normal and delayed controls."
          : "Mean reward in the first five seconds of each visit. Each bar averages the same moment across lifetimes. The goal is given to this model."
      }</p>
      ${bars(rows, { limit: arrivals ? undefined : 1, label: arrivals ? "Reward change against a fresh copy" : "Reward by visit" })}
      ${stats(
        arrivals
          ? [
              ["Average change · visits 2–6", delta(r.difference)],
              ["Lives carried learner won", `${r.wins} / ${r.n}`],
              ["Ties", r.ties],
            ]
          : [
              ["Reward on returns", num(r.return)],
              ["Change vs. paused copy", delta(score.difference)],
              ["Lives returning learner won", `${score.wins} / ${score.n}`],
            ],
      )}
      ${footnote(
        arrivals
          ? "The first visit is identical by design. Visits two through six are averaged within each life. A negative value means keeping experience hurt."
          : "At each return a copy resumes the body with no intervening experience. A negative change means time spent in other bodies cost reward.",
      )}
      <details><summary>Inspect the comparison by visit</summary>
        ${table(
          arrivals
            ? ["Encounter", "Experienced", "Fresh", "Difference"]
            : ["Visit", "First 5 s", "Full 20 s", "Paused copy", "Crashes"],
          r.visits.map((v, i) =>
            arrivals
              ? [rows[i].title, num(v.carried), num(v.fresh), delta(v.carried - v.fresh)]
              : [rows[i].title, num(v.early), num(v.mean), num(v.no_gap), num(v.crashes, 1, false)],
          ),
          "Visits",
        )}</details>
      ${seedTable(score)}
    </section>
    <section class="panel">
      ${figureHead("All learning rules")}
      ${footnote(
        arrivals
          ? "Higher differences mean prior experience helped. A tie means the two learners performed equally."
          : "Higher reward and smaller losses against the paused copy are better. A rise in prediction error shows lost accuracy on the pretraining worlds.",
      )}
      ${table(
        arrivals
          ? ["Learning rule", "Change", "Wins", "Ties"]
          : ["Learning rule", "Return reward", "Vs. paused", "Error change"],
        entries(list)
          .sort((a, b) => (arrivals ? b[1].difference - a[1].difference : b[1].return - a[1].return))
          .map(([k, v]) => [
            `<a href="#memory?view=${mode}&amp;rule=${encodeURIComponent(k)}">${esc(rule(k))}</a>`,
            ...(arrivals
              ? [delta(v.difference), v.wins, v.ties]
              : [num(v.return), delta(v.gap.difference), num(v.after - v.source, 4)]),
          ]),
        "All memory approaches",
      )}
    </section>
    ${validation ? mixedTraining(data.mixed) : ""}`;
}

function mixedTraining(results) {
  const update = { fast_only: "Temporary", frozen: "Frozen", slow: "Slow" };
  const rows = entries(results).map(([k, r]) => {
    const [route, method] = k.split(" / ");
    return [
      route === "lab" ? "Lab" : "Generated",
      update[method],
      num(r.ordinary),
      num(r.mixed),
      delta(r.comparison.difference),
      `${r.comparison.wins} / ${r.comparison.n}`,
    ];
  });
  return `<details class="panel"><summary>Did training through changes help the model with flexible wiring?</summary>
  <p>The other model uses eight steps of history. We changed its training examples in a similar way. The advantage was less consistent. Each line compares early reward on returns across 24 paired lives.</p>
  ${table(["Route", "Updates", "Ordinary", "With changes", "Difference", "Wins"], rows, "Changes during pretraining on the flexible interface")}
  ${link("notes?file=integration.md", "How the routes differ")}</details>`;
}

function seedTable(score, title = "See the difference for each training seed") {
  return `<details><summary>${esc(title)}</summary>
    ${table(
      ["Training seed", "Mean reward change"],
      entries(score.by_init).map(([k, v]) => [k, delta(v)]),
      "Training seeds",
    )}
    ${footnote("A training seed determines the starting weights and synthetic experience. Each value averages several paired trials with those same weights.")}</details>`;
}

function memoryFinding(list, mode) {
  const ordinary = list["gated/slow"],
    switched = list["switch_gru/slow"],
    paired = switched.vs_gru;
  const better = Object.values(paired.by_init).filter((x) => x > 0).length;
  return `<section class="panel finding">
  <h2>Training through changes helped on return visits</h2>
  <p>${mode === "check" ? "We held back a body with a loose tether until the final test." : "We repeated the original arm and drone route with new trials."} Two identical recurrent networks learned from the same examples. Each uses a gated recurrent unit (GRU) to decide what to remember. Only one saw the body change in the middle of training sequences.</p>
  ${stats([
    ["Regular training", num(ordinary.return)],
    ["Training with switches", num(switched.return)],
    ["Paired lives won", `${paired.wins} / ${paired.n}`],
  ])}
  ${footnote(`Return reward improved in ${better} of ${Object.keys(paired.by_init).length} independent training runs. A copy that skipped intervening bodies still did better by ${num(-switched.gap.difference, 3, false)}. These are averages over the first five seconds of each return.`)}
  ${seedTable(paired)}</section>`;
}

function controlPage(data, f) {
  const view = valid(f.view, ["bodies", "goals", "signals", "check"], "bodies");
  const controls = tabs(
    "Control study",
    "view",
    { bodies: "Body trials", goals: "Goal changes", signals: "Extra readings", check: "New family" },
    view,
  );
  const title = section(
    "Body control",
    "The model gets anonymous readings, motor commands and the reward that followed each action. No body name is supplied.",
  );
  if (view === "check") return title + `<div class="toolbar">${controls}</div>` + confirmation(data.confirm);
  if (view === "signals") return title + signals(data, f, controls);
  if (view === "goals") return title + goals(data, f, controls);
  const body = valid(f.body, Object.keys(data.control), "arm");
  const result = data.control[body];
  const methods = result.methods;
  const method = valid(f.method, Object.keys(methods), "motion");
  const order = Object.keys(tasks).filter((k) => Object.hasOwn(methods, k));
  const rows = order.map((k) => ({ key: k, title: tasks[k], value: methods[k].mean }));
  const scores = methods[method];
  return `${title}
    <div class="toolbar">${controls} ${select("body", "Body", options([...labBodies, ...generated], bodies), body)}</div>
    <section class="panel">
      ${figureHead(`${esc(bodies[body])} · ${result.sensors} readings, ${result.motors} motor${result.motors === 1 ? "" : "s"}`, openData("Save scores"))}
      ${footnote("Mean reward over 20 seconds. Higher is better. Pick a row to inspect the paired trials below.")}
      ${bars(rows, { limit: 1, filter: "method", selected: method, label: "Mean reward across approaches" })}
      ${footnote("Readings alone predicts reward from the next readings. Motion adds the last eight changes. Reward change treats reward as one more sensor. Frozen weights still use the recent observations." + (methods.supplied ? " The privileged control receives the target channels." : ""))}
    </section>
    <section class="panel">
      <h2>${esc(tasks[method])}</h2>
      ${stats([
        ["Vs. no motor input", delta(scores.difference)],
        ["Trials won", `${scores.wins} / ${scores.n}`],
        ["Crashes or falls per trial", num(scores.crashes, 2, false)],
      ])}
      ${table(
        ["Trial", "Selected", "No input", "Difference"],
        scores.trials.map(([s, v], i) => {
          const base = methods.neutral.trials[i][1];
          return [String(s), num(v), num(base), delta(v - base)];
        }),
        "Paired trials",
      )}
      ${seedTable(scores)}
    </section>
    <section class="explain"><strong>Predicting motion is a separate test</strong><p>The original reward-change network had ${num(result.reading, 4, false)} prediction error on this body's sensors. Predicting no change had ${num(result.persistence, 4, false)} error. Lower is better. Good forecasts alone do not guarantee useful control.</p>
    ${link("notes?file=ports.md", "How the interfaces work")}</section>`;
}

function goals(data, f, controls) {
  const body = valid(f.body, ["slide", "contact"], "slide");
  const tests = data.objectives.filter((r) => r.body === body && r.method === "slow");
  const labels = {
    fixed: "Ordinary training",
    fixed_varied: "Varied goals",
    temporary: "Reward memory",
    temporary_varied: "Memory + varied goals",
  };
  const rows = entries(labels).map(([k, title]) => {
    const pick = (t) => tests.find((r) => r.model === k && r.task === t);
    return {
      title,
      value: pick("reversal").mean,
      centered: pick("centered").mean,
      moved: pick("shifted").mean,
      ...pick("reversal"),
    };
  });
  return `<div class="toolbar">${controls} ${select("body", "Body", options(["slide", "contact"], bodies), body)}</div>
  <section class="panel">${figureHead("What if the goal changes without warning?", openData("Save scores"))}
    <p class="dek">The readings and physics stay the same. After 10 seconds, a different location starts earning the highest reward. The learner receives the new scores without being told the goal moved.</p>
    ${bars(rows, { limit: 0.5, label: "Mean reward over the full reversal test" })}
    ${footnote("Whole 20-second reward for the reversal. Slow weight updates in all four comparisons.")}
    ${table(
      ["Training", "Original goal", "Shifted goal", "Reversal · 10–15 s", "Reversal · 15–20 s"],
      rows.map((r) => [r.title, num(r.centered), num(r.moved), num(r.quarter3), num(r.quarter4)]),
      "Reward by objective",
    )}
  </section>
  <section class="explain"><strong>Why test two bodies?</strong>
  <p>All readings matter for the sliding body. The colliding discs include three extra readings. Fitting the last eight rewards helped on the simpler interface and struggled with the extra signals.</p>
  ${link(`control?view=signals&body=${body}`, "What happens if we vary the number of readings?")}</section>`;
}

function signals(data, f, controls) {
  const body = valid(f.body, generated, "slide");
  const byBody = (rows) => rows.filter((r) => r.body === body);
  const channel = byBody(data.channels);
  const rows = byBody(data.relevance);
  const effects = data.gain_effects["5 readings"];
  const layout = (r) => `${r.sensors} readings · ${r.motors} motors`;
  function comparison(rows, a, b) {
    return table(
      ["Interface", a, b, "Change", "Wins"],
      rows.map((r) => [
        layout(r),
        num(r.baseline),
        num(r.test),
        delta(r.comparison.difference),
        `${r.comparison.wins} / ${r.comparison.n}`,
      ]),
      "Paired reward after the goal changed",
    );
  }
  return `<div class="toolbar">${controls} ${select("body", "Body", options(generated, bodies), body)}</div>
  <section class="panel">
    ${figureHead("Can it learn which readings matter?", openData("Save scores"))}
    <p class="dek">The best location changes halfway through the trial. Two signals tell the model where it is relative to the original target. The others measure motion or position. Every wire starts with the same weight.</p>
    ${bars(
      rows.map((r) => ({ title: layout(r), value: r.comparison.difference })),
      { limit: 0.3, label: "Change in reward from learning to weight each reading" },
    )}
    ${footnote("Change from equal weights to learned weights. Both models remember the last eight rewards. Higher is better. Each row averages 24 matched trials over the ten seconds after the goal moved.")}
    ${comparison(rows, "Equal", "Learned")}
    <details><summary>Across all four bodies</summary>
      <p>With five readings, the average improved in ${Object.values(effects.by_init).filter((x) => x > 0).length} of ${Object.keys(effects.by_init).length} training runs. Individual trials varied.</p>
      ${table(
        ["Visible signals", "Mean change", "Wins"],
        entries(data.gain_effects).map(([k, r]) => [k, delta(r.difference), `${r.wins} / ${r.n}`]),
        "Effects averaged across families and motor counts",
      )}
      ${footnote("We average the four bodies and both motor counts within each trial before comparing the 24 trials. These are development results.")}
    </details>
  </section>
  ${
    channel.length
      ? `<section class="panel">
    <h2>Why change how readings are weighted?</h2>
    <p class="dek">In an earlier test we added three readings to the same body. The advantage of remembering rewards disappeared at both motor counts. The physics and the first two readings stayed the same.</p>
    ${comparison(channel, "Without memory", "With memory")}
    ${footnote("Separate trials with equal weighting. A third motor receives zero in the two-motor versions.")}
  </section>`
      : ""
  }
  <section class="panel">
    <h2>Do the weights follow the right signals?</h2>
    <p class="dek">We scrambled the wires and froze the network. Giving each wire its own weight worked better than averaging the weights or moving each one to a different wire. That advantage faded when we changed the units on three readings.</p>
    ${table(
      ["Extra readings", "Own weight", "Average", "Moved"],
      data.alignment.map((r) => [
        r.scale === 1 ? "Original" : "Quarter size",
        ...["aligned", "mean", "rotated"].map((k) => num(r.scores[k])),
      ]),
      "Frozen controller with scrambled wires",
    )}
    ${footnote("Each of 24 trials averages all four bodies. Within a trial, all approaches start with identical bodies. Only the displayed units change between rows.")}
    <details><summary>Did training with varied units fix this?</summary>
      <p>It helped when all test wires had random units. It hurt on the quarter-size test and on the tracker. We kept the original training as the reference.</p>
      ${table(
        ["Test", "Original training", "Varied units", "Change"],
        entries({ ...data.units.generated, ...data.units.native }).map(([k, r]) => [
          bodies[k] || { original: "Original units", quarter: "Quarter size", random: "Random units" }[k],
          num(r.original),
          num(r.varied),
          delta(r.comparison.difference),
        ]),
        "Varied sensor units in training",
      )}
      ${footnote("The first three rows average reward after the goal reversal over four generated bodies. The last five use whole visits with the original lab rewards. Compare columns within a row.")}
    </details>
  </section>
  <section class="explain"><strong>What can it see?</strong>
    <p>The same learned function looks at the last eight changes on each wire. It has no list of relevant sensors. The simulator defines the reward formula. Only the resulting score reaches the learner.</p>
    ${link("notes?file=integration.md", "Read the checks on sensor weighting")}
  </section>`;
}

function confirmation(confirm) {
  const labels = {
    motion: "Readings + motion",
    motion_frozen: "Same weights frozen",
    scratch: "From scratch",
    delta: "Reward change",
    temporary_varied: "Memory + varied goals",
    neutral: "No motor input",
    random: "Random commands",
  };
  const rows = entries(labels).map(([key, title]) => ({ title, key, value: confirm.control[key].cable.mean }));
  const motion = confirm.control.motion;
  return `<section class="panel">${figureHead("Can it control a tethered body?", openData("Save scores"))}
    <p class="dek">The new body has two masses linked by a cable that pulls only when taut. Training never included this mechanism or this combination of five readings and three motors.</p>
    ${bars(rows, { limit: 1, label: "Mean reward over three visits to the tethered body" })}
    ${stats([
      ["Vs. no motor input", delta(motion.cable.comparison.difference)],
      ["Paired lives won", `${motion.cable.comparison.wins} / ${motion.cable.comparison.n}`],
      ["Vs. frozen weights", delta(motion.cable.vs_frozen.difference)],
    ])}
    ${footnote("The summary compares the readings and motion model with two controls. Each trial follows one learner across the tethered body, arm and cart with a pole.")}
    ${seedTable(motion.cable.comparison)}
    ${table(
      ["Method", "Tether", "Arm", "Cart & pole", "Falls on cart"],
      rows.map((row) => {
        const r = confirm.control[row.key];
        return [row.title, num(r.cable.mean), num(r.arm.mean), num(r.cartpole.mean), num(r.cartpole.crashes, 2, false)];
      }),
      "Native reward by interface",
    )}
  </section>
  <section class="panel"><h2>What happens when the hidden goal reverses?</h2>
    ${footnote("Both models trained on varied goals. This separate test compares reward during the ten seconds following a reversal.")}
    ${table(
      ["Readings / motors", "With memory", "Without", "Difference", "Wins"],
      entries(confirm.reversals).map(([k, r]) => [
        k,
        num(r.temporary),
        num(r.fixed),
        delta(r.comparison.difference),
        `${r.comparison.wins} / ${r.comparison.n}`,
      ]),
      "Changed target on the tethered body",
    )}
    ${link("notes?file=confirmation.md", "Read the confirmation plan")}
  </section>`;
}

const comparisons = {
  width: ["small", "anchor", "large"],
  unique: ["steps_256", "steps_1024", "anchor", "steps_16384"],
  passes: ["passes_256", "passes_1024", "anchor", "passes_16384"],
  physics: ["narrow_fixed", "narrow", "fixed", "anchor"],
  check: ["anchor", "large", "narrow", "steps_16384"],
};
const scaleNotes = {
  width: "The same 131,072 transitions and 8,192 training updates for every width.",
  unique: "Each model gets 8,192 updates. Smaller datasets are repeated more often.",
  passes: "Each training episode is seen eight times. More data also means more computation.",
  physics: "One kind of body or four, with fixed or randomized physics. The data and update counts are identical.",
  check:
    "All four conditions are tested on 48 new tethered bodies, with the same goal information and 8,192 training updates.",
};
const caseLabels = {
  narrow_fixed: "One family · fixed",
  narrow: "One family · varied",
  fixed: "Four families · fixed",
  anchor: "Four families · varied",
};
function scalePage(data, f) {
  const view = valid(f.view, Object.keys(comparisons), "width");
  const test = view === "check";
  const list = test ? data.confirm.scale : data.scale;
  const metric = test ? "cable" : valid(f.metric, ["arm", "delayed_arm", "raw_drone", "source"], "arm");
  const error = metric === "source";
  const rows = comparisons[view].map((key) => {
    const row = list[key];
    const title =
      view === "physics"
        ? caseLabels[key]
        : test
          ? { anchor: "Original", large: "Wider network", narrow: "Sliding bodies only", steps_16384: "4× experience" }[
              key
            ]
          : view === "width"
            ? count(row.parameters) + " weights"
            : count(row.episodes) + " episodes";
    const value = error ? row.source : row.bodies[metric].early;
    return { key, title, value, text: num(value, error ? 5 : 3, !error), row };
  });
  return `${section("Pretraining", "What changes when the network gets more weights, more experience or more varied physics?")}
    <div class="toolbar">${tabs("Training comparison", "view", { width: "Model size", unique: "Equal steps", passes: "Equal passes", physics: "Diversity", check: "New family" }, view)}
    ${test ? "" : select("metric", "Measure", { arm: "Arm reward", delayed_arm: "Delayed arm reward", raw_drone: "Drone reward", source: "Prediction error" }, metric)}</div>
    <section class="panel">
      ${figureHead(error ? "Prediction error on fresh training worlds" : esc(bodies[metric]) + " · first five seconds", openData("Save data"))}
      <p class="dek">${scaleNotes[view]}</p>
      ${bars(rows, { signed: !error, label: error ? "Prediction error" : "First-five-second reward" })}
      ${footnote(error ? "Lower error is better. Each model sees the same four families during this separate prediction test." : "Higher reward is better. These comparisons use frozen weights and give the model the goal.")}
      ${table(
        [
          "Condition",
          "Weights",
          "Transitions",
          "Updates",
          "Prediction error",
          ...(error ? [] : ["Early reward", "Full reward", "Crashes"]),
        ],
        rows.map(({ title, row }) => [
          title,
          count(row.parameters),
          count(row.unique),
          count(row.updates),
          num(row.source, 5, false),
          ...(error
            ? []
            : [num(row.bodies[metric].early), num(row.bodies[metric].mean), num(row.bodies[metric].crashes, 1, false)]),
        ]),
        "Training budgets and results",
      )}
      ${
        test
          ? table(
              ["Condition", "Change from original", "Wins"],
              rows
                .slice(1)
                .map(({ title, row }) => [
                  title,
                  delta(row.comparison.difference),
                  `${row.comparison.wins} / ${row.comparison.n}`,
                ]),
              "New-family differences",
            )
          : ""
      }
    </section>
    <section class="explain"><strong>Why keep training steps separate?</strong>
      <p>Each episode contains 32 transitions. One update uses 128 examples. Repeating the same examples tests additional practice. New examples expose the model to different physical situations.</p>
      ${link("notes?file=worlds.md", "Explore the generated worlds")}
    </section>`;
}

const topics = {
  all: "All",
  memory: "Memory",
  control: "Signals & reward",
  scale: "Prediction",
  model: "Transfer",
};
const studyTopic = {
  "center-path": "scale",
  "motor-switch": "memory",
  candidates: "control",
  "memory-probe": "memory",
  "meta-fit": "memory",
  cadence: "memory",
  stream: "memory",
  "wire-probe": "control",
  balanced: "control",
  "center-check": "control",
  "action-effect": "scale",
  branches: "scale",
  multistep: "scale",
  "mixed-horizon": "scale",
  fresh: "model",
  "wire-path": "model",
  "delay-check": "model",
  "delay-path": "model",
  "wire-confirm": "model",
  ring: "control",
  "reward-space": "control",
  assignment: "control",
  "episode-replay": "memory",
  drives: "model",
  "signal-scale": "model",
};

function testsPage(data, f) {
  const key = valid(f.study, Object.keys(data.studies), "");
  const topic = valid(f.topic, Object.keys(topics), "all");
  const back = "experiments" + (topic === "all" ? "" : "?topic=" + topic);
  if (!key) {
    const studies = entries(data.studies).filter(([id]) => topic === "all" || studyTopic[id] === topic);
    return `${section("Model tests", "What changes when we train the network differently? Choose a question to see how the models performed on matched trials.")}
      <div class="toolbar">${tabs("Research topic", "topic", topics, topic)}
        ${link("notes?file=comparisons.md", "All measurements")}</div>
      <section class="questions catalog" aria-label="Model tests">
      ${studies.map(([id, s]) => `<a href="#experiments?study=${id}${topic === "all" ? "" : "&amp;topic=" + topic}"><div>${icon(studyTopic[id])}<h3>${esc(s.title)}</h3>${icon("arrow")}</div><p>${esc(s.finding)}</p></a>`).join("")}
      </section>`;
  }
  const study = data.studies[key];
  const tests = Object.fromEntries(entries(data.studies).map(([k, d]) => [k, d.title]));
  const measures = Object.fromEntries(study.panels.map((p, i) => [String(i), p.title]));
  const index = valid(f.panel, Object.keys(measures), "0");
  const p = study.panels[Number(index)];
  const comparison = entries(p.rows).filter(([k]) => k !== p.base);
  const choice = valid(
    f.variant,
    comparison.map(([k]) => k),
    p.focus,
  );
  const base = p.rows[p.base],
    row = p.rows[choice];
  const seeds = entries(row.by_init);
  const positive = seeds.filter(([, v]) => v > 0).length;
  const max = Math.max(...comparison.map(([, r]) => Math.abs(r.gain)));
  const digits = max > 0 && max < 0.02 ? 5 : 3;
  const fmt = (v) => num(v, digits);
  const gain = (v) => `<span class="number ${v > 0 ? "up" : v < 0 ? "down" : ""}">${fmt(v)}</span>`;
  const rows = comparison.map(([k, r]) => ({ title: k, key: k, value: r.gain, text: fmt(r.gain) }));
  const launch = p.live ? liveLink(p.live) : "";
  const units = row.n === seeds.length ? "training runs" : "paired trials";
  const scope =
    row.n === seeds.length
      ? ["drives", "signal-scale"].includes(key)
        ? "The six training runs use the same recordings. They measure variation in the model. The experiments never sent commands to hardware."
        : "Each trained model contributes one score."
      : `Each of the ${seeds.length} training runs contributes ${row.n / seeds.length} paired trials. Trials from the same model share weights.`;
  return `${section(esc(study.title), esc(study.finding))}
      <div class="toolbar study-picker">${select("study", "Question", tests, key)}${link(back, "All tests")}</div>
      <article class="panel test-detail">
        ${figureHead(esc(p.metric), select("panel", "Measure", measures, index))}
        <p class="dek">Compared with <strong>${esc(p.base)}</strong>. ${p.lower ? "Lower values are better. A positive bar means a reduction." : "A positive bar means a higher score."} ${rows.length > 1 ? "Select a bar to see the paired result." : ""}</p>
        ${bars(rows, { filter: rows.length > 1 ? "variant" : null, selected: choice, label: "Gain compared with " + p.base })}
        <div class="legend"><span>Worse</span><strong>${p.lower ? "Reduction" : "Gain"} vs. reference</strong><span>Better</span></div>
        <div class="test-answer" aria-live="polite">
          ${stats([
            [p.base, num(base.mean, digits, false)],
            [choice, num(row.mean, digits, false)],
            ["Gain", gain(row.gain)],
          ])}
          <p class="dek"><strong>${esc(choice)}</strong> won ${row.wins} of ${row.n} ${units}${row.ties ? ` and tied ${row.ties}` : ""}. ${row.n > seeds.length ? `The average improved in ${positive} of ${seeds.length} training runs.` : ""}</p>
        </div>
        <details><summary>Compare all scores and training runs</summary>
          ${table(
            ["Method", "Mean", "Gain", "Wins", "Ties"],
            entries(p.rows).map(([k, r]) => [
              esc(k),
              num(r.mean, 6, false),
              ...(k === p.base ? ["—", "—", "—"] : [gain(r.gain), r.wins + " / " + r.n, r.ties]),
            ]),
            p.metric,
          )}
          ${table(
            ["Training seed", ...comparison.map(([name]) => name)],
            seeds.map(([seed]) => [seed, ...comparison.map(([, r]) => gain(r.by_init[seed]))]),
            "Paired gain for each training run",
          )}
          ${footnote("The second table shows the gain for each method over " + esc(p.base) + ". " + scope + " The calculations use unrounded scores.")}
        </details>
      </article>
      <article class="panel"><h2>What changed?</h2><p class="dek">${esc(study.method)}</p>
      <div class="more-notes">${launch}${link("notes?file=" + key + ".md", "Read the test design")}${key === "fresh" ? link("model?memory=rover", "Watch both paths") : key === "center-check" || key === "assignment" ? link("model?memory=centered", "Inspect the sensor weights") : ""}${openData("Save all measures")}</div></article>`;
}

export const notes = {
  "README.md": "Research decisions and next steps",
  "live.md": "Watching a live 3D trial",
  "center-path.md": "Training at the planning horizon",
  "polar.md": "A turning arm with a sliding joint",
  "motor-switch.md": "Silent motor reversal",
  "candidates.md": "Checking alternative commands",
  "findings.md": "What the follow-ups changed",
  "signal-scale.md": "When sensors use unfamiliar units",
  "drives.md": "Predicting measured motor speed",
  "assignment.md": "Which signal weights matter?",
  "episode-replay.md": "Replaying experience during a life",
  "reward-space.md": "Learning a wider range of rewards",
  "delay-path.md": "Do longer forecasts reveal a delay?",
  "ring.md": "Can the same body learn a new task?",
  "wire-confirm.md": "Repeating the combined model test",
  "delay-check.md": "Learning hidden motor delays",
  "comparisons.md": "Model tests and paired results",
  "transfer-evidence.md": "What if the simulation was wrong?",
  "fresh.md": "Four tests on an unseen rover",
  "rover.md": "How the rover moves",
  "center-check.md": "Repeating the motion comparison",
  "balanced.md": "Can sensor weights recover?",
  "cadence.md": "Timing of changes",
  "stream.md": "Keeping training memory",
  "action-effect.md": "Opposite commands",
  "multistep.md": "Longer forecasts",
  "mixed-horizon.md": "Combining short and long forecasts",
  "wire-path.md": "Multi-step training with shared memory",
  "results.md": "All measurements",
  "confirmation.md": "New family test plan",
  "protocol.md": "Design and controls",
  "literature.md": "Evidence from other research",
  "memory-probe.md": "How often should the body change?",
  "meta-fit.md": "Training the starting weights for adaptation",
  "wire-probe.md": "Which readings predict reward?",
  "branches.md": "Can a model generate useful experience?",
  "integration.md": "Switches and extra readings",
  "reproduce.md": "Reproduce the experiments",
  "ports.md": "How channels share one network",
  "goals.md": "Changing the goal",
  "worlds.md": "How the worlds are generated",
  "progression.md": "New bodies versus a fresh start",
  "switch-training.md": "Learning a change of body",
  "recurrent.md": "Recurrent memory",
  "gated.md": "Gated memory",
  "plasticity.md": "Ways to change a connection",
  "timescales.md": "Temporary and lasting changes",
  "calibration.md": "Fitting the learning rate",
  "retention.md": "Protecting old knowledge",
  "meta.md": "Learning speed during a life",
};
function notebook(data, f) {
  const file = valid(f.file, Object.keys(notes), "README.md");
  return `${section("Research notebook", "The experiments, design choices and failures behind the charts.")}
    <div class="toolbar">${select("file", "Open a note", notes, file)}
      ${
        snapshot
          ? `<a class="arrow" href="data:text/markdown;charset=utf-8,${encodeURIComponent(snapshot.notes[file])}" download="${file}">Save Markdown</a>`
          : `<a class="arrow" href="/api/notes/round-5/${file}" target="_blank" rel="noopener">Open source ↗</a>`
      }</div>
    <article class="panel prose" id="note" data-file="${file}" aria-live="polite"><p>Loading this note…</p></article>
    <div class="more-notes"><button type="button" class="button" id="top">Back to top</button>${link("notes?file=protocol.md", "Experiment design")}<a href="${researchLink("TREE.md")}">Research tree ↗</a>
      <a href="${researchLink("round-4/README.md")}">Earlier pilot ↗</a></div>`;
}
const renderers = {
  overview,
  model: modelPage,
  memory: memoryPage,
  control: controlPage,
  scale: scalePage,
  experiments: testsPage,
  notes: notebook,
};

export function parseRoute(hash) {
  const [route, params] = hash.replace(/^#/, "").split("?");
  return {
    page: valid(route, Object.keys(pages), "overview"),
    filters: Object.fromEntries(new URLSearchParams(params)),
  };
}
export function nav(page) {
  return entries(pages)
    .map(
      ([k, v]) =>
        `${k === "memory" ? "<h2>Experiments</h2>" : ""}${k === "notes" ? "<h2>Reference</h2>" : ""}<a href="#${k}"${page === k ? ' aria-current="page"' : ""}>${icon(k)}${esc(v)}</a>`,
    )
    .join("");
}
export function render(data, hash) {
  const { page, filters } = parseRoute(hash);
  const study = valid(filters.study, Object.keys(data.studies), "");
  const external = page === "experiments" && ["drives", "signal-scale"].includes(study);
  const scope = external
    ? "Recorded hardware"
    : page === "notes" || (page === "experiments" && !study)
      ? "Saved research"
      : "Simulation only";
  return `<div class="eyebrow"><span>Round 5</span><span class="slash">/</span><span>${pages[page]}</span><span class="scope">${scope}</span></div>${renderers[page](data, filters)}`;
}

export function noteHref(href) {
  // Allow same-folder notebook pages, other project research notes and source links.
  if (!href || href.startsWith("#") || /[\u0000-\u0020\\]/.test(href)) return "";
  let url;
  try {
    url = new URL(href, "https://lab.invalid/research/round-5/");
  } catch {
    return "";
  }
  if (url.origin === "http://127.0.0.1:8770" && url.pathname === "/dashboard.html") return url.hash || "#overview";
  if (!snapshot && url.origin === "http://127.0.0.1:8770" && url.pathname === "/live.html")
    return "live.html" + url.search;
  if (/^https?:\/\//i.test(href)) return url.href;
  if (url.origin !== "https://lab.invalid") return "";
  const parts = url.pathname.split("/");
  if (parts[1] === "research" && parts[2] === "round-5" && parts.length === 4 && Object.hasOwn(notes, parts[3])) {
    const section = url.hash.slice(1);
    return `#notes?file=${parts[3]}${section ? "&section=" + encodeURIComponent(section) : ""}`;
  }
  if (parts[1] === "research" && url.pathname.endsWith(".md")) return researchLink(parts.slice(2).join("/"));
  const kind = url.pathname.endsWith("/data") ? "tree" : "blob";
  return `${repository}/${kind}/main${url.pathname}${url.hash}`;
}
export function headingId(text) {
  return text
    .toLowerCase()
    .trim()
    .replace(/[^\p{L}\p{N}\s_-]/gu, "")
    .replace(/\s/g, "-");
}
function indexNote(node, file, section) {
  const chapters = [...node.querySelectorAll("h3,h4")];
  const headings = new Map();
  for (const heading of chapters) {
    const base = headingId(heading.textContent);
    let id = base;
    for (let i = 1; headings.has(id); i++) id = base + "-" + i;
    heading.id = "chapter-" + id;
    heading.tabIndex = -1;
    headings.set(id, heading);
  }
  if (chapters.length > 1) {
    const toc = document.createElement("details");
    toc.className = "chapters";
    const links = [...headings]
      .map(
        ([id, h]) =>
          `<a class="${h.tagName === "H4" ? "subsection" : "topic"}" href="#notes?file=${file}&amp;section=${encodeURIComponent(id)}">${esc(h.textContent)}</a>`,
      )
      .join("");
    toc.innerHTML = `<summary>Jump to a section</summary><nav aria-label="In this note">${links}</nav>`;
    node.querySelector("h2")?.after(toc);
  }
  const target = headings.get(section);
  if (target && node.isConnected) {
    target.scrollIntoView();
    target.focus({ preventScroll: true });
  }
}
async function loadNote(node, section) {
  const file = node.dataset.file;
  if (!Object.hasOwn(notes, file)) return;
  try {
    let source = snapshot?.notes[file];
    if (!snapshot) {
      const response = await fetch(`/api/notes/round-5/${file}`);
      if (!response.ok) throw new Error("Missing file");
      source = await response.text();
    }
    node.innerHTML = markdown(source);
    for (const a of node.querySelectorAll("a[href]")) {
      const href = noteHref(a.getAttribute("href"));
      if (!href) {
        a.replaceWith(a.textContent);
        continue;
      }
      a.setAttribute("href", href);
      if (href.startsWith("#")) a.removeAttribute("target");
    }
    for (const wrap of node.querySelectorAll(".md-table")) {
      wrap.className = "table-wrap";
      wrap.tabIndex = 0;
      wrap.setAttribute("role", "region");
      wrap.setAttribute("aria-label", wrap.querySelector("th")?.textContent || "Result table");
    }
    indexNote(node, file, section);
  } catch {
    node.innerHTML =
      '<p role="alert">This note could not be loaded.</p><button class="button" type="button" id="retry">Try again</button>';
  }
}

export function downloadData(data, hash) {
  const { page, filters: f } = parseRoute(hash);
  if (page === "experiments") return Object.hasOwn(data.studies, f.study) ? data.studies[f.study] : data.studies;
  if (page === "model" && f.memory === "centered") return data.centered_decision;
  if (page === "model" && f.memory === "rover") return data.rover;
  if (page === "model")
    return f.memory === "life" ? data.timeline : f.memory === "learned" ? data.wire_decision : data.decision;
  if (page === "overview" || page === "notes") return data;
  if (page === "memory" && f.view === "joint")
    return data.joint[valid(f.route, ["lab", "generated"], "lab")][valid(f.updates, ["slow", "frozen"], "slow")];
  if (page === "memory")
    return f.view === "arrivals"
      ? data.progression
      : f.view === "returns"
        ? data.memory
        : { memory: data.confirm.memory[f.view === "repeat" ? "original" : "cable"], mixed: data.mixed };
  if (page === "control")
    return f.view === "check"
      ? { control: data.confirm.control, reversals: data.confirm.reversals }
      : f.view === "signals"
        ? {
            channels: data.channels,
            effects: data.effects,
            relevance: data.relevance,
            gain_effects: data.gain_effects,
            alignment: data.alignment,
            units: data.units,
          }
        : f.view === "goals"
          ? data.objectives
          : data.control[valid(f.body, Object.keys(data.control), "arm")];
  return f.view === "check" ? data.confirm.scale : data.scale;
}

function download(data) {
  const blob = new Blob([JSON.stringify(downloadData(data, location.hash), null, 2) + "\n"], {
    type: "application/json",
  });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `living-lab-${parseRoute(location.hash).page}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
function start(data) {
  const rail = document.getElementById("rail"),
    content = document.getElementById("content"),
    menu = document.getElementById("menu");
  let previous, focusSelector, stopPlayback;
  function showMenu(open) {
    rail.classList.toggle("expanded", open);
    menu.setAttribute("aria-expanded", String(open));
    menu.textContent = open ? "Close" : "Menu";
  }
  function change(key, value, source) {
    if (source.getAttribute("aria-pressed") === "true") return;
    const { page, filters } = parseRoute(location.hash);
    const params = new URLSearchParams(filters);
    if (key === "view") for (const k of ["metric", "method", "body", "rule", "route", "updates"]) params.delete(k);
    if (key === "set") params.delete("body");
    if (key === "memory") {
      params.delete("rank");
      params.delete("state");
      params.delete("visit");
      params.delete("step");
    }
    if (key === "visit") params.delete("step");
    if (key === "memory" || key === "visit") params.delete("frame");
    if (key === "memory") params.delete("updates");
    if (key === "study") {
      params.delete("panel");
      params.delete("topic");
    }
    if (key === "panel" || key === "study") params.delete("variant");
    if (key === "file") params.delete("section");
    params.set(key, value);
    const next = `#${page}?${params}`;
    if (next === location.hash) return;
    focusSelector = source.matches("[data-jump]")
      ? `[data-jump="${source.dataset.jump}"]`
      : source.matches("[data-filter]")
        ? `[data-filter="${key}"]`
        : `[data-choice="${key}"][aria-pressed=true]`;
    location.hash = next;
  }
  function draw() {
    const { page, filters } = parseRoute(location.hash);
    stopPlayback?.();
    stopPlayback = undefined;
    document.title = pages[page] + " · Living Lab";
    document.getElementById("primary").innerHTML = nav(page);
    content.innerHTML = render(data, location.hash);
    if (page === "model" && filters.memory === "rover") {
      stopPlayback = mountRover(roverState(data.rover, filters), (frame) => {
        const params = new URLSearchParams(filters);
        params.set("frame", String(frame));
        try {
          window.history.replaceState(null, "", "#model?" + params);
        } catch (error) {
          // Local files can deny History access. Playback can still continue.
          if (error.name !== "SecurityError") throw error;
        }
      });
    }
    showMenu(false);
    if (focusSelector && previous === page) {
      content.querySelector(focusSelector)?.focus({ preventScroll: true });
    } else if ((previous !== undefined || (page === "memory" && filters.rule)) && location.hash !== "#content") {
      if (page === "memory" && filters.rule && document.getElementById("visits")) {
        document.getElementById("visits").scrollIntoView();
        document.getElementById("rule").focus({ preventScroll: true });
      } else {
        window.scrollTo(0, 0);
        content.focus({ preventScroll: true });
      }
    }
    previous = page;
    focusSelector = undefined;
    const note = document.getElementById("note");
    if (note) loadNote(note, filters.section);
  }
  window.addEventListener("hashchange", draw);
  menu.addEventListener("click", () => showMenu(!rail.classList.contains("expanded")));
  rail.addEventListener("click", (e) => {
    if (e.target.closest("a")) showMenu(false);
  });
  document.querySelector(".skip").addEventListener("click", (e) => {
    e.preventDefault();
    content.focus();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && rail.classList.contains("expanded")) {
      showMenu(false);
      menu.focus();
    }
  });
  content.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    if (button.dataset.jump) {
      const { current, index } = timelineVisit(data.timeline, parseRoute(location.hash).filters);
      change("step", String(1 + jumpToEvent(current, index, button.dataset.jump)), button);
    } else if (button.dataset.choice) change(button.dataset.choice, button.dataset.value, button);
    else if (button.id === "export") download(data);
    else if (button.id === "top") {
      window.scrollTo(0, 0);
      document.getElementById("file").focus({ preventScroll: true });
    } else if (button.id === "retry") draw();
  });
  content.addEventListener("input", (e) => {
    if (e.target.id !== "step") return;
    const { current, n } = timelineVisit(data.timeline, parseRoute(location.hash).filters);
    const i = Number(e.target.value) - 1;
    document.getElementById("timecursor").style.left = `${(100 * i) / (n - 1)}%`;
    document.getElementById("life-event").innerHTML = eventDetails(current, i, data.timeline.step_ms);
  });
  content.addEventListener("change", (e) => {
    if (e.target.dataset.filter) change(e.target.dataset.filter, e.target.value, e.target);
  });
  draw();
}

async function boot() {
  try {
    const embedded = document.getElementById("study-snapshot");
    if (embedded) snapshot = JSON.parse(embedded.textContent);
    let study = snapshot?.study;
    if (!snapshot) {
      const response = await fetch("study.json");
      if (!response.ok) throw new Error("Study data unavailable");
      study = await response.json();
    }
    if (study.version !== 1) throw new Error("Unknown study version");
    start(study);
  } catch (error) {
    console.error(error);
    document.getElementById("content").innerHTML =
      '<section class="panel state" role="alert"><h1>The measurements could not load</h1><p>Check that the lab is running. Your live session is unaffected.</p><button id="reload" type="button" class="button">Try again</button> <a href="results.html">Benchmark archive</a></section>';
    document.getElementById("reload").onclick = () => location.reload();
  }
}
if (typeof document !== "undefined") boot();
