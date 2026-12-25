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
import { researchTrials } from "./live-core.js";
import { loopPage, moveLoopMarker, moveWire, wirePage } from "./study-loop.js";

let snapshot = null;
const repository = "https://github.com/Samuelk0nrad/living-neural-network";
const researchLink = (path) => (snapshot ? `${repository}/blob/main/research/${path}` : `/api/notes/${path}`);

export const pages = {
  overview: "Overview",
  model: "How it works",
  research: "Model research",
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

function liveLink(config, label = "Watch live in 3D") {
  if (snapshot) return "";
  return `<a class="arrow watch-now" href="live.html?${esc(new URLSearchParams(config).toString())}">${esc(label)} ↗</a>`;
}

const sets = {
  sampling: "Actions",
  gpu: "Large 341",
  adaptive: "Adaptive",
  files: "Live files",
  movement: "Motion",
  planning: "Planning",
  transfer: "Training",
  practice: "Practice",
  timing: "Timing",
  latency: "Delay",
  lab: "Lab",
  generated: "Worlds",
};
const groupTabs = (set) =>
  tabs("Study", "set", sets, set) +
  `<div class="study-select">${select(
    "set",
    "Study",
    {
      ...sets,
      sampling: "Command sizes",
      gpu: "Large 341 · GPU training",
      adaptive: "Adaptive reward history",
      files: "Live checkpoints",
      movement: "Learning motion",
      transfer: "Shared training",
      practice: "Extra practice",
      latency: "Motor delay",
      lab: "Lab bodies",
      generated: "Generated worlds",
    },
    set,
  )}</div>`;
const experiments = {
  planning: {
    title: "Planning from the start",
    model: "immediate",
    seed: 48000,
    body: "rover",
    note: "planning",
    limit: 0.15,
    references: { scheduled: "scheduled", neutral: "neutral" },
    question:
      "Should the model choose every move or start by trying random commands? Both controllers use the same trained weights.",
    description:
      "Every 100 ms the model compares 25 possible commands and predicts the next 200 ms. Explore first replaces the initial eight moves and about 15% of later moves with random commands. This study used fresh trials after the training study.",
  },
  transfer: {
    title: "Transfer model",
    model: "transfer",
    seed: 46000,
    body: "polar",
    note: "README",
    limit: 0.75,
    references: {
      centered: "baseline",
      neutral: "neutral",
      random: "random",
      live: "centered",
      path: "path360",
      calibration: "calibration",
      training: "training",
      stronger_penalty: "stronger_penalty",
      relabel: "relabel",
      contrast: "contrast",
      calibrated_path: "calibrated_path",
    },
    question:
      "One model learns from alternative futures in simulation. How well does it control a body it never trained on?",
    description:
      "The same 4,058 weights control every body. During training the simulator tries two commands from the same state. The model learns how each moves the body and which earns more reward. In use it adjusts its predictions from the last eight outcomes. Trained controllers use scheduled exploration in this study.",
  },
  practice: {
    title: "Self-directed practice",
    model: "practice",
    seed: 50000,
    body: "crane",
    note: "practice",
    limit: 0.075,
    references: { base: "base", matched: "matched", random: "more_random", cautious: "cautious", neutral: "neutral" },
    question:
      "Does the model learn more when it chooses where to practice? See how 512 extra training updates changed control.",
    description:
      "A frozen copy drove 1,024 generated worlds. The network practiced comparing two possible commands at states the copy visited. With random histories we changed how the model reached those states and kept the training questions identical. Practice improved the average in nine runs, but both drones crashed more often.",
  },
  timing: {
    title: "Faster control",
    model: "faster",
    seed: 52000,
    body: "cartpole",
    note: "timing",
    limit: 0.15,
    references: {
      original: "original",
      training: "short_training",
      control: "short_control",
      wide: "wide",
      neutral: "neutral",
    },
    question:
      "Can the model do better by reacting every 80 ms? Both main controllers evaluate 5,000 possible commands in 20 seconds.",
    description:
      "The faster model trained and acts at 80 ms. It predicts 160 ms ahead and alternates between 19 and 21 options per move. The original model predicts 200 ms and chooses from 25 options every 100 ms. The faster loop gets more observations. Equal proposal counts do not guarantee equal running time.",
  },
  latency: {
    title: "Training for delay",
    model: "variable",
    seed: 54000,
    body: "rover",
    note: "latency",
    limit: 0.15,
    references: {
      original: "original440",
      fast: "fast440",
      constant: "constant",
      joint: "joint440",
      neutral: "neutral",
    },
    question: "Can one controller handle motors that respond late, even if the delay appears without warning?",
    description:
      "Half the generated worlds applied each command 40 ms late. The others applied it immediately. This controller acts every 80 ms. It never sees the delay as an input. Compare it with the original 100 ms model or an 80 ms model trained with a constant 20 ms delay. No model trained on the 60 ms test delay.",
  },
  gpu: {
    title: "Large 341",
    model: "gpu",
    seed: 95000,
    body: "rover",
    note: "gpu-file-results",
    limit: 0.15,
    references: { adaptive: "adaptive", candidate: "candidate" },
    question:
      "Can a 277,818-weight model improve on Adaptive 341? All three files face the same 96 new starts per body.",
    description:
      "Large 341 and Adaptive 341 share a training seed, an 80 ms decision interval and the same way of using feedback. The larger model trained on eight times as many generated lives with a bigger batch on the GPU. This comparison tests the whole file. For the effect of size alone, compare large and small models in Model research.",
  },
  adaptive: {
    title: "Adaptive 341",
    model: "adaptive",
    seed: 66000,
    body: "rover",
    note: "adaptive-results",
    limit: 0.15,
    references: { candidate: "candidate", selected: "selected" },
    question: "Can recent mistakes tell the model how much older feedback to trust?",
    description:
      "At each decision, two estimates try to predict the last two observed rewards. One uses up to 8 earlier outcomes and the other up to 16. The model chooses a mix based on those errors, then includes the two observations in both estimates before ranking commands. Compare with Fit 341 to isolate the effect of this change. Both share all 4,058 weights.",
  },
  files: {
    title: "Fit 341 on fresh starts",
    model: "selected",
    seed: 62000,
    body: "rover",
    note: "file-results",
    limit: 0.15,
    references: { candidate: "candidate", immediate: "immediate" },
    question: "Can we pick a better model from the same training runs? Compare the exact files in Live 3D.",
    description:
      "We chose fit 341 from six models by comparing each with fit 460 on 16 identical starts. Fit 341 had the best result on its weaker timing condition relative to 460. The chart uses 96 different starts. The 80 ms files differ only in their trained weights. Fit 380 uses the earlier 100 ms recipe.",
  },
  movement: {
    title: "Learning the effect of a command",
    model: "effect",
    seed: 60000,
    body: "wheel",
    note: "motion",
    limit: 0.15,
    references: { original: "original480", neutral: "neutral" },
    question: "Can the network tell which movement a command caused and which would have happened anyway?",
    description:
      "Both controllers trained on the same simulated histories and act every 80 ms. The new objective asks the model to predict the movement difference between sending a command and sending zero. It puts more weight on examples where that difference is small. Neither model trained on the reaction wheel.",
  },
  sampling: {
    title: "Live model · command sizes",
    model: "candidate",
    seed: 56000,
    body: "tanks",
    note: "control",
    limit: 0.15,
    references: { original: "original460", parent: "parent", neutral: "neutral" },
    question: "Can the same network make finer adjustments when its planner offers more small commands?",
    description:
      "The two 80 ms policies use identical weights, timing and random directions. Scaled proposals multiply each command by its largest absolute motor value, giving the model more small adjustments to consider. Uniform proposals leave the commands unchanged. The original 100 ms planner also differs in training and timing. None trained on the tanks.",
  },
};
function studyNote(panel, condition, body, ref, failures, study) {
  function card(title, message, href, action) {
    return `<aside class="rover-link"><div>${icon("control")}<p><strong>${esc(title)}</strong> · ${esc(message)}</p></div>${link(href, action)}</aside>`;
  }
  if (panel === "gpu") {
    const { promote, recommend, mean } = study.decision;
    return card(
      promote
        ? "Passed the default checks"
        : recommend
          ? "Higher reward, with trade-offs"
          : "Why this is a research option",
      promote
        ? "The seven-body reward gains, transfer, failure and timing checks all passed."
        : recommend
          ? "Large 341 beat Adaptive 341 at both timings. Some of the checks for changing the live default failed."
          : mean
            ? "Large 341 improved reward at both timings but exceeded its decision deadline."
            : "Large 341 gained 0.0614 over Adaptive 341 under delay. Its ordinary lead was uncertain. It lost ground on the reaction wheel and had 25 more ordinary quadcopter crashes than 460.",
      "notes?file=round-7/gpu-file-results.md",
      "Read the decision",
    );
  }
  if (panel === "adaptive")
    return card(
      "Why 460 is still the default",
      "Adaptive 341 earned more reward and responded better to goal reversals. In ordinary conditions it had two more planar crashes and seven more quadcopter crashes than 460.",
      "notes?file=round-6/adaptive-results.md",
      "See the tests",
    );
  if (panel === "files")
    return card(
      "One file per model",
      "These scores measure how the same weights perform across new starting conditions. Fit 341 scored higher on average than fit 460, but benefited less from ring feedback.",
      "overview?set=adaptive&body=" + body + (condition ? "&delay=40" : ""),
      "Test adaptive feedback",
    );
  const base = "overview?set=" + panel + "&body=" + body;
  if (condition && panel === "timing")
    return card(
      "Delay changed the result",
      "Without the added delay, 80 ms won all 12 training runs. With a 40 ms delay, it won just one.",
      base,
      "Remove delay",
    );
  if (condition)
    return card(
      condition === "change" ? "Delay begins after 10 seconds" : "Delayed commands",
      condition === "change"
        ? "The trial starts with normal timing. Once the delay begins, the motor keeps the previous command for 60 ms."
        : "Each motor keeps the previous command until the new command arrives. The model receives no warning.",
      base + "&against=" + ref,
      "Remove delay",
    );
  return card(
    "Where control still fails",
    "Zero commands earned higher average reward on the " + failures + ".",
    ref === "neutral" ? base : base + "&against=neutral",
    ref === "neutral" ? "Compare models" : "Compare with zero",
  );
}

function historyTransfer(study, body) {
  if (!study) return "";
  const changes = study.comparisons.original;
  const measures = ["main", "delayed", body, "delayed_" + body, "feedback", "reversal", "moving"];
  const events = study.failures;
  return `<details>
    <summary>Did adaptive memory help other models?</summary>
    <p class="dek">We trained ${study.fits} new networks. Each ran twice with the same weights and starting conditions. One run used eight rewards. The other used adaptive memory. This separate test excludes fits 341 and 460.</p>
    ${table(
      ["Measure", "Reward change", "95% interval", "Models ahead"],
      measures.map((key) => {
        const difference = changes[key];
        return [
          study.names[key],
          delta(difference.gain),
          num(difference.low) + " to " + num(difference.high),
          difference.positive + " / " + study.fits,
        ];
      }),
      "Changes after retraining on new starting conditions",
    )}
    ${footnote(`The biggest gains came from using feedback on the ring and recovering after a goal reversal. With ordinary motors the quadcopters crashed ${count(events.adaptive.quad)} times with adaptive memory and ${count(events.original.quad)} times with eight rewards. Each interval resamples whole training runs.`)}
  </details>`;
}

function transferView(d, filter, panel, spotlight) {
  const { model, references, seed, title, note, question, description, limit, body: initialBody } = experiments[panel];
  const names = ["polar", "arm", "rover", "tracker", "cartpole", "raw_drone", "quad", "tray"];
  if (d.names.crane) names.push("crane");
  if (d.names.tanks) names.push("tanks");
  if (d.names.wheel) names.push("wheel");
  const fixed = ["files", "adaptive", "gpu"].includes(panel);
  const variableDelay = ["latency", "sampling", "movement"].includes(panel);
  const body = valid(filter.body, names, initialBody);
  const condition =
    variableDelay && filter.delay === "60"
      ? filter.onset === "10"
        ? "change"
        : "long"
      : (variableDelay || fixed || panel === "timing") && filter.delay === "40"
        ? "delayed"
        : null;
  const delayed = !!condition;
  const metric = (k) => (delayed ? condition + "_" + k : k);
  const refs = Object.keys(references).filter((k) => !delayed || d.comparisons[k][condition]);
  const ref = valid(filter.against, refs, refs[0]);
  const goalsRef = d.comparisons[ref].ring ? ref : refs[0];
  const objectives = [
    "ring",
    "feedback",
    "reversal",
    "moving",
    "moving_benefit",
    "early",
    "late",
    "switch_cost_late",
    "delayed",
    "long",
    "change",
    "effect",
    "tanks_after",
  ].filter((k) => Object.hasOwn(d.comparisons[goalsRef], k));
  const heldOut = d.names.wheel
    ? "The tray, crane, tanks and wheel are separate tests."
    : d.names.tanks
      ? "The tray, crane and tanks are separate tests."
      : d.names.crane
        ? "The tray and crane are separate tests."
        : "The tray was tested separately.";
  const detail =
    {
      wheel: "Accelerate a wheel to balance a swinging arm. It can fall and rotate without resetting.",
      tanks: "Two water levels share a connecting pipe. Their targets swap after 10 seconds.",
      tray: panel === "transfer" ? "First tested after model selection" : "Separate test of ball control",
      crane: panel === "practice" ? "First test of a swinging load" : "Separate test of a swinging load",
    }[body] || "New trials on a familiar test body";
  const behind = fixed
    ? []
    : names.filter((k) => d.comparisons.neutral[k].gain < 0).map((k) => d.names[k].toLowerCase());
  const failures = new Intl.ListFormat("en").format(behind);
  const scoreKeys = delayed
    ? [
        condition,
        metric("tray"),
        metric("crane"),
        ...(d.names.tanks ? [metric("tanks")] : []),
        ...(d.names.wheel ? [metric("wheel")] : []),
      ]
    : ["main", "tray", "crane", "tanks", "wheel", "reversal"].filter((k) => Object.hasOwn(d.names, k));
  const results = d.comparisons[ref],
    score = results[metric(body)],
    main = delayed ? results[condition] : results.main;
  const rows = names.map((k) => ({ title: d.names[k], value: results[metric(k)].gain, symbol: k, key: k }));
  const counts = d.failures[model];
  const more = Object.hasOwn(counts, metric(body))
    ? `<div><dt>${body === "cartpole" ? "Falls" : "Crashes"} · model vs other</dt><dd>${counts[metric(body)]} / ${d.failures[ref][metric(body)]}</dd></div>`
    : "";
  const live = liveLink({
    body,
    model,
    reference: references[ref],
    seed,
    stop: 1,
    ...(delayed ? { delay: condition === "delayed" ? 40 : 60 } : {}),
    ...(condition === "change" ? { onset: 10 } : {}),
  });
  const control =
    refs.length === 1
      ? "<span>" + esc(d.labels[model]) + " vs " + esc(d.labels[ref]) + "</span>"
      : select("against", "Compare with", options(refs, d.labels), ref);
  const latency =
    panel === "timing" || fixed
      ? tabs("Motor delay", "delay", { 0: "No added delay", 40: "40 ms delay" }, delayed ? "40" : "0")
      : variableDelay
        ? tabs(
            "Motor delay",
            "lag",
            { ordinary: "0 ms", delayed: "40 ms", long: "60 ms", change: "60 ms at 10 s" },
            condition || "ordinary",
          )
        : "";
  return `${section("Research overview", question)}${spotlight}
  <section class="feature latest">
    <article class="panel comparisons">
      ${figureHead(title, groupTabs(panel))}
      <div class="toolbar">${control}${latency}</div>
      <p class="dek"><strong>${num(main.gain)} change in mean reward</strong> across seven bodies${condition === "change" ? " in the final 10 seconds" : ""}. The model won ${main.wins} of ${main.n} paired trials. ${heldOut}</p>
      ${bars(rows, { selected: body, filter: "body", limit })}
      <div class="legend"><span>Worse</span><strong>Change in mean reward</strong><span>Better</span></div>
      ${footnote((fixed ? "Fixed weights · 96 new starts per body · 20 seconds each" : "12 training runs · 96 trials per body · 20 seconds each") + (condition === "change" ? " · Scores cover the second half only. Crashes and falls cover the full trial." : ""))}
    </article>
    <aside class="panel detail" aria-label="Selected body">
      <div class="drawing">${illustration(body)}</div>
      <div class="detail-body">
        <h2>${esc(d.names[body])}</h2>
        <p>${detail}</p>
        <dl class="pairs">
          <div><dt>${d.labels[model]}</dt><dd>${num(d.scores[model][metric(body)])}</dd></div>
          <div><dt>${esc(d.labels[ref])}</dt><dd>${num(d.scores[ref][metric(body)])}</dd></div>
          <div><dt>Trials won</dt><dd>${score.wins} / ${score.n}</dd></div>
          ${fixed ? `<div><dt>95% interval for change</dt><dd>${num(score.low)} to ${num(score.high)}</dd></div>` : `<div><dt>Training runs ahead</dt><dd>${score.positive} / ${d.fits}</dd></div>`}
          ${more}
          ${!delayed && body === "tanks" ? `<div><dt>After target swap · model vs other</dt><dd>${num(d.scores[model].tanks_after)} / ${num(d.scores[ref].tanks_after)}</dd></div>` : ""}
        </dl>
        ${live}
        ${live ? footnote("Watch the first trial. The scores above use all 96.") : ""}
      </div>
    </aside>
  </section>
  ${studyNote(panel, condition, body, ref, failures, d)}
  <article class="panel transfer-info">
    ${figureHead("What changed?", openData("Save measurements"))}
    <p class="dek">${description}</p>
    ${panel === "adaptive" ? historyTransfer(d.retraining, body) : ""}
    <details><summary>What happens when conditions change?</summary>
      ${table(
        ["Test", d.labels[model], d.labels[goalsRef], "Change"],
        objectives.map((k) => [
          d.names[k],
          num(d.scores[model][k]),
          num(d.scores[goalsRef][k]),
          delta(d.comparisons[goalsRef][k].gain),
        ]),
        "Changed goals and interventions",
      )}
      ${footnote("The ring test rewards a particular distance from the center. Feedback benefit measures how much the correct reward helped compared with center feedback. The reversal test moves the hidden goal halfway through a trial." + (d.names.moving ? " The moving goal circles continuously." : "") + (d.names.early ? " We also reversed motor signs halfway through each run on three bodies. The effect compares each controller with itself under unchanged wiring." : "") + (d.names.delayed ? " The 40 ms condition adds two physics ticks of motor delay." : "") + (d.names.effect ? " The effect compares the last 10 seconds with an unchanged run. It measures the cost of the new delay." : "") + (goalsRef !== ref ? " These tests use " + esc(d.labels[goalsRef]) + " for comparison." : ""))}
    </details>
    <details><summary>Compare scores and uncertainty</summary>
      ${table(
        ["Method", ...scoreKeys.map((k) => d.names[k])],
        entries(d.labels)
          .filter(([k]) => d.scores[k][scoreKeys[0]] != null)
          .map(([k, label]) => [
            label,
            ...scoreKeys.map((m) => (d.scores[k][m] == null ? "Untested" : num(d.scores[k][m]))),
          ]),
        delayed ? d.names[condition] : "Mean reward for each controller",
      )}
      ${footnote(fixed ? `The 95% interval for the seven-body difference against ${esc(d.labels[ref])} was ${num(main.low)} to ${num(main.high)}. Each of 20,000 resampled groups kept all bodies from a start together.` : `The seven-body difference against ${esc(d.labels[ref])} ranged from ${num(main.low)} to ${num(main.high)} in the middle 95% of 20,000 resampled sets of training runs. Every resampled run kept all its trials together.`)}
    </details>
    <div class="more-notes">
      ${link("notes?file=" + (panel === "gpu" ? "round-7/" : "round-6/") + note + ".md", "Read the findings")}
      ${panel === "adaptive" ? link("notes?file=round-6/history-results.md", "Test on 12 fresh fits") : ""}
      ${panel === "files" ? link("notes?file=round-6/file-choice.md", "How we chose") : ""}
      ${panel === "sampling" ? link("overview?set=adaptive&body=" + body, "Compare Adaptive 341") : ""}
      ${link("notes?file=round-6/README.md&section=what-is-two-step-pretraining", "Two-step prediction")}
      ${link("model?memory=phases", "How the model learns")}
      ${link("model?memory=alternatives", "Inspect 21 alternatives")}
      ${link("research?group=stagesConfirm", "Separate physics and goal training")}
      ${link("experiments", "Earlier model tests")}
    </div>
  </article>`;
}

function overviewSet(data, filter) {
  // Plain body links in the earlier notes still refer to the original sensor study.
  const legacy = !filter.set && labBodies.includes(filter.body);
  const available = Object.keys(sets).filter((k) => ["lab", "generated"].includes(k) || data[k]);
  return valid(filter.set, available, legacy ? "lab" : available[0]);
}
function overview(data, filter) {
  const panel = overviewSet(data, filter);
  const spotlight = data.loop?.post
    ? `<a class="trust-link" href="#research?group=loop"><span>Round 12</span>Can one network learn to act and predict? ${icon("arrow")}</a>`
    : data.proposals
    ? `<a class="trust-link" href="#research?group=proposals"><span>Round 11</span>Can the model invent better motor commands? ${icon("arrow")}</a>`
    : data.trust
      ? `<a class="trust-link" href="#research?group=trust"><span>Round 10</span>When should feedback change a decision? ${icon("arrow")}</a>`
      : "";
  if (Object.hasOwn(experiments, panel)) return transferView(data[panel], filter, panel, spotlight);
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
  return `${section("Research overview", "Can one neural network learn to control different bodies and remember what it learned?")}${spotlight}
  <section class="feature">
    <article class="panel comparisons">
      ${figureHead("Does the model help?", groupTabs(panel))}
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

const earlierExamples = {
  planning: "Two steps",
  phases: "Training phases",
  alternatives: "21 alternatives",
  fixed: "Fixed history",
  learned: "Learned memory",
  centered: "Signal weights",
  life: "One lifetime",
  rover: "Rover replay",
};
function modelExamples(data) {
  return data.loop?.decision ? { loop: "One network", ...earlierExamples } : earlierExamples;
}
function modelExample(filter, data) {
  const ranked = Number(filter.rank);
  const olderLink = Number.isInteger(ranked) && ranked >= 0 && ranked < data.planning_decision?.forecasts.length;
  const defaultMode = data.loop?.decision && !olderLink ? "loop" : "planning";
  return valid(filter.memory, Object.keys(modelExamples(data)), defaultMode);
}
const momentName = (body) =>
  ({ arm: "Reaching arm", tanks: "Connected tanks", tracker: "Tracker", rover: "Rover" })[body];
function rewardExample(research, f) {
  if (f.round !== "9" || !research.rewardExamples) return null;
  const entries = research.rewardExamples;
  return entries[valid(f.moment, Object.keys(entries), "rover-32")];
}

function adaptationDetails(model, i) {
  const a = model.adaptation;
  if (!a) return "";
  const percent = (x) => num(x * 100, 1, false) + "%";
  const values = (title, v) => [title, ...v.map((x) => num(x, 5))];
  const correction = model.rewards[i].map((x, t) => x - a.prior[i][t]);
  const weights = [1 - a.long, a.long];
  const use = weights.flatMap((w, j) =>
    w > 0
      ? [
          `${8 * (j + 1)} outcomes contributed ${percent(w)} of the fit. Calibration kept ${percent(a.factors[j])} of its varying correction.`,
        ]
      : [],
  );
  return `<details open><summary>How recent rewards changed the estimate</summary>
    <p>${use.join(" ")} A constant shift can remain even when every command gets the same correction.</p>
    ${table(["Reward estimate", "80 ms", "160 ms"], [values("Initial estimate", a.prior[i]), values("Correction", correction), values("Final estimate", model.rewards[i])], "How the model corrected the predicted reward")}</details>`;
}

function alternativePage(d, f, controls) {
  const reward = d.driver.startsWith("r9-");
  const location = momentName(d.body);
  const late = f.timing === "late";
  const sample = d[late ? "delayed" : "trials"];
  const observers = Object.fromEntries(entries(sample.observers).map(([k, v]) => [k, v.label]));
  const key = valid(f.observer, Object.keys(observers), d.selected);
  const model = sample.observers[key];
  const picks = Object.values(sample.observers).map((observer) => observer.chosen);
  const agree = picks.filter((choice) => choice === model.chosen).length;
  const distinctPicks = new Set(picks).size;
  const agreement =
    distinctPicks === 1
      ? `All ${picks.length} models picked command ${model.chosen + 1}. Switch motor timing to see the other run.`
      : `The ${picks.length} models chose ${distinctPicks} different commands. ${agree} of ${picks.length} picked command ${model.chosen + 1}.`;
  const mean = (v) => (v[0] + v[1]) / 2;
  const predicted = model.rewards.map(mean);
  const measured = sample.rewards.map(mean);
  const commands = sample.actions.map((_, j) => String(j));
  const i = Number(valid(f.command, commands, String(model.chosen)));
  const label = (n) => `Command ${n + 1}` + (n === 0 ? " · zero" : "");
  const order = commands.map(Number).sort((a, b) => predicted[b] - predicted[a]);
  const cost = Math.max(0, measured[sample.best] - measured[model.chosen]);
  const score = (a) => num(a, 5);
  const body = d.body;
  const visit = {
    body,
    model: d.driver,
    reference: key === d.driver ? (reward ? d.selected : "r8-zero") : key,
    seed: d.seed,
    stop: 1,
    ...(late ? { delay: 40 } : {}),
  };
  const extent = Math.max(...[predicted, measured].flatMap((v) => v.map((n) => Math.abs(n - v[0]))), 0.00001);
  const bar = (values, j) => {
    const gain = values[j] - values[0];
    const width = (Math.abs(gain) / extent) * 50;
    return `<span class="choice-score"><span class="bar-track" aria-hidden="true"><span class="bar ${gain < 0 ? "negative" : ""}" style="left:${gain < 0 ? 50 - width : 50}%;width:${width}%"></span></span><span class="number">${score(gain)}</span></span>`;
  };
  const comparison = (name, forecast, actual) => [name, score(forecast), score(actual), score(forecast - actual)];
  const detail = `<div class="choice-detail" id="commandDetails">
      <p class="dek"><strong>${label(i)}</strong> · motor inputs ${sample.actions[i].map((v) => num(v, 4)).join(" / ")}. Ranked ${order.indexOf(i) + 1} by the model and ${1 + measured.filter((v) => v > measured[i]).length} by the simulator.</p>
      ${table(
        ["Reward", "Predicted", "Measured", "Error"],
        [
          comparison("After 80 ms", model.rewards[i][0], sample.rewards[i][0]),
          comparison("After 160 ms", model.rewards[i][1], sample.rewards[i][1]),
          comparison("Mean", predicted[i], measured[i]),
          comparison("Gain over zero", predicted[i] - predicted[0], measured[i] - measured[0]),
        ],
        "Predicted and measured rewards",
      )}
      ${adaptationDetails(model, i)}
      <details>
        <summary>Changes in ${sample.readings.length} sensor readings</summary>
        ${table(
          ["Sensor", "Initial", "Predicted 80 ms", "Actual 80 ms", "Predicted 160 ms", "Actual 160 ms"],
          sample.readings.map((v, j) => [
            String(j + 1),
            score(v),
            ...[0, 1].flatMap((t) => [score(model.movement[i][t][j]), score(sample.movement[i][t][j])]),
          ]),
          "Movement relative to the starting reading",
        )}
      </details>
    </div>`;
  const command = (j) => {
    const badges = [j === 0 && "zero", j === model.chosen && "pick", j === sample.best && "best"].filter(Boolean);
    return `<button class="choice-row" type="button" data-choice="command" data-value="${j}" aria-pressed="${j === i}" aria-label="${label(j)}${j === model.chosen ? ", model pick" : ""}${j === sample.best ? ", best measured" : ""}, predicted gain ${score(predicted[j] - predicted[0])}, measured gain ${score(measured[j] - measured[0])}">
      <span>${j + 1} ${badges.map((tag) => `<strong>${tag}</strong>`).join(" ")}</span>
      ${bar(predicted, j)}${bar(measured, j)}
    </button>${j === i ? detail : ""}`;
  };
  return `${section("One state, 21 possible moves", `${{ 3: "Three", 6: "Six", 12: "Twelve" }[picks.length]} trained networks see the same ${location.toLowerCase()} history. Switch models to see which command each would choose. The simulator measures every alternative from a copy of that state.`)}
    ${controls}
    <div class="toolbar research-tools">
      ${select("observer", "Model", observers, key)}
      ${tabs("Motor timing", "timing", { now: "Ordinary", late: "40 ms delay" }, late ? "late" : "now")}
    </div>
    ${stats([
      ["Model’s pick", label(model.chosen)],
      ["Best measured", label(sample.best)],
      ["Reward missed", num(cost, 5, false)],
    ])}
    <section class="panel research-detail">
      ${figureHead("Gain over zero drive", openData("Save this example"))}
      <p class="dek">${agreement}</p>
      ${footnote("Both columns use the same scale. Green beats zero drive. Orange does worse. Pick a row for the two rewards and every sensor change.")}
      <div class="choice-set" role="group" aria-label="Commands ranked by predicted gain">
        <div class="choice-row"><span>Command</span><span>Predicted</span><span>Measured</span></div>
        ${order.map(command).join("")}
      </div>
      ${footnote(`${location} · training seed ${d.init} · start ${d.seed} · decision ${d.step}. Original training drove the body up to this point. In Live 3D only the main controller follows that history. The ghost drives its own body from the start.`)}
      <div class="more-notes">${liveLink(visit)}${link(reward ? "research?group=" + (d.group ?? "adaptationConfirm") + "&first=" + (d.roles?.[key] ?? key.slice(3)) + (late ? "&timing=late" : "") : "research?group=menuConfirm", "Compare all fresh runs")}${reward ? link("notes?file=round-9/README.md", "How reward adaptation works") : link("notes?file=round-8/stages-protocol.md", "Physics and goal training")}</div>
    </section>`;
}

function modelPage(data, f) {
  const mode = modelExample(f, data);
  const examples = modelExamples(data);
  if (mode === "loop") {
    const toolbar = `<div class="toolbar wire-modes">${tabs("Model example", "memory", examples, mode)}</div>`;
    return wirePage(data.loop.decision, f, toolbar, {
      count, figureHead, footnote, link, liveLink, num, section, select, table, valid,
      comparisons: data.loop.post && data.loop.utility ? "research?group=loop&topic=goals" : "notes?file=round-12/results.md",
    });
  }
  if (mode === "phases") {
    const pool = f.pool === "new" ? "new" : "same";
    const timing = f.timing === "late" ? "late" : "now";
    const group = pool === "new" ? "reuseConfirm" : "stagesConfirm";
    return `${section("How the model learns", "We trained a single network in two phases. Both phases predict two steps ahead, at 80 and 160 ms. The third phase is still a research goal.")}
    <div class="toolbar">${tabs("Model example", "memory", examples, mode)}</div>
    <div class="toolbar">${tabs("Post-training examples", "pool", { same: "Same trajectories", new: "New trajectories" }, pool)}
    ${tabs("Motor timing", "timing", { now: "Ordinary", late: "40 ms delay" }, timing)}</div>
    ${trainingPhases(data.research.groups[group], Number(timing === "late"), true)}
    <section class="explain"><h2>Does the head start help?</h2>
    <p>${pool === "new" ? "We reused each saved physics checkpoint with 32,768 new trajectories and goals from the same generator." : "Both phases drew from the same pool of 32,768 trajectories. We kept the batch order identical across schedules."}
    This table compares mean reward over 20 seconds on seven bodies. A positive change favors physics pretraining.</p>
    ${phaseComparisons(data.research, group, Number(timing === "late"))}
    <div class="more-notes">${link("research?group=" + group + "&timing=" + timing, "Compare full 20-second visits")}${link("model?memory=alternatives&timing=" + timing, "Inspect 21 possible actions")}</div></section>`;
  }
  if (mode === "alternatives" && data.research.example) {
    const sample = rewardExample(data.research, f);
    const r = data.research.rewardExamples;
    const moments = sample
      ? Object.fromEntries(entries(r).map(([k, x]) => [k, momentName(x.body) + " · decision " + x.step]))
      : null;
    const controls = r
      ? `<div class="toolbar research-tools">
      ${tabs("Study", "round", { 8: "Action training", 9: "Reward learning" }, sample ? "9" : "8")}
      ${sample ? select("moment", "Body and decision", moments, sample.body + "-" + sample.step) : ""}
    </div>`
      : "";
    return alternativePage(
      sample || data.research.example,
      f,
      `<div class="toolbar">${tabs("Model example", "memory", examples, mode)}</div>${controls}`,
    );
  }
  const planning = mode === "planning";
  const trials = {
    planning: {
      body: data.planning_decision.body,
      model: data.planning_decision.model,
      seed: data.planning_decision.seed,
      reference: "parent",
      stop: 1,
    },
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
  const d = planning
    ? data.planning_decision
    : centered
      ? data.centered_decision
      : learned
        ? data.wire_decision
        : data.decision;
  const ranked = d.forecasts
    .map(([first, second], i) => ({ i, first, second, score: first + second }))
    .sort((a, b) => b.score - a.score);
  const ms = d.ms ?? 100;
  const title = planning ? "Two steps ahead" : "Inside one decision";
  const rank = valid(
    f.rank,
    ranked.map((_, i) => String(i)),
    "0",
  );
  const proposal = ranked[Number(rank)];
  const outcome = d.alternatives?.[proposal.i];
  const better = outcome ? d.alternatives.filter(([a, b]) => a + b > outcome[0] + outcome[1]).length : null;
  return `${section(title, planning ? `A rover compares ${ranked.length} possible moves. It predicts ${ms * 2} ms into the future, acts for ${ms} ms and then looks again. Explore its ninth decision after eight moves of its own.` : centered ? "On the tracker, this network gives each signal a weight based on how it moved. Its first choice comes after the random opening commands." : "The network learns what follows a command. This is the first choice it made after eight random commands on a simulated arm.")}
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
          centered || planning ? "Adapt" : "Learn",
          centered || planning
            ? "It keeps its network weights fixed and fits a temporary reward estimate to the eight latest outcomes."
            : "After 100 ms it observes the result and adjusts the same weights.",
        ],
      ]
        .map(([n, k, x]) => `<div><span class="step">${n}</span><h2>${k}</h2><p>${x}</p></div>`)
        .join("")}</div>
      ${
        planning
          ? `<details open><summary>What does two-step pretraining mean?</summary>
  <p class="dek">During a single training run, the simulator tries a motor command and zero from the same starting point. It repeats each for two steps. The network predicts the change at 80 ms, then uses that prediction to forecast the next change at 160 ms. Both errors update the same weights. Because the second forecast depends on the first, the second error can also teach the model how to make a better first prediction.</p>
  <p class="dek">This controller learned movement and rewards together. Its weights stay fixed during this visit. Only the chosen command’s first result enters recent history. The copies below are for inspection.</p>
  <p class="dek"><strong>Training phases answer a different question.</strong> In the ${link("model?memory=phases", "Round 8 experiment")}, we first trained the network to predict movement without rewards. We then taught it to choose actions for a goal. Each phase still used both forecast steps.</p>
  <div class="more-notes">${link("notes?file=round-6/two-step.md", "What if the second error cannot change the first forecast?")}${link("model?memory=alternatives", "See 21 alternatives from the same state")}</div></details>`
          : footnote(
              "The controller imagines holding each command for two steps. Only the selected action supplies new evidence.",
            )
      }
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
      ${figureHead(planning ? "Which command worked best on the rover?" : centered ? "What happened on the tracker?" : "What happened on the arm?", openData("Save decision"))}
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
        ${select("rank", "Command pair", Object.fromEntries(ranked.map((v, i) => [i, `${i + 1} of ${ranked.length}${i === 0 ? " · Chosen" : ""}`])), rank)}
        <dl class="pairs">
          <div><dt>Motor 1 / motor 2</dt><dd>${d.proposals[proposal.i].map((v) => num(v, 2)).join(" / ")}</dd></div>
          <div><dt>Predicted at ${ms} ms</dt><dd>${num(proposal.first)}</dd></div>
          <div><dt>Predicted at ${2 * ms} ms</dt><dd>${num(proposal.second)}</dd></div>
          <div><dt>Predicted total</dt><dd>${num(proposal.score)}</dd></div>
          ${
            planning
              ? `<div><dt>Measured on a copy at ${ms} ms</dt><dd>${num(outcome[0])}</dd></div>
          <div><dt>Held on a copy to ${2 * ms} ms</dt><dd>${num(outcome[1])}</dd></div>
          <div><dt>Rank by measured total</dt><dd>${better + 1} / ${ranked.length}</dd></div>`
              : `<div><dt>Actual at 100 ms</dt><dd>${rank === "0" ? num(d.observed) : "Untried"}</dd></div>`
          }
        </dl></div>
      </div>
      ${footnote(planning ? `Trial ${d.seed}, decision ${d.step}. The rover received ${num(d.observed)} from its chosen command. Each copy then shows what would happen if the controller held a single command for both steps. The model never saw these alternatives.` : `Trial ${d.seed}, decision ${d.step}. ${ranked[0].score < 0 ? "The network expected a negative total even for its preferred action. " : ""}Predictions for rejected commands have no measured outcome.`)}
      <details><summary>Inspect all ${ranked.length} proposals</summary>
      ${table(
        [
          "Rank",
          "Motor 1",
          "Motor 2",
          `At ${ms} ms`,
          `At ${2 * ms} ms`,
          "Predicted total",
          ...(planning ? ["Measured total"] : []),
        ],
        ranked.map(({ i, first, second, score }, idx) => [
          i === d.chosen ? "1 · Chosen" : String(idx + 1),
          ...d.proposals[i].map((v) => num(v)),
          num(first),
          num(second),
          num(score),
          ...(planning ? [num(d.alternatives[i][0] + d.alternatives[i][1], 4)] : []),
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
    <section class="explain"><strong>What is still fixed?</strong><p>The simulator defines reward. We set the planning horizon, number of candidates, exploration rate and size of the memory. The network learns the relationships between actions, readings and reward. It has no body labels.</p>${link(planning ? "notes?file=round-6/README.md&section=what-is-two-step-pretraining" : centered ? "notes?file=balanced.md" : learned ? "notes?file=integration.md&section=can-one-learner-combine-recurrence-and-flexible-wiring" : "notes?file=ports.md", "Read the architecture notes")}</section>`;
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

const freshStudy = (title, study, text, reference = "control") => ({
  title: "Fresh runs · " + title,
  first: "candidate",
  reference,
  note: study + "-confirm",
  text,
});

const researchViews = {
  loop: { title: "Round 12 · One recurrent network", round: 12 },
  proposals: { title: "Round 11 · Generating motor commands", round: 11 },
  trust: { title: "Round 10 · When to trust feedback", round: 10 },
  adaptationConfirm: {
    title: "Round 9 · Learning from recent rewards",
    round: 9,
    note: "decisions",
    text: "All twelve models use the same live update. Matched learns through that update during training. Original trains with eight rewards and a larger penalty. To isolate interaction between sensors, compare Cross with Local, then with Original.",
  },
  calibrationConfirm: {
    title: "Round 9 · How calibration changes learning",
    round: 9,
    note: "calibration",
    text: "Stop matched keeps the slope correction but blocks its learning signal. Stop both also blocks the signal through the history mix. Compare Stop both with Matched to see the recovery, then with Original to see what remains. All use the full rule live.",
  },
  sensorConfirm: {
    title: "Round 9 · Where sensors interact",
    round: 9,
    note: "sensors",
    text: "Prior changes the starting prediction. Fit changes the features used to learn a correction during the visit. A local feature uses its own sensor, Cross uses the others, and Pool uses a summary of all sensors. Each change adds 576 weights.",
  },
  selectionConfirm: {
    title: "Round 9 · Which sensors matter to each other?",
    round: 9,
    note: "selection",
    text: "Select learns a weight for every other sensor. Uniform gives all of them the same weight. Self uses the same number of parameters on one reading. Compare those three with the same prefix to keep the rest of the model fixed.",
  },
  replicationConfirm: {
    title: "Round 9 · Do correction features transfer?",
    round: 9,
    note: "replication",
    text: "Fit cross combines readings only when estimating the temporary reward correction. This repeat uses fresh seeds. Its extra decision test covers the tray, crane, tanks and wheel separately from the seven main bodies.",
  },
  deploymentCheck: {
    title: "Round 9 · What does the live correction buy?",
    round: 9,
    note: "deployment",
    text: "Each pair uses one identical weight file. Live uses both histories, a low penalty and slope calibration. As trained uses eight rewards, the high penalty and the full correction. Prior alone ignores the feedback. High means 0.01 and low means 0.001.",
  },
  menuConfirm: {
    title: "Round 8 · Do comparisons improve control?",
    round: 8,
    note: "fresh",
    text: "All pairs and the zero-drive comparison saw identical commands and outcomes. Neither gained a clear advantage. Select Original training to include the change in training data too.",
  },
  stagesConfirm: {
    title: "Round 8 · Does learning physics first help?",
    round: 8,
    note: "stages",
    text: "Physics first only learned movement for the first 4,096 updates. Restart learned movement and goals throughout. Both reloaded the weights and restarted the optimizer halfway. Cold skips the first half. Joint uses the full loss without restarting. This comparison shares starts with the first test.",
  },
  reuseConfirm: {
    title: "Round 8 · Reuse physics on new trajectories",
    round: 8,
    note: "reuse",
    text: "Reuse physics and Reuse joint start from the saved first phases. Fresh start begins from the original random weights. All three train on exactly the same new examples for 4,096 updates. Select Physics first to see the earlier run where both stages used one pool.",
  },
  coverageConfirm: {
    title: "Round 8 · Seven or 21 commands per situation?",
    round: 8,
    note: "coverage",
    text: "The seven-command model trained on three times as many situations per update with the same simulation budget. The expanded 21-command model used 62.5% more simulation. Every controller still sees the same number of proposals when driving. All comparisons reuse the fresh starts.",
  },
  scoringConfirm: {
    title: "Round 8 · Which movement should teach reward?",
    round: 8,
    note: "scoring",
    text: "All three models start with the same physics training. Measured learns rewards from actual future readings. Detached learns from its own forecasts. Both keep reward gradients out of the movement model. Physics first lets reward errors change movement too. At test time everyone scores forecasts.",
  },
  balanceConfirm: {
    title: "Round 8 · Do big reward gaps dominate training?",
    round: 8,
    note: "balance",
    text: "Balanced and Physics first start from the same physics model and train on the same choices. Balanced reduces the influence of situations where rewards differ widely. The change only affects learning. Test rewards use the original scale.",
  },
  menus: {
    title: "Round 8 · Compare all training methods",
    round: 8,
    note: "development",
    text: "Each architecture trained five ways on 21-command sets. Zero measures the reward gap against zero drive. Original training saw only pairs at more distinct states. Comparing different architectures changes more than the learning signal.",
  },
  scaleConfirm: freshStudy(
    "GPU training",
    "scale",
    "Signed memory beat Adaptive under delay in all twelve pairs. Its ordinary lead was uncertain. It caused 62 more cart falls and six more quadcopter crashes without delay.",
    "adaptive",
  ),
  physicsConfirm: freshStudy(
    "Motor changes",
    "physics",
    "Both GPU models improved on the CPU controls under delay. Changing motor directions during training gave no clear advantage over the same GPU model trained without that change.",
  ),
  volumeConfirm: freshStudy(
    "More practice",
    "volume",
    "The model trained with larger batches won nine ordinary pairs and eight delayed pairs against its matching GPU control. It needed ten at both timings. It still had more crashes than Adaptive.",
  ),
  widthConfirm: freshStudy(
    "Step size",
    "width",
    "With over a million weights, smaller updates improved on the original updates in nine ordinary pairs and six delayed pairs. The model beat Adaptive under delay in all twelve pairs but crashed the quadcopter more often.",
  ),
  width: {
    title: "Can smaller updates help wide models?",
    first: "inverse-largest-signed",
    reference: "base-largest-signed",
    note: "width",
    text: "Smaller updates helped the million-weight model in all six development pairs. After retraining, it beat the original updates in nine ordinary pairs and six delayed pairs out of twelve.",
  },
  twins: {
    title: "What if the same movement has two goals?",
    first: "source-labels-small-signed",
    reference: "base-small-signed",
    note: "twins",
    text: "The same movement can earn different rewards. Training on alternate sensors helped with the new goal on short examples and hurt the original one. On full visits the average dropped at both timings.",
  },
  files: {
    title: "Which trained file should I try?",
    first: "adaptive-341",
    reference: "fixed8-460",
    note: "checkpoint-choice",
    text: "Adaptive 341 kept the best balance between ordinary and delayed motors across 84 choices. The default is still 460. Compare their crashes and falls below.",
  },
  memory: {
    title: "Can the model learn which rewards to trust?",
    first: "attention",
    reference: "adaptive",
    note: "memory",
    text: "These models share their movement predictions. Only the way they learn from recent rewards changes. Attention 18 chooses how much to trust each of the last 18 outcomes.",
  },
  motion: {
    title: "Which past movements help?",
    first: "signed",
    reference: "adaptive",
    note: "motion",
    text: "Signed matching lets movements reinforce or cancel each other. Most of its gain with delayed motors came from the telescoping arm. Look at the cart and pole as well.",
  },
  length: {
    title: "Does a longer memory help?",
    first: "signed-32",
    reference: "signed-8",
    note: "horizon-results",
    text: "The 8, 32 and 128 step models learned from the same long visits. All still predict two steps ahead. Reading more history reduced falls on the cart but hurt the rover.",
  },
  gpuFiles: {
    title: "Which GPU-trained file held up?",
    reference: "adaptive-341",
    note: "gpu-files",
    text: "One controller per training seed advanced from the GPU test. Large 341 won this screen. In the separate test on 96 new starts, its gain over Adaptive 341 held under delay. There was no clear gain with ordinary motors.",
  },
  physics: {
    title: "Does changing the training physics help?",
    first: "direction-attention",
    reference: "unchanged-attention",
    note: "physics",
    text: "Changing motor direction helped in these six development runs. On twelve fresh fits the advantage disappeared against the same GPU model. The other tests changed response time or when the model received reward.",
  },
  volume: {
    title: "More practice or more different worlds?",
    first: "repeat-large-attention",
    reference: "base-large-attention",
    note: "volume",
    text: "Repeat uses 32,768 simulated lives. Expand uses 262,144. Both train on 16.8 million action pairs. Base uses the smaller set of lives with one eighth as much practice.",
  },
  compute: {
    title: "What fits into four GPU seconds?",
    first: "medium-original/adaptive",
    reference: "small-original/adaptive",
    note: "compute",
    text: "All 12 settings fit the four-second budget within 5%. The 49,818-weight model improved on its 4,058-weight counterpart at both timings. Increasing size again did not sustain those gains.",
  },
  density: {
    title: "What happens with more sensors?",
    first: "expanded-features-signed",
    reference: "standard-sqrt-signed",
    note: "density",
    text: "Expanded training adds mixtures of existing sensors, up to 36 readings. The model can learn how much their number affects the reward estimate. Actions, targets and raw information stay the same.",
  },
  gpu: {
    title: "Does a larger model help?",
    first: "small-signed/adaptive",
    reference: "adaptive",
    note: "scale",
    text: "Each model had 8,192 updates. Replay repeats the first 4,096 visits. Fresh uses 32,768 once. Small through largest use the same 32,768 visits eight times. The best training recipe used 4,073 weights. Larger networks often predicted the training worlds more accurately, but these gains rarely carried over to control.",
  },
};

function trainingTable(left, right) {
  if (!left.cost || !right.cost) return "";
  const time = (v, unit) => (Number.isFinite(v) ? num(v, 2, false) + " " + unit : "—");
  const pair = (label, f) => [label, f(left), f(right)];
  const timing = Object.hasOwn(left.cost, "p99");
  const selection = left.cost.timingSeed === 960;
  const timingNote = selection
    ? " Decision time is the slowest of four layouts at the 99th percentile for fit 960."
    : " Decision time is the slowest of four layouts at the 99th percentile for fit 341. A dash marks a CPU-trained reference outside this timing test.";
  const rows = [
    pair("Weights", (r) => count(r.weights)),
    pair("Generated lives", (r) => count(r.cost.episodes)),
    pair("Action pairs per update", (r) => count(r.cost.batch)),
    pair("Training updates", (r) => count(r.cost.updates)),
    pair("GPU training time", (r) => time(r.cost.gpu, "s")),
  ];
  if (timing) rows.push(pair("CPU decision time · p99", (r) => time(r.cost.p99, "ms")));
  return `<section class="panel research-detail">
    ${figureHead("Training and decision time")}
    ${table(["Measure", left.label, right.label], rows, "Model training cost and controller timing")}
    ${footnote("GPU time is the median of " + (left.cost.fits === 12 ? "twelve" : "six") + " fits on an RTX 4080 SUPER. It excludes data generation, setup and testing." + (timing ? timingNote : ""))}
    ${timing ? `<div class="more-notes">${link(selection ? "notes?file=round-9/selection-times.md" : "notes?file=round-7/model-latency.md", "All CPU timings")}</div>` : ""}
  </section>`;
}

// The same training seed represents each method here. The independent
// tests below used separate files and starts. No model is picked by score.
const fit341 = {
  memory: { attention: "r7-transformer" },
  length: { "signed-8": "r7-history8", "signed-32": "r7-history32", "signed-128": "r7-history128" },
  gpu: {
    "small-original/adaptive": "r7-small",
    "medium-original/adaptive": "r7-medium",
    "small-signed/adaptive": "r7-signed",
    "small-attention/adaptive": "r7-attention",
    "large-attention/adaptive": "r7-large-attention",
    "largest-signed/adaptive": "r7-wide-base",
  },
  physics: { "direction-attention": "r7-direction", "unchanged-attention": "r7-attention" },
  volume: { "repeat-large-attention": "r7-practice", "base-large-attention": "r7-large-attention" },
  width: { "inverse-largest-signed": "r7-wide", "base-largest-signed": "r7-wide-base" },
  density: { "expanded-features-signed": "r7-sensors", "standard-sqrt-signed": "r7-signed" },
  twins: {
    "opposite-contrast-small-signed": "r7-mirror",
    "source-labels-small-signed": "r7-goals",
    "base-small-signed": "r7-signed",
  },
  scaleConfirm: { candidate: "r7-signed" },
  physicsConfirm: { candidate: "r7-direction", control: "r7-attention" },
  volumeConfirm: { candidate: "r7-practice", control: "r7-large-attention" },
  widthConfirm: { candidate: "r7-wide", control: "r7-wide-base" },
};

function researchDemo(group, first, ref, delay, rows) {
  if (researchViews[group].round === 9 && !snapshot && rows[first].demo && rows[ref].demo) {
    const [body, init, seed] = {
      adaptationConfirm: ["rover", 900, 140000],
      replicationConfirm: ["arm", 980, 156000],
      selectionConfirm: ["arm", 960, 152000],
    }[group];
    return (
      liveLink({
        body,
        model: rows[first].demo,
        reference: rows[ref].demo,
        seed,
        stop: 1,
        ...(delay ? { delay: 40 } : {}),
      }) +
      footnote(`A live run of the first training pair, seed ${init}. Each model steers from the same start, ${seed}.`)
    );
  }
  if (group === "stagesConfirm" && !snapshot && [first, ref].every((k) => ["physics", "restart"].includes(k))) {
    return (
      liveLink({
        body: "rover",
        model: "r8-" + first,
        reference: "r8-" + ref,
        seed: 110000,
        stop: 1,
        ...(delay ? { delay: 40 } : {}),
      }) + footnote("Both models started from seed 800. The rover starts at 110000, the first visit in this test.")
    );
  }
  const pair = fit341[group] || { [first]: rows[first].demo, [ref]: rows[ref].demo };
  if (!pair || snapshot || (!pair[first] && !pair[ref])) return "";
  const models = { ...pair, adaptive: "adaptive", fixed8: "selected" };
  const model = models[first],
    reference = models[ref];
  if (!model || !reference || model === reference) return "";
  const live = liveLink({ body: "rover", model, reference, seed: 44004, stop: 1, ...(delay ? { delay: 40 } : {}) });
  const caption = group.endsWith("Confirm")
    ? "Demo from training seed 341. The twelve new runs used different weights and starts."
    : "Demo from training seed 341. This shows one of the six fits.";
  return live + footnote(caption);
}

function researchGroups(data) {
  const keys = Object.keys(data.research.groups);
  if (data.trust) keys.unshift("trust");
  if (data.proposals) keys.unshift("proposals");
  if (data.loop?.post) keys.unshift("loop");
  return keys;
}

function studyGroup(data, group) {
  const keys = researchGroups(data);
  return valid(
    group,
    keys,
    ["loop", "proposals", "trust", "adaptationConfirm", "menuConfirm", "files"].find((k) => keys.includes(k)),
  );
}

function rewardByBody(left, right, timing) {
  function breakdown(field, title) {
    const costs = left.probe[field];
    if (!costs) return "";
    return (
      `<h3>${title}</h3>` +
      table(
        ["Body", left.label, right.label, "Difference"],
        entries(costs).map(([name, v]) => {
          const x = v[timing],
            y = right.probe[field][name][timing];
          return [esc(name), num(x, 6, false), num(y, 6, false), num(x - y, 6)];
        }),
        "Reward missed on " + title.toLowerCase(),
      )
    );
  }
  if (!left.probe.costByBody) return "";
  return `<details><summary>Reward missed on each body</summary>
      <p class="dek">Lower is better. Each row uses the same decisions for both models. A larger gap between possible rewards makes a mistake more expensive.</p>
      ${breakdown("costByBody", "Seven main bodies")}
      ${breakdown("costByTransfer", "Four transfer bodies")}
    </details>`;
}

function decisionPanel(left, right, timing, note, round) {
  const a = left.probe,
    b = right.probe;
  const record = ["coverage", "scoring", "balance"].includes(note)
    ? note + ".md"
    : (note === "reuse" ? "stages" : note) + "-decisions.md";
  const exampleLink = (moment, label) =>
    link(
      "model?memory=alternatives&round=9" +
        (moment ? "&moment=" + moment : "") +
        "&observer=" +
        left.demo +
        (timing ? "&timing=late" : ""),
      label,
    );
  const inspect =
    round === 9
      ? `<div class="more-notes">${note === "decisions" ? exampleLink("", "Inspect a 21-command decision") : note === "replication" ? exampleLink("arm-32", "Inspect the reaching arm") + exampleLink(timing ? "tanks-64" : "tanks-224", "Inspect the connected tanks") : ""}${link("notes?file=round-9/" + note + ".md", "Read the decision study")}${link("notes?file=round-9/" + (note === "decisions" ? "transfer" : note + "-transfer") + ".md", "All bodies and failures")}</div>`
      : `<div class="more-notes">${link("model?memory=alternatives" + (left.demo ? "&observer=" + left.demo : "") + (timing ? "&timing=late" : ""), "Inspect one set of 21 commands")}${link("notes?file=round-8/" + record, "Read the decision study")}</div>`;
  if (!a || !b || a.driver !== b.driver)
    return `<section class="panel research-detail">${figureHead("Compare choices from the same state")}${footnote("This test recorded shared decision histories for models with the same GPU architecture. Choose two training methods of the same size and type to compare their decisions.")}${inspect}</section>`;
  const row = (title, key, digits, unit = 1) => {
    const x = a[key][timing] * unit,
      y = b[key][timing] * unit;
    const suffix = unit === 100 ? "%" : "";
    return [
      title,
      num(x, digits, false) + suffix,
      num(y, digits, false) + suffix,
      num(x - y, digits) + (unit === 100 ? " pp" : ""),
    ];
  };
  return `<section class="panel research-detail">
    ${figureHead("Which command did each model choose?")}
    <p class="dek">Both saw the same ${count(a.decisions)} decisions while the original GPU model drove. We tried every command on an independent copy for 160 ms. Reward missed is the gap between the best available command and the one each model chose.</p>
    ${table(
      ["Measure", left.label, right.label, "Difference"],
      [
        row("Reward missed", "regret", 6),
        ...(a.transfer && b.transfer ? [row("Reward missed on four transfer bodies", "transfer", 6)] : []),
        ...(a.trueEndpoints && b.trueEndpoints ? [row("With true sensor readings", "trueEndpoints", 6)] : []),
        ...(a.bypass && b.bypass ? [row("Skipping slope calibration", "bypass", 6)] : []),
        ...(a.uniform || b.uniform
          ? [
              [
                "Select forced to equal weights",
                ...[a, b].map((probe) => (probe.uniform ? num(probe.uniform[timing], 6, false) : "—")),
                a.uniform && b.uniform ? num(a.uniform[timing] - b.uniform[timing], 6) : "—",
              ],
            ]
          : []),
        row("Best command chosen", "best", 2, 100),
        ...(a.bestIfDifferent?.[timing] != null && b.bestIfDifferent?.[timing] != null
          ? [row("Best when rewards differ", "bestIfDifferent", 2, 100)]
          : []),
        row("Movement error", "motionError", 5),
        row("Reward gap error", "gapError", 5),
      ],
      "Short decisions from identical histories",
    )}
    ${footnote(`On the same decisions, choosing uniformly at random would miss ${num(a.randomRegret[timing], 6, false)} reward on average. Choosing zero drive would miss ${num(a.zeroRegret[timing], 6, false)}. All commands tied in ${num((a.flat?.[timing] ?? 0) * 100, 2, false)}% of these decisions. The second best-choice rate excludes those decisions. Both rates count ties for first place and show differences in percentage points. Lower is better on the other measures. Errors compare predicted changes relative to zero drive.`)}
    ${round === 9 ? footnote("The true-readings check gives the model the actual future sensor values after the choice. It isolates errors left in the reward estimate." + (a.bypass ? " The additional diagnostic uses the same forecasts with slope calibration turned off." : "")) : ""}
    ${a.transfer ? footnote(`The separate transfer result uses ${count(a.transferCount)} additional choices at the selected timing, equally weighted across the tray, crane, tanks and wheel.`) : ""}
    ${a.uniform || b.uniform ? footnote("The equal-weights check keeps Select’s trained features and averages all other sensors during scoring. A dash marks a model without learned selection.") : ""}
    ${round === 9 ? rewardByBody(left, right, timing) : ""}
    ${inspect}
  </section>`;
}

function phaseComparisons({ bodies, groups }, group, timing) {
  const { rows, candidate } = groups[group];
  const [cold, joint] = group === "reuseConfirm" ? ["reusestart", "reusejoint"] : ["cold", "restart"];
  const first = rows[candidate].pairs[timing];
  const versus = (key) => {
    const other = rows[key].pairs[timing];
    const gains = first.map((score, i) => score - other[i]);
    return [
      num(gains.reduce((sum, d) => sum + d, 0) / gains.length, 5),
      `${gains.filter((d) => d > 0).length} / ${gains.length}`,
    ];
  };
  const names = Object.keys(bodies);
  const changes = names.map((_, i) => rows[candidate].bodies[timing][i] - rows[cold].bodies[timing][i]);
  const arm = names.indexOf("polar");
  const rest = changes.reduce((sum, d, i) => sum + (i === arm ? 0 : d), 0) / (names.length - 1);
  return (
    table(
      ["Compared with", "Reward change", "Runs ahead"],
      [
        ["From scratch · 4,096 updates", ...versus(cold)],
        ["Joint with restart · 8,192 updates", ...versus(joint)],
      ],
      "Effect of physics pretraining",
    ) +
    footnote(
      `Physics first used 8,192 updates in total. ${timing ? `Against training from scratch, the telescoping arm gained ${num(changes[arm], 4)}. The other six bodies averaged ${num(rest, 4)}. ` : "Both full schedules restart the optimizer at the halfway point."}`,
    )
  );
}

function trainingPhases({ world, rows, candidate }, timing, standalone = false) {
  const compare = (key, digits) => [world, rows[candidate].probe].map((d) => num(d[key][timing], digits, false));
  return `<section class="panel research-detail phases">
    ${figureHead("What changes when the model learns a goal?", standalone ? openData("Save measurements") : "")}
    <div class="sequence phase-sequence">
      <div><span class="step">01</span><h2>Pretraining</h2><p>Learn how the world responds to a command. Predict changes in sensor readings without seeing rewards.</p></div>
      <div><span class="step">02</span><h2>Post-training</h2><p>Learn which outcomes help reach a goal. Compare rewards for different commands and keep improving the forecasts.</p></div>
      <div><span class="step">Later</span><h2>Continual learning</h2><p>Adapt to a changing body and environment while retaining skills from earlier visits.</p></div>
    </div>
    <p class="dek">We checked both stages of the ${esc(rows[candidate].label)} schedule across twelve training runs on ${count(world.decisions)} identical decisions, with ${timing ? "a 40 ms motor delay" : "ordinary motors"}.</p>
    ${table(
      ["Measure", "Before goals", "After goals"],
      [
        ["Total updates", "4,096", "8,192"],
        ["Movement error", ...compare("motionError", 5)],
        ["Reward missed", ...compare("regret", 6)],
      ],
      "Before and after goal supervision",
    )}
    ${footnote(`Both stages predict 80 and 160 ms ahead. Smaller errors and less missed reward are better. Before goal training, the reward weights are still at initialization. A random command on these same decisions would miss ${num(world.randomRegret[timing], 6, false)} reward on average.`)}
    <p class="dek"><strong>Continual learning is still open.</strong> Recent feedback helps during a visit. When the visit ends, those adjustments disappear. The saved weights stay fixed.</p>
    ${candidate === "physics" && !snapshot ? `<p class="dek"><strong>Before and after goal training.</strong> Watch training seed 800 drive a rover at both checkpoints. Each version moves its own body from the same start.</p>` + liveLink({ body: "rover", model: "r8-physics", reference: "r8-world", seed: 110000, stop: 1, ...(timing ? { delay: 40 } : {}) }) : ""}
    <div class="more-notes">${link("notes?file=round-8/stages-protocol.md", "Training design")} ${link("notes?file=round-8/generated.md", "Check new simulated worlds")}</div>
  </section>`;
}

function rewardHeadline(left, right) {
  const x = left.probe.allCost,
    y = right.probe.allCost;
  const mean = (v) => num(v.reduce((a, b) => a + b, 0) / v.length, 6, false);
  const wins = x.filter((v, i) => v < y[i]).length;
  return `<aside class="explain"><h2>Reward missed on ${count(2 * left.probe.decisions)} identical decisions</h2>
    <p>${esc(left.label)} missed <strong>${mean(x)}</strong> per decision. ${esc(right.label)} missed <strong>${mean(y)}</strong>. ${esc(left.label)} missed less in ${wins} of ${x.length} paired fits.</p>
    <p>Lower is better here. This comparison combines both timings. The visit chart and detailed tables below use the selected timing.</p></aside>`;
}

const trustControls = ["prior", "fit-cross", "fixed", "extended", "recent"];

function trustPicker(methods, first) {
  const groups = { "Primary tests": [], Controls: [], "Exploratory tests": [] };
  for (const [key, row] of entries(methods)) {
    if (key === "original") continue;
    const group = row.primary ? "Primary tests" : trustControls.includes(key) ? "Controls" : "Exploratory tests";
    groups[group].push(`<option value="${esc(key)}"${key === first ? " selected" : ""}>${esc(row.label)}</option>`);
  }
  return `<label class="picker">Method<select id="first" data-filter="first">${entries(groups)
    .filter(([, values]) => values.length)
    .map(([group, values]) => `<optgroup label="${group}">${values.join("")}</optgroup>`)
    .join("")}</select></label>`;
}

function trustMeasures(data, row) {
  const base = data.methods.original;
  const line = (label, a, b, digits, lower = false) => {
    const difference = a - b;
    const direction = lower ? -difference : difference;
    const tone = Number(Math.abs(difference).toFixed(digits)) === 0 ? "" : direction > 0 ? "up" : "down";
    const format = (v) => (digits ? num(v, digits, false) : count(v));
    return `<tr><th scope="row">${label}</th><td>${format(a)}</td><td>${format(b)}</td><td class="${tone}">${num(difference, digits)}</td></tr>`;
  };
  const group = (title, hint) =>
    `<tr class="trust-group"><th colspan="4" scope="rowgroup">${title} <span>${hint}</span></th></tr>`;
  return `<table class="trust-measures" aria-label="Selected method compared with Original">
    <thead><tr><th scope="col">Measure</th><th scope="col">${esc(row.label)}</th><th scope="col">Original</th><th scope="col">Change</th></tr></thead>
    <tbody>${group("Reward missed in 160 ms", "Lower is better")}
      ${line("Seven main bodies", row.main, base.main, 6, true)}
      ${line("Reassigned history", row.shuffle, base.shuffle, 6, true)}
      ${line("Four transfer bodies", row.transfer, base.transfer, 6, true)}
    </tbody>
    <tbody>${group("Mean reward over 20 seconds", "Higher is better")}
      ${line("Ordinary motors", row.reward, base.reward, 5)}
      ${line("40 ms motor delay", row.delayed, base.delayed, 5)}
    </tbody>
    <tbody>${group("True reward after a change", "Higher is better")}
      ${line("Reversed goal · final 10 s", row.reversal, base.reversal, 5)}
      ${line("Cable · 64 commands", row.cable, base.cable, 5)}
    </tbody>
    <tbody>${group("Crashes and falls", "Fewer is better")}
      ${line("Planar drone crashes", row.failures.raw_drone, base.failures.raw_drone, 0, true)}
      ${line("Cart and pole falls", row.failures.cartpole, base.failures.cartpole, 0, true)}
      ${line("Quadcopter crashes", row.failures.quad, base.failures.quad, 0, true)}
    </tbody>
  </table>`;
}

function trustOutcome(data, row) {
  const fields = {
    ...bodies,
    polar: "Telescoping arm",
    rover: "Rover",
    ring: "Ring goal",
    feedback: "Ring feedback",
    reversal: "Reversed goal",
    moving: "Moving target",
    moving_benefit: "Moving target feedback",
    tanks_after: "Tanks after the target swap",
    early: "First 2 s after motor reversal",
    late: "Last 10 s after motor reversal",
    long: "60 ms delay",
    change: "Unexpected delay",
  };
  const labels = (keys) =>
    esc(
      new Intl.ListFormat("en").format(
        keys.map((k) => (Object.hasOwn(fields, k) ? fields[k] : k.replaceAll("_", " "))),
      ),
    );
  const { losses, increased, promote } = row.checks;
  const decision =
    row.pass == null
      ? "Outside the primary test"
      : row.pass
        ? "Passed the decision test"
        : "Did not pass the decision test";
  const history =
    row.main < row.shuffle
      ? "The original pairing missed less reward."
      : row.main > row.shuffle
        ? "Reassigning history missed less reward."
        : "The two costs were equal.";
  const wins = [
    ["Decisions", row.wins],
    ["Ordinary motors", row.ordinaryWins],
    ["40 ms motor delay", row.delayedWins],
  ];
  return `<aside class="panel trust-outcome">
    <h2>Training runs ahead</h2>
    <p class="caption">Wins over Original, out of ${data.fits} paired runs.</p>
    <dl class="trust-wins">${wins.map(([label, n]) => `<div><dt>${label}</dt><dd>${n} / ${data.fits}</dd><dd class="trust-track" aria-hidden="true"><span style="width:${(100 * n) / data.fits}%"></span></dd></div>`).join("")}</dl>
    <h3>${decision}</h3>
    <p>${row.pass == null ? "Only the three primary methods entered the decision test." : "The average gap must shrink, with at least ten wins and both statistical checks passed."}</p>
    <h3>${promote ? "Passed the driving checks" : "Did not pass the driving checks"}</h3>
    <p>Mean reward must rise with at least ten wins at each timing. More failures or consistent losses rule a method out.</p>
    ${losses.length ? `<p><strong>Consistent losses</strong> · ${labels(losses)}</p>` : ""}
    ${increased.length ? `<p><strong>More failures</strong> · ${labels(increased)}</p>` : ""}
    <h3>Did the right history help?</h3>
    <p>${history} We shifted histories between starts and averaged all eight pairings, including the original. Each menu kept its own forecasts.</p>
  </aside>`;
}

function pairedGoals(study, key) {
  const pairs = study.pairs;
  const row = pairs?.methods[key];
  if (!row) return "";
  const gains = pairs.reports.map((reports, i) => ({
    title: reports === 1 ? "First report" : reports + " reports",
    value: row.D[i][0],
    text: num(row.D[i][0], 5),
  }));
  const details = pairs.reports.map((reports, i) => [
    reports,
    num(row.different[i][0] * 100, 1, false) + "%",
    num(row.D[i][0], 6),
    num(pairs.methods.original.D[i][0], 6),
    num(row.history_gain[i][0], 6),
  ]);
  return `<details class="paired-goals">
    <summary>When could the controller tell two goals apart?</summary>
    <p>Two bodies make the same movements. One gets a false reward once. The other’s goal reverses. The first report is identical. Later reports can reveal the difference.</p>
    <h3>Reward gained by matching the commands to the right worlds</h3>
    <p class="caption">At each checkpoint we compare the proposed commands with the result of swapping them between the two worlds. Positive values mean each choice better suited its own goal on average.</p>
    ${bars(gains, { label: "Reward gained over swapping the proposed commands" })}
    ${table(["Reports", "Different actions", "Selected gain", "Original gain", "History benefit"], details, "Action matching after a surprising reward")}
    <p class="caption">History benefit measures how much reward the selected scorer gains by using the right extra records instead of exchanging them. Each current menu keeps its own forecasts. This diagnostic uses ${count(pairs.count)} distinct pairs and 12 fits. A good match can still miss a better available action.</p>
    ${link("notes?file=round-10/twins.md", "See the uncertainty and the independent repeat")}
  </details>`;
}

function recoveryResults(study) {
  const test = study.recovery;
  if (!test) return "";
  const row = test.rewards.All;
  const names = ["original", "prior", "rank", "menu", "noisy", "noisy-menu"];
  const rows = entries(test.rewards).map(([k, values]) => [
    esc(k),
    ...names.map((name) => num(values[name], 5, false)),
  ]);
  return `<h3>What happened when the models steered?</h3>
    <p>On ${count(test.paths)} new cable paths, mean reward was <strong>${num(row.original, 5, false)}</strong> for Original, <strong>${num(row.rank, 5, false)}</strong> for ranking and <strong>${num(row.noisy, 5, false)}</strong> for ranking trained with noisy reports.</p>
    <details class="paired-goals">
      <summary>Compare clean reports, unreliable reports and motor delays</summary>
      <p>Higher is better. Each controller made ${test.steps} decisions after a shared start. The arrows show the reporting channel before and after each controller took over. We scored the true goal even when the reports were wrong.</p>
      ${table(["Condition", "Original", "Prior", "Rank", "Menu only", "Noisy", "Noisy · menu only"], rows, "True reward when the controller steers after a change in report quality")}
      <p class="caption">Menu only removes the extra 16 records during training and use. Both forecasts still appear on the menu. The prior ignores reported reward. The delay rows average over the four channels.</p>
    </details>`;
}

function feedbackReliability(study) {
  const test = study.reliability;
  if (!test) return "";
  const [all, ...rows] = test.responses;
  const percent = (v) => num(100 * v, 1, false) + "%";
  const series = (x, label, style) =>
    `<span class="reliability-value ${style}"><span class="reliability-track" aria-hidden="true"><i style="width:${100 * x}%"></i></span><span class="number"><span class="sr-only">${label} </span>${percent(x)}</span></span>`;
  return `<section class="panel reliability">
    <h2>Did the model trust reliable feedback more?</h2>
    <p>On the same command menu, the ranker followed the corrected forecast <strong>${percent(all.clean)}</strong> of the time with clean records and <strong>${percent(all.noisy)}</strong> with unreliable records.</p>
    <div class="reliability-grid" role="group" aria-label="How often the ranker followed the corrected forecast">
      <div class="reliability-row"><strong>Reports</strong><strong>Clean</strong><strong>Unreliable</strong></div>
      ${rows.map((row, i) => `<div class="reliability-row"><span>${test.reports[i]}</span>${series(row.clean, "Clean", "clean")}${series(row.noisy, "Unreliable", "noisy")}</div>`).join("")}
    </div>
    <p class="caption">Only decisions where the initial and corrected forecasts picked different commands count. Before the switch, the records match. After it, the unreliable channel replaces half the reports on average.</p>
    <p class="caption">This test used ${count(test.paths)} fixed paths and the 12 repeat fits. Swapping the extra records leaves the menu unchanged. Each row averages the rates for the 12 fits.</p>
    ${recoveryResults(study)}
    <div class="more-notes">${link("notes?file=round-10/reliability.md", "See how the test works")}${link("notes?file=round-10/recovery.md", "What if each model steers?")}</div>
  </section>`;
}

function freshRanking(study) {
  if (!study.repeat) return "";
  const { fits, methods } = study.repeat;
  const labels = {
    original: "Original",
    rank: "Ranking",
    menu: "Menu only",
    average: "Four-tick mean",
    "average-menu": "Mean · menu only",
    noisy: "Noisy training",
  };
  const rows = entries(labels).map(([key, title]) => {
    const r = methods[key];
    const result = (value, places, wins) => num(value, places, false) + (key === "original" ? "" : ` (${wins})`);
    return [
      title,
      result(r.missed, 6, r.wins),
      ...["main", "delayed", "reversal"].map((metric) => result(r[metric], 5, r.drivingWins[metric])),
    ];
  });
  return `<details class="paired-goals">
    <summary>Did ranking work on ${fits} new fits?</summary>
    <p>Each new fit used a fresh base network shared across methods. Menu only keeps both forecasts and removes the extra record of recent outcomes. The other versions changed how we generated feedback in training.</p>
    ${table(["Method", "Missed", "Ordinary", "40 ms delay", "Reversed"], rows, "Repeat using new fits and starts")}
    <p class="caption">Parentheses count fits ahead of Original out of ${fits}. Lower missed reward is better. Higher is better for the last three columns, which show reward when each model drives itself. The driving checks require at least ten wins at each motor timing.</p>
    ${link("notes?file=round-10/replication.md", "Compare all three formal tests")}
  </details>`;
}

function installedRanking(study) {
  if (!study.installed) return "";
  const { starts, presets } = study.installed;
  const names = {
    candidate: "Default · 460",
    "r10-original": "Original · 1000",
    "r10-relative-regret": "Ranking · 1000",
  };
  const rows = entries(names).map(([key, title]) => [
    title,
    ...["main", "delayed", "transfer", "delayed_transfer", "reversal"].map((k) => num(presets[key][k], 5, false)),
  ]);
  return `<details class="paired-goals">
    <summary>How do the saved viewer models compare?</summary>
    <p>Mean reward on ${starts} different paired starts. Higher is better. The first two scores use the seven main bodies. Transfer covers the four extra bodies at both timings. Reversed scores the final ten seconds after the goal flips.</p>
    ${table(["Saved file", "Ordinary", "40 ms delay", "Transfer", "Transfer · 40 ms", "Reversed"], rows, "Comparison of three fixed viewer presets")}
    <p class="caption">Each row uses one file. Only the two fit 1000 rows share a predictor. A single file cannot show how often a training method succeeds.</p>
    ${link("notes?file=round-10/installed.md", "Check failures, intervals and replays")}
  </details>`;
}

function trustPage(data, f, picker) {
  const study = data.trust;
  const first = valid(
    f.first,
    Object.keys(study.methods).filter((k) => k !== "original"),
    "relative-regret",
  );
  const row = study.methods[first];
  const model = "r10-" + first;
  const trial = researchTrials[model];
  const live = trial && !snapshot ? liveLink({ model, ...trial, stop: 1 }) : "";
  const baseline = study.methods.original.main;
  const missed = row.main - baseline;
  const percent = baseline > 0 ? Math.abs((missed * 100) / baseline) : 0;
  const magnitude = percent >= 0.01 ? percent.toFixed(2) + "%" : num(Math.abs(missed), 8, false);
  const effect =
    missed === 0
      ? "Both methods missed the same reward on the main choices."
      : `The average gap to the best command ${missed < 0 ? "shrank" : "grew"} by ${magnitude}.`;
  const related = [
    ["README", "Full findings"],
    ["decisions", "Decision test"],
    ["driving", "Driving checks"],
    ["stress", "Cable tests"],
    ["twins", "Paired surprises"],
    ["selectivity", "Which commands changed?"],
    ["replication", "Fresh training runs"],
    ["installed", "Compare with Fit 460"],
    ["live", "All 3D demos"],
  ];
  return `${section("When should feedback change a decision?", "Original always uses recent rewards to correct its prediction. Can a learned rule decide when that correction helps?")}
    <div class="toolbar research-tools trust-tools">${picker}${trustPicker(study.methods, first)}</div>
    <div class="feature trust-results">
      <article class="panel">
        ${figureHead(esc(row.label) + " vs Original", openData("Save this test"))}
        <p class="dek"><strong>${effect}</strong> The table shows changes from Original. Green marks improvements.</p>
        ${trustMeasures(study, row)}
        ${footnote(`The models see the same ${count(study.decisions)} decisions and ${count(study.transfer)} transfer decisions. In full visits each drives itself on ${study.starts} starts per body. Failure counts include every restart with ordinary motors.`)}
        ${pairedGoals(study, first)}
        ${first === "relative-regret" ? freshRanking(study) : ""}
      </article>
      ${trustOutcome(study, row)}
    </div>
    ${first === "relative-regret" ? feedbackReliability(study) : ""}
    <aside class="explain"><h2>The live default is unchanged</h2>
      <p>Original is the control for this study. A separate set of fresh starts compares the installed Fit 460 with two experimental files.</p>
      ${installedRanking(study)}
      ${live ? `<div class="more-notes">${live}<span>Fit 1000 · ${esc(trial.body === "polar" ? "Telescoping arm" : (bodies[trial.body] ?? "Rover"))}${trial.delay ? " · 40 ms delay" : ""} · start ${trial.seed}</span></div>` : ""}
      ${
        first === "relative-regret" && study.repeat && !snapshot
          ? `<p>Compare the two training recipes from fit 1020. The viewer gives each model ordinary feedback.</p>
        <div class="more-notes">${["r10-rank", "r10-noisy"]
          .map((k) =>
            liveLink(
              { model: k, ...researchTrials[k], stop: 1 },
              k === "r10-rank" ? "Rank vs Noisy · Cart and pole" : "Noisy vs Rank · Delayed rover",
            ),
          )
          .join("")}</div>`
          : ""
      }
      <div class="more-notes">${related
        .filter(([key]) => study.notes?.includes(`round-10/${key}.md`))
        .map(([key, title]) => link(`notes?file=round-10/${key}.md`, title))
        .join("")}</div>
    </aside>`;
}

function proposalIntervals(study, first) {
  const options = study.primary.includes(first) ? study.primary : [...study.primary, first];
  const extent = Math.max(
    ...options.flatMap((id) => {
      const { gain, low, high } = study.methods[id].main;
      return [Math.abs(gain), Math.abs(low), Math.abs(high)];
    }),
    0.0001,
  );
  const x = (n) => 50 + (46 * n) / extent;
  const lines = options
    .map((key) => {
      const {
        label,
        main: { low, high, gain },
      } = study.methods[key];
      return `<a class="proposal-interval" href="#research?group=proposals&amp;first=${esc(key)}" ${key === first ? 'aria-current="true"' : ""}>
      <strong>${esc(label)}</strong>
      <span class="proposal-axis" aria-hidden="true">
        <i style="left:${x(low)}%;width:${x(high) - x(low)}%"></i>
        <b style="left:${x(gain)}%"></b>
      </span>
      <span class="number">${num(gain, 5)}<small>${num(low, 5)} to ${num(high, 5)}</small></span>
    </a>`;
    })
    .join("");
  return `<div class="proposal-intervals" role="group" aria-label="Change in 20-second reward from Rank with paired 95% intervals">${lines}</div>`;
}

function proposalMeasures(study, row) {
  const rank = study.methods.baseline;
  function line(label, a, b, digits = 5, lower = false) {
    const value = a - b;
    const good = lower ? -value : value;
    const mood = Number(Math.abs(value).toFixed(digits)) === 0 ? "" : good > 0 ? "up" : "down";
    const format = (v) => (digits ? num(v, digits, false) : count(v));
    return `<tr><th scope="row">${label}</th><td>${format(a)}</td><td>${format(b)}</td><td class="${mood}">${num(value, digits)}</td></tr>`;
  }
  const group = (title, hint) =>
    `<tr class="trust-group"><th scope="rowgroup" colspan="4">${title} <span>${hint}</span></th></tr>`;
  return `<table class="trust-measures" aria-label="Selected method and Rank on the same starts">
    <thead><tr><th scope="col">Measure</th><th scope="col">${esc(row.label)}</th><th scope="col">Rank</th><th scope="col">Change</th></tr></thead>
    <tbody>
      ${group("Same starting state", "Reward over 160 ms")}
      ${line("Best available", row.best, rank.best, 6)}
      ${line("Actually picked", row.picked, rank.picked, 6)}
      ${group("Each model steers", "Reward over 20 seconds unless stated")}
      ${line("Both main delays", row.score, rank.score)}
      ${line("Ordinary motors", row.measurements.main, rank.measurements.main)}
      ${line("40 ms delay", row.measurements.delayed, rank.measurements.delayed)}
      ${line("60 ms delay", row.measurements.long, rank.measurements.long)}
      ${line("Hidden delay · final 10 s", row.measurements.change, rank.measurements.change)}
      ${line("Four transfer bodies", row.measurements.transfer_both, rank.measurements.transfer_both)}
      ${line("Cable · 64 commands", row.cable, rank.cable)}
      ${group("Crashes and falls", "Ordinary motors · lower is better")}
      ${line("Drone", row.failures.raw_drone, rank.failures.raw_drone, 0, true)}
      ${line("Cart and pole", row.failures.cartpole, rank.failures.cartpole, 0, true)}
      ${line("Quadcopter", row.failures.quad, rank.failures.quad, 0, true)}
    </tbody>
  </table>`;
}

function proposalFollowups(study, key) {
  const rank = study.methods.baseline;
  const method = study.methods[key];
  if (!method.primary) return "";
  const budgets = [
    study.budgets["eleven-baseline"],
    study.budgets["eleven-" + key],
    ...[rank, method].map((row) => ({
      label: row.label + " · 20",
      score: { mean: row.score },
      cpu: row.timing.p50,
    })),
    study.budgets.wide40,
    study.budgets.wide128,
  ];
  const versions = ["baseline", key, "rescore-" + key, "hold-" + key, "release-" + key]
    .map((name) => study.followup[name])
    .filter(Boolean);
  const examples = ["hold", "release"]
    .map((kind) => {
      const model = "r11-" + kind + "-" + key;
      const plan = researchTrials[model];
      return plan ? liveLink({ model, ...plan, stop: 1 }, "Watch " + kind + " vs original") : "";
    })
    .join("");
  const release = study.followup["release-" + key];
  const comparison = release
    ? `Release beat the original ${esc(method.label)} in ${release.matched.positive} of ${study.fits} blocks. It beat Rank in ${release.score.positive}.`
    : "The residual scorer can move beyond both original forecasts. Here it also changes the initial probe scores.";
  return `<div class="feature trust-results">
    <article class="panel">
      <h2>Does a larger search pay off?</h2>
      <p class="dek">Each row uses the same starts. The number beside the method is the average count of forecasts per decision.</p>
      <table class="trust-measures" aria-label="Reward and controller time by forecast count">
        <thead><tr><th scope="col">Method</th><th scope="col">Reward</th><th scope="col">vs Rank 20</th><th scope="col">CPU ms</th></tr></thead>
        <tbody>${budgets.map((r) => `<tr><th scope="row">${esc(r.label)}</th><td>${num(r.score.mean, 5, false)}</td><td>${num(r.score.mean - rank.score, 5)}</td><td>${num(r.cpu, 2, false)}</td></tr>`).join("")}</tbody>
      </table>
      ${footnote("Median controller time on one CPU thread. Refinement and Hybrid make two passes. The four transfer bodies are reported separately.")}
      <div class="more-notes">${link("notes?file=round-11/budgets.md", "See body results and crashes")}</div>
    </article>
    <article class="panel">
      <h2>What happened on new starts?</h2>
      <p class="dek">The same networks drove from 96 new starting conditions. Residual changes the scoring rule.${versions.length > 3 ? " Hold and Release train the generator on outcomes after 640 ms." : ""}</p>
      <table class="trust-measures" aria-label="Reward on new starts relative to Rank">
        <thead><tr><th scope="col">Method</th><th scope="col">Reward</th><th scope="col">vs Rank</th><th scope="col">Wins</th></tr></thead>
        <tbody>${versions.map((r, i) => `<tr><th scope="row">${esc(r.label)}</th><td>${num(r.score.mean, 5, false)}</td><td>${i ? num(r.score.gain, 5) : "—"}</td><td>${i ? r.score.positive + "/" + study.fits : "—"}</td></tr>`).join("")}</tbody>
      </table>
      <p>${comparison}</p>
      ${footnote("Wins count training blocks with a higher mean than Rank on these same new starts. Each model scored 20 options per decision on average.")}
      <div class="more-notes">${examples}${link("notes?file=round-11/horizon.md", "See changes in motor use")}</div>
    </article>
  </div>`;
}

function proposalsPage(data, f, picker) {
  const study = data.proposals;
  const names = Object.fromEntries(
    entries(study.methods)
      .filter(([k]) => k !== "baseline")
      .map(([k, v]) => [k, v.label]),
  );
  const first = valid(f.first, Object.keys(names), "refine-slope");
  const row = study.methods[first],
    rank = study.methods.baseline;
  const model = "r11-" + first;
  const trial = researchTrials[model];
  const live = row.live && trial ? liveLink({ model, ...trial, stop: 1 }, "Watch " + row.label + " vs Rank") : "";
  const matched = study.budgets["eleven-" + first];
  const statsByBody = entries(study.bodies).map(([k, title]) => ({
    title,
    value: row.body[k],
    text: num(row.body[k], 4),
  }));
  const links = [
    ["README", "All findings"],
    ["driving", "Driving results"],
    ["selection", "Ranking limits"],
    ["budgets", "Planning cost"],
    ["horizon", "Longer training targets"],
    ["axes", "Independent axes"],
    ["live", "Live 3D guide"],
  ];
  const checks = !row.primary
    ? "This is a diagnostic control."
    : row.eligible
      ? "Passed the comparison with Rank."
      : "Did not pass the driving criteria.";
  const short =
    row.best > rank.best && row.picked < rank.picked
      ? "The menu contained better commands, but Rank chose worse ones on average."
      : "Compare the best command in each menu with the command the model actually picked.";
  return `${section("Can the model invent better motor commands?", "Three methods propose new actions. The same learned ranker chooses which one to send to the motors.")}
    <div class="toolbar research-tools trust-tools">${picker}${select("first", "Method", names, first)}</div>
    <div class="feature trust-results">
      <article class="panel">
        ${figureHead("Did the new actions improve control?", openData("Save this test"))}
        <p class="dek"><strong>None of the three methods passed.</strong> Refinement was closest to Rank. The two trained generators scored lower across all ${study.fits} fits.</p>
        ${proposalIntervals(study, first)}
        ${footnote("Each dot shows the average reward change over 20 seconds. The line shows the paired 95% interval. Right of center is better than Rank. Select a row to inspect it.")}
      </article>
      <aside class="panel trust-outcome">
        <h2>${esc(row.label)} vs Rank</h2>
        <p>${esc(row.about)}</p>
        <p><strong>${row.main.positive} of ${study.fits} fits improved.</strong> ${checks}</p>
        <p>${num(100 * row.saturated, 1, false)}% of the extra motor coordinates were near full strength. Rank’s usual draws reached that level ${num(100 * rank.saturated, 1, false)}% of the time.</p>
        ${live ? `<div class="more-notes">${live}</div>` : ""}
        ${footnote("Fit 460 remains the live default. Rank is the baseline for this experiment.")}
      </aside>
    </div>
    <div class="feature trust-results">
      <article class="panel">
        ${figureHead("Offering a command vs choosing it")}
        <p class="dek">${short}</p>
        ${proposalMeasures(study, row)}
        ${footnote(`The first two rows cover ${count(study.decisions)} decisions on seven bodies. Each method then drove on ${study.starts} starts per body and timing. A body can restart more than once in a visit.`)}
      </article>
      <aside class="panel trust-outcome">
        <h2>Where did it help?</h2>
        <p>Change from Rank at 0 and 40 ms, with both delays weighted equally. The last four bodies test transfer.</p>
        ${bars(statsByBody, { label: "Change in driving reward by body" })}
        <h3>How fast did it decide?</h3>
        <p>The controller’s 99th percentile was ${num(row.timing.p99, 2, false)} ms on one CPU thread after the training jobs finished. ${row.timing.misses} of ${count(row.timing.n)} decisions exceeded 80 ms. Under load, ${row.busy.misses} exceeded it.</p>
        ${matched ? `<p>With 11 options per decision, ${esc(row.label)} scored ${num(matched.matched.gain, 5)} relative to Rank with the same budget.</p>` : ""}
        <div class="more-notes">${link("notes?file=round-11/timing.md", "See timing details")}</div>
      </aside>
    </div>
    ${proposalFollowups(study, first)}
    <aside class="explain"><h2>What limits the model’s choices?</h2>
      <p>On a separate set of decisions we offered Rank 108 extra commands. It captured ${num((100 * study.headroom.gained[2]) / study.headroom.options[2], 1, false)}% of the improvement available. The next tests changed the scoring rule and trained the generators on longer consequences.</p>
      <div class="more-notes">${links
        .filter(([k]) => study.notes.includes("round-11/" + k + ".md"))
        .map(([k, title]) => link("notes?file=round-11/" + k + ".md", title))
        .join("")}</div></aside>`;
}

function researchPage(data, f) {
  const { groups, bodies: labels } = data.research;
  const group = studyGroup(data, f.group);
  const picker = select(
    "group",
    "Test",
    Object.fromEntries(researchGroups(data).map((k) => [k, researchViews[k].title])),
    group,
  );
  if (group === "loop") return loopPage(data.loop, f, picker, {
    bars,bodies,count,delta,esc,figureHead,footnote,link,liveLink,num,openData,researchTrials,section,select,stats,table,tabs,valid
  });
  if (group === "proposals") return proposalsPage(data, f, picker);
  if (group === "trust") return trustPage(data, f, picker);
  const { rows, starts, candidate, reference, eligible } = groups[group];
  const view = { first: candidate ?? Object.keys(rows)[0], reference, ...researchViews[group] },
    files = group === "files" || group === "gpuFiles";
  const choices = Object.fromEntries(entries(rows).map(([k, r]) => [k, r.label]));
  const first = valid(f.first, Object.keys(rows), view.first);
  const alternatives = Object.keys(rows).filter((k) => k !== first);
  const ref = valid(f.ref, alternatives, first === view.reference ? view.first : view.reference);
  const left = rows[first],
    right = rows[ref];
  const folder = `round-${view.round || 7}/`;
  const timing = f.timing === "late" ? "late" : "now",
    i = timing === "late" ? 1 : 0;
  const a = left.pairs[i],
    b = right.pairs[i];
  const average = (xs) => xs.reduce((s, n) => s + n, 0) / xs.length;
  const difference = average(a) - average(b);
  const wins = a.filter((n, j) => n > b[j]).length;
  const changes = entries(labels).map(([name, label], j) => ({
    key: name,
    symbol: name,
    title: label,
    value: left.bodies[i][j] - right.bodies[i][j],
  }));
  const failures = ["Planar crashes", "Cart falls", "Quad crashes"];
  const fresh = !files && a.length === 12;
  const frozen = group === "deploymentCheck";
  const context = frozen
    ? "Twelve existing files with eight new starts each"
    : files
      ? "16 shared starts per body"
      : fresh
        ? "Twelve new training runs with eight new starts each"
        : "Six training runs with four starts each";
  const comparisons = (name, v, w) => [esc(name), num(v), num(w), delta(v - w)];
  const watches = {
    "adaptive-341": "adaptive",
    "fixed8-460": "candidate",
    "fixed8-341": "selected",
    "large-original/adaptive-341": "gpu",
  };
  const play =
    files && Object.hasOwn(watches, first) && Object.hasOwn(watches, ref)
      ? liveLink({
          body: "rover",
          model: watches[first],
          reference: watches[ref],
          seed: group === "gpuFiles" ? 94000 : 88000,
          stop: 1,
          ...(i ? { delay: 40 } : {}),
        })
      : researchDemo(group, first, ref, i, rows);
  return `${section("Model research", "Choose a test, compare two models and see where a gain came from. Each pair faces the same simulator starts and motor choices.")}
  <div class="toolbar research-tools">
   ${picker}
   ${tabs("Motor timing", "timing", { now: "Ordinary", late: "40 ms delay" }, timing)}
  </div>
  <div class="panel research-controls">
   ${select("first", "Model", choices, first)}
   <button type="button" class="button" id="swap" data-choice="swap" data-value="${esc(ref)}" data-previous="${esc(first)}" aria-label="Swap the two models">⇄</button>
   ${select("ref", "Compare with", options(alternatives, choices), ref)}
  </div>
  ${view.round === 9 ? rewardHeadline(left, right) : ""}
  <div class="feature research-chart">
    <article class="panel">
      ${figureHead("Reward change by body")}
      <p class="caption">A bar to the right favors ${esc(left.label)}. Each body has the same influence on the average.</p>
      ${bars(changes, { label: "Difference in mean reward on seven simulated bodies" })}
      ${footnote(context + ". Each visit lasts 20 seconds, with a new decision every 80 ms.")}
    </article>
    <aside class="panel result-summary">
      <h2>Seven-body average</h2>
      <p class="result-value">${delta(difference)}</p>
      <p class="result-direction">${esc(left.label)} ${difference > 0 ? "leads" : difference < 0 ? "trails" : "ties"} ${esc(right.label)} ${i ? "with a 40 ms delay" : "with ordinary motors"}.</p>
      <dl class="pairs">
        <div><dt>${esc(left.label)}</dt><dd>${num(average(a))}</dd></div>
        <div><dt>${esc(right.label)}</dt><dd>${num(average(b))}</dd></div>
        <div><dt>${files ? "Starts won" : frozen ? "Files ahead" : "Training runs won"}</dt><dd>${wins} / ${a.length}</dd></div>
        <div><dt>Bodies ahead</dt><dd>${changes.filter((r) => r.value > 0).length} / ${changes.length}</dd></div>
      </dl>
      ${footnote(frozen ? "Each win compares two feedback rules on the same frozen weights and the same eight starts. The weights come from the correction replication. The simulator starts are new." : view.round === 9 ? "Each win compares models trained on the same examples and tested on the same eight starts. Each training study uses separate seeds." : files ? "Each result describes one saved file on these starts." : fresh ? "Each win compares two freshly trained controllers on the same eight starts. These evaluation starts were held out of the initial selection. Follow-up tests reuse them." : "Each point compares independently trained weights on the same starts. These six runs helped choose what to try next.")}
      ${play}
    </aside>
  </div>
  <aside class="explain"><h2>${view.round >= 8 ? "How to read this test" : "What did this test tell us?"}</h2><p>${esc(view.text)}${eligible === false ? " No recipe cleared all development checks. The follow-up is exploratory." : ""}</p>
   <div class="more-notes">${link("notes?file=" + folder + view.note + ".md", "Read the full test")}${view.round >= 8 ? link("notes?file=" + designFor(folder + view.note + ".md"), "Read the design") : link("model", "How two-step training works")}${link("notes?file=" + folder + "live.md", "Browse all 3D demos")}</div>
  </aside>
  ${groups[group].world ? trainingPhases(groups[group], i) : ""}
  ${view.round >= 8 ? decisionPanel(left, right, i, view.note, view.round) : ""}
  <section class="panel research-detail">
   ${figureHead("Where did the models fail?", openData("Save this test"))}
   <p class="dek">Fewer crashes and falls are better. Counts include all restarts across ${starts} visits per body ${i ? "with a 40 ms motor delay" : "with ordinary motors"}.</p>
   ${table(
     ["Failure", left.label, right.label, "Difference"],
     failures.map((title, j) => {
       const x = left.failures[i][j],
         y = right.failures[i][j];
       return [title, count(x), count(y), num(x - y, 0)];
     }),
     "Crashes and falls by mechanism",
   )}
  </section>
  ${trainingTable(left, right)}
  <section class="panel research-detail">
   ${figureHead(view.round === 9 ? "Full visits on the seven main bodies" : "Scores for every body")}
   ${table(
     ["Body", left.label, right.label, "Difference"],
     changes.map((r, j) => comparisons(r.title, left.bodies[i][j], right.bodies[i][j])),
     "Reward by body",
   )}
   ${
     left.transferVisits
       ? `<h2>Full visits on four transfer bodies</h2>
   ${footnote("These bodies were absent from training. Their results are separate from the seven-body average above. Higher reward is better.")}
   ${table(
     ["Body", left.label, right.label, "Difference"],
     entries(left.transferVisits).map(([name, v]) => comparisons(name, v[i], right.transferVisits[name][i])),
     "Full-visit reward on transfer bodies",
   )}`
       : ""
   }
   ${
     files
       ? ""
       : `<h2>Separate goal tests</h2>${footnote(view.round === 9 ? "These tests use ordinary motors. Each feedback score measures the gain from receiving the correct reward for that goal, compared with receiving the reward for reaching the center. A model that ignores reward scores zero on both feedback measures." : "These tests always use ordinary motors. The feedback score measures the benefit of receiving the correct rewards.")}
     ${table(
       ["Measure", left.label, right.label, "Difference"],
       ["Ring feedback", "After reversal", "Moving goal", ...(left.goals.length > 3 ? ["Moving feedback"] : [])].map(
         (n, j) => comparisons(n, left.goals[j], right.goals[j]),
       ),
       "Changing goals",
     )}`
   }
    ${footnote(esc(left.label) + " has " + count(left.weights) + " weights. " + esc(right.label) + " has " + count(right.weights) + ". The weights stay fixed throughout each visit.")}
  </section>
  <div class="more-notes">${link("notes?file=" + folder + "README.md", "Research notebook")}${link("overview?set=gpu", "Large 341 on 96 fresh starts")}${link("overview?set=adaptive", "Adaptive 341 on 96 fresh starts")}</div>`;
}

const notePath = (file) => (file.includes("/") ? file : "round-5/" + file);
const loopNotes = {
  "round-12/README.md": "Round 12 · One recurrent network",
  "round-12/live.md": "Watch one network act in the simulator",
  "round-12/architecture.md": "How the shared network works",
  "round-12/objective.md": "What the training objective can leave out",
  "round-12/results.md": "Every independent training run",
  "round-12/installed.md": "Scores for the exact files in the viewer",
  "round-12/installed-design.md": "Testing the saved controllers on new starts",
  "round-12/external.md": "Transfer to fourteen MuJoCo tasks",
  "round-12/external-design.md": "Testing another simulator with no retraining",
  "round-12/crossed-design.md": "Give every model the same 48 new starts",
  "round-12/response-design.md": "Change the reward message and preserve the score",
  "round-12/feedback-design.md": "Learning from different kinds of feedback",
  "round-12/feedback.md": "Does varied feedback help transfer?",
  "round-12/unseen-design.md": "A test on larger unfamiliar bodies",
  "round-12/unseen.md": "Transfer to six tasks with more sensors and motors",
  "round-12/equal-design.md": "Match training updates after live practice",
  "round-12/diagnostics.md": "Self-estimation, memory and elapsed time",
  "round-12/development.md": "What we tried and why",
  "round-12/measurements.md": "Pilot results and training schedules",
  "round-12/motor-noise-design.md": "How often should a motor get a new random input?",
  "round-12/motor-noise.md": "Separating motor identity from continuous noise",
  "round-12/numerics-design.md": "Trace the first difference between identical motors",
  "round-12/numerics.md": "How arithmetic changes the path of a drone",
  "round-12/prediction-design.md": "How to test private predictions",
  "round-12/private-design.md": "Can another pass help with no new evidence?",
  "round-12/preference-design.md": "When preferences change without a cue",
  "round-12/utility-design.md": "Test changing goals on twelve new networks",
  "round-12/volatility-design.md": "Teach different patterns of change",
  "round-12/volatility.md": "How quickly does the model forget a goal?",
  "round-12/purposes.md": "Same physics, five purposes",
  "round-12/purposes-design.md": "Change only what behavior receives reward",
  "round-12/effect-design.md": "Estimate what an action changes after motor delay",
  "round-12/interference.md": "Do forecasting and control pull the weights in different directions?",
  "round-12/actor.md": "Do predicted and real outcomes teach the same movement?",
  "round-12/actor-design.md": "Compare two ways to update one motor command",
  "round-12/time-credit.md": "Short and long rewards in generated practice",
  "round-12/temporal.md": "Learning how far to predict",
  "round-12/temporal-design.md": "Let later steering choose a prediction horizon",
  "round-12/time-credit-design.md": "How long to follow a practice command",
  "round-12/lasting.md": "Can the best quick move hurt later?",
  "round-12/lasting-design.md": "Observe the same action for another second",
  "round-12/teaching.md": "How later steering changes prediction practice",
  "round-12/teaching-design.md": "Learn the emphasis of three prediction objectives",
  "round-12/direction-design.md": "Would a small change in motor force help?",
  "round-12/slope-design.md": "Using a prediction to teach the same controller",
  "round-12/capacity-design.md": "More experience, more weights or continued forecast practice?",
  "round-12/cadence-design.md": "Testing the larger model with its learned timing",
  "round-12/cadence.md": "Choosing when to take a second reading",
  "round-12/refit-design.md": "Change the learning rate and delivery of readings",
  "round-12/refit.md": "Can different training settings help the wider controller?",
  "round-12/practice-length-design.md": "Continuing the original training worlds",
  "round-12/practice-length.md": "How does performance change during a life?",
  "round-12/later-readings.md": "Would more observations help later in life?",
  "round-12/exposure-design.md": "How to vary training duration and credit separately",
  "round-12/exposure.md": "Long visits and learning across time",
  "round-12/lifetime-design.md": "How to vary lifetime while matching experience",
  "round-12/lifetime.md": "From 2.56 seconds of practice to 11 minutes of control",
  "round-12/history-design.md": "How to isolate the effect of older memory",
  "round-12/history.md": "What happens when older memory is removed?",
  "round-12/continuity-design.md": "Separate physical practice from recurrent memory",
  "round-12/continuity.md": "Which kinds of continuity help?",
  "round-12/duration-design.md": "Combine longer training with changing goals",
  "round-12/duration.md": "What longer training does for adaptation",
  "round-12/duration-fixed-design.md": "Test the longer-trained files on 96 new starts",
  "round-12/duration-fixed.md": "Long Mixed in the live comparison",
  "round-12/duration-transfer-design.md": "Test longer practice on two sets of unfamiliar tasks",
  "round-12/duration-transfer.md": "Does longer practice help in another simulator?",
  "round-12/frequency-design.md": "Increase the share of hidden goal changes",
  "round-12/frequency.md": "How the frequency of changes affects control",
  "round-12/frequency-fixed-design.md": "Test the Long Changing file on 96 new starts",
  "round-12/frequency-fixed.md": "Long Changing in the live comparison",
  "round-12/frequency-transfer-design.md": "Test more frequent changes on unfamiliar tasks",
  "round-12/frequency-transfer.md": "Do more frequent changes help in another simulator?",
  "round-12/stability-design.md": "Count failures separately from reward",
  "round-12/stability.md": "Which bodies lose control more often?",
  "round-12/endurance-design.md": "How to test eight consecutive viewer rounds",
  "round-12/endurance.md": "Do the saved controllers keep control for 160 seconds?",
  "round-12/motor-strength-design.md": "How to isolate the effect of a motor command",
  "round-12/motor-strength.md": "Do weaker commands prevent crashes?",
  "round-12/coverage-design.md": "How to test harder practice without changing the network",
  "round-12/device-design.md": "Which controls change after moving practice to the GPU?",
  "round-12/device-effects.md": "How much did scores change between CPU and GPU training?",
  "round-12/batch-scale.md": "Does seeing more worlds per update help?",
  "round-12/gradient-share.md": "How often do flight examples agree on what to learn?",
  "round-12/anchors-design.md": "Zero command and expert comparisons",
  "round-12/coverage.md": "Can the network learn to fly and keep its other skills?",
  "round-12/coverage-transfer.md": "Does practice with coupled forces transfer?",
  "round-12/flight-design.md": "How to tell hovering from target tracking",
  "round-12/flight.md": "Time airborne, target distance and the cost to other skills",
  "round-12/flight-budget-design.md": "Will the longer flight practice help eight other networks?",
  "round-12/flight-budget.md": "Flight after retraining and the cost to other skills",
  "round-12/long-wiring-design.md": "Can long practice also teach recovery when motors reverse?",
  "round-12/long-wiring.md": "Long practice with changing motors",
  "round-12/demo-design.md": "How to choose one controller for the demonstration",
  "round-12/demo.md": "One controller on fresh starts and hidden bodies",
  "round-12/blind-design.md": "How to keep two test bodies unseen during training",
  "round-12/blind.md": "What happened on the two hidden bodies?",
  "round-12/refinement-design.md": "Separating practice time, mechanical variety and retention",
  "round-12/refinement.md": "Which practice preserved earlier skills?",
  "round-12/refinement-transfer.md": "Does practice on other mechanisms help outside the simulator?",
  "round-12/physical-fixed-design.md": "How to check the exact flight controllers on 96 new starts",
  "round-12/physical-fixed.md": "Which flight controllers kept their other skills?",
  "round-12/coverage-curves.md": "What happened at intermediate flight checkpoints?",
  "round-12/rover-history-design.md": "Separate a change in motor commands from a change in experience",
  "round-12/rover-history.md": "What changed when the rover began turning?",
  "round-12/motor-memory-design.md": "An independent check of changing motor effects",
  "round-12/motor-memory.md": "How quickly did the controller respond to a motor reversal?",
  "round-12/wiring-reset-design.md": "Erase only the recurrent state in a controlled test",
  "round-12/wiring-reset.md": "Did memory help with the new wiring?",
  "round-12/state-distance-design.md": "Give two histories the same later evidence",
  "round-12/state-distance.md": "How long do old commands affect the neural state?",
  "round-12/changing-design.md": "Teach adaptation by changing hidden properties during practice",
  "round-12/changing.md": "Can the same controller revise what it learned?",
  "round-12/practice-order.md": "Can four practice updates undo earlier gains?",
  "round-12/fall-audit.md": "Tracing how an observed fall changes the next action",
  "round-12/recovery-design.md": "Test the learning signal after a fall",
  "round-12/recovery.md": "Does learning from a fall improve flight?",
  "round-12/batching-design.md": "Mixing experience across and within updates",
  "round-12/batching.md": "Which practice orders keep earlier skills?",
  "round-12/restart-design.md": "How large should the first weight updates be?",
  "round-12/warmup-design.md": "Train the motor output before changing the recurrent weights",
  "round-12/warm-measurements.md": "Check retention during and after warm-up",
  "round-12/warmup.md": "Does protecting the recurrent weights improve control?",
  "round-12/warm-transfer-design.md": "Test motor warm-up on unfamiliar tasks",
  "round-12/warm-transfer.md": "Transfer after motor warm-up",
  "round-12/scaling.md": "Scaling results over eight training runs",
  "round-12/decisions.md": "Do better estimates lead to better actions?",
  "round-12/coupling-design.md": "When one motor changes what another should do",
  "round-12/interaction-design.md": "Measuring interactions in the simulator",
  "round-12/interactions.md": "Learning how motors work together",
  "round-12/credit-design.md": "Let prediction errors reach earlier memories",
  "round-12/credit.md": "How earlier memory writes affect action choice",
  "round-12/order-design.md": "Teach the model to rank actions",
  "round-12/order.md": "What better action rankings change",
  "round-12/wiring-design.md": "Flip the motors and match the observation history",
  "round-12/wiring.md": "What the network remembers about its motors",
  "round-12/correction-design.md": "Learn from alternatives close to the chosen command",
  "round-12/corrections.md": "Do motor corrections improve control?",
  "round-12/selection.md": "Choosing the training recipes for independent testing",
  "round-12/consequence-design.md": "Compare action effects, joint learning and scale",
  "round-12/consequences.md": "Do action predictions help across training runs?",
  "round-12/assessment.md": "Does the controller recognize its own errors?",
  "round-12/assessment-design.md": "Check confidence on the question each network learned",
  "round-12/shortlist.md": "What happens to the best two actions?",
  "round-12/shortlist-design.md": "Separate mistakes in the shortlist and final choice",
  "round-12/breadth-design.md": "How to test every subset of possible commands",
  "round-12/breadth.md": "Does considering more alternatives pay?",
  "round-12/followthrough-design.md": "Give the same weights more time and test recovery",
  "round-12/followthrough.md": "Extra processing, new information and recovery",
  "round-12/allocation-design.md": "Measuring the value of another reading",
  "round-12/request-design.md": "Intervene on one request at a time",
  "round-12/between-design.md": "Change memory between measurements",
  "round-12/between.md": "What an extra update does before the next reading",
  "round-12/spare-design.md": "Learn how much spare time to use",
  "round-12/spare.md": "Where the network spends its time",
  "round-12/spare-exchange-design.md": "Match spending per visit and at each moment",
  "round-12/spare-exchange.md": "What happens when the same calls are reassigned?",
  "round-12/private-timing-design.md": "Test private memory updates across twelve new runs",
  "round-12/private-timing.md": "When extra memory updates help",
  "round-12/silent-value.md": "What one extra memory update is worth",
  "round-12/silent-value-design.md": "Change the number of updates at one instant",
  "round-12/depth-audit.md": "Did training value a memory update correctly?",
  "round-12/depth-audit-design.md": "Compare a gradient with the actual consequences",
  "round-12/depth-return.md": "Does learning from measured outcomes help?",
  "round-12/depth-return-design.md": "Use the cost and benefit of a memory update",
  "round-12/reproduce.md": "Reproduce Round 12",
  "round-12/research.md": "What other labs found about recurrence and planning",
  "round-12/protocol.md": "Three proposals for shared computation",
  "round-12/confirmation.md": "Comparing direct control with Rank",
  "round-12/pretraining-design.md": "Measuring the effect of physics pretraining",
  "round-12/online-design.md": "Combining both training stages",
  "round-12/review.md": "Independent review and corrections",
};
const proposalNotes = {
  "round-11/README.md": "Round 11 · Can the model invent better motor commands?",
  "round-11/driving.md": "How the proposals performed over 20 seconds",
  "round-11/decisions.md": "Better actions and worse choices",
  "round-11/live.md": "Watch the eight new live comparisons",
  "round-11/headroom.md": "How much does the sampler leave out?",
  "round-11/research.md": "What researchers learned about proposing actions",
  "round-11/direct.md": "Generate actions from recent history",
  "round-11/direct-scale.md": "Scale direct generation",
  "round-11/refine.md": "Refine commands using predictions",
  "round-11/hybrid.md": "Learn a search update from nine probes",
  "round-11/hybrid-scale.md": "Scale the hybrid generator",
  "round-11/cable.md": "Feedback and motor count on a cable",
  "round-11/axes.md": "Independent axes and recovery after reversal",
  "round-11/selection.md": "Which commands can the ranker choose?",
  "round-11/budgets.md": "Try fewer or more commands",
  "round-11/timing.md": "Timing on one CPU thread",
  "round-11/horizon.md": "What if training looks further ahead?",
  "round-11/audit.md": "Round 11 data and verification",
  "round-11/protocol.md": "Design of the main driving study",
  "round-11/nominations.md": "Which proposals entered the main test?",
  "round-11/cable-plan.md": "Design of the cable experiment",
  "round-11/selection-plan.md": "Design of the ranking follow-up",
  "round-11/budget-plan.md": "Design of the planning cost tests",
  "round-11/horizon-plan.md": "Design of the longer training targets",
  "round-11/reproduce.md": "Reproduce Round 11",
};
const trustNotes = {
  "round-10/README.md": "Round 10 · When should feedback change a decision?",
  "round-10/decisions.md": "Reward missed on identical commands",
  "round-10/driving.md": "How the controllers drive for 20 seconds",
  "round-10/stress.md": "What happens when feedback is misleading?",
  "round-10/twins.md": "Can the same movements reveal two different goals?",
  "round-10/selectivity.md": "Which useful and harmful corrections survived?",
  "round-10/reliability.md": "Switch between clean and unreliable reports",
  "round-10/recovery.md": "Steer while the reliability of reports changes",
  "round-10/live.md": "Watch ten experimental controllers in Live 3D",
  "round-10/installed.md": "How the viewer models compare with Fit 460",
  "external/when-to-trust-feedback.md": "What researchers learned about feedback",
  "round-10/audit.md": "Audit the evidence behind the training decision",
  "round-10/relative.md": "Learn a correction for each command",
  "round-10/sequence.md": "Learn from the order of recent outcomes",
  "round-10/share.md": "Smoothly update two forecast weights",
  "round-10/paired-training.md": "Train with two goals on the same path",
  "round-10/switch.md": "Learn when to switch forecasts",
  "round-10/diversity.md": "Changing the mix of generated worlds",
  "round-10/balance-pilot.md": "Balance the training examples",
  "round-10/integrated.md": "Average feedback over four physics ticks",
  "round-10/replication.md": "Repeat the feedback test on fresh fits",
  "round-10/timing.md": "How long each decision takes on the CPU",
  "round-10/training.md": "Round 10 training costs",
  "round-10/protocol.md": "Round 10 study design",
  "round-10/confirmation.md": "Which results count as evidence?",
  "round-10/stress-design.md": "How to simulate false and changing feedback",
  "round-10/diversity-plan.md": "How to compare different simulated worlds",
  "round-10/replication-plan.md": "How to repeat the feedback test",
  "round-10/reproduce.md": "Reproduce Round 10",
};
export const notes = {
  ...loopNotes,
  ...proposalNotes,
  ...trustNotes,
  "round-9/README.md": "Round 9 · Where reward learning helped and failed",
  "round-9/decisions.md": "Reward missed on the same commands",
  "round-9/visits.md": "Reward and failures across complete visits",
  "round-9/transfer.md": "Each body, motor delay and goal",
  "round-9/bridge.md": "Replaying the Round 8 comparison",
  "round-9/calibration.md": "What happens when we block a learning signal?",
  "round-9/calibration-transfer.md": "Calibration study by body, delay and goal",
  "round-9/swaps.md": "Which learned function carries the loss?",
  "round-9/swap-protocol.md": "How to recombine frozen predictors",
  "round-9/deployment.md": "What does the live correction buy?",
  "round-9/deployment-transfer.md": "Fixed weights by body, delay and goal",
  "round-9/deployment-protocol.md": "Test matching the live rule to training",
  "round-9/saturation.md": "When does the correction switch off?",
  "round-9/saturation-protocol.md": "How to check calibration saturation",
  "round-9/sensors.md": "Where should sensors interact?",
  "round-9/sensors-transfer.md": "Sensor study by body, delay and goal",
  "round-9/selection.md": "Which sensors matter to each other?",
  "round-9/selection-transfer.md": "Sensor weighting by body, delay and goal",
  "round-9/selection-times.md": "How long sensor weighting takes",
  "round-9/selection-protocol.md": "How to test learned sensor weighting",
  "round-9/replication.md": "Do interactions in the correction transfer?",
  "round-9/replication-transfer.md": "Replication by body, delay and goal",
  "round-9/replication-protocol.md": "How to repeat the correction test",
  "round-9/training.md": "Training costs for twelve recipes",
  "round-9/live.md": "Watch nineteen trained models in Live 3D",
  "round-9/protocol.md": "Round 9 study design",
  "round-9/calibration-protocol.md": "How to isolate the effect of calibration",
  "round-9/sensor-protocol.md": "How to separate sensor interactions",
  "round-9/reproduce.md": "Reproduce Round 9",
  "round-8/README.md": "Round 8 · What training on alternatives changed",
  "round-8/live.md": "Round 8 · Watch the three checkpoints and six training recipes",
  "round-8/fresh.md": "Do better comparisons carry over to new runs?",
  "round-8/fresh-decisions.md": "Which command did the retrained models choose?",
  "round-8/stages.md": "Learn physics first or learn everything together?",
  "round-8/stages-decisions.md": "What stays after training on goals?",
  "round-8/development.md": "Five ways to train on the same 21 commands",
  "round-8/development-decisions.md": "How good were the choices across all nine architectures?",
  "round-8/reuse.md": "Can another training run reuse the physics checkpoint?",
  "round-8/reuse-protocol.md": "How to test reuse on different trajectories",
  "round-8/coverage.md": "More commands or more situations?",
  "round-8/coverage-protocol.md": "Matching the simulation budget for seven and 21 commands",
  "round-8/scoring.md": "Which movement should teach the model to score commands?",
  "round-8/scoring-protocol.md": "Separating prediction errors from reward training",
  "round-8/balance.md": "Do large reward differences dominate training?",
  "round-8/balance-protocol.md": "Balancing comparisons of large and small differences",
  "round-8/generated.md": "Do better choices transfer from generated worlds?",
  "round-8/evidence.md": "What other researchers found about learning from alternatives",
  "round-8/protocol.md": "How we matched data, compute and controls",
  "round-8/stages-protocol.md": "How we separated pretraining from goal learning",
  "round-8/reproduce.md": "Reproduce Round 8",
  "round-7/handoff.md": "Round 7 · What works, what fails and what comes next",
  "round-7/live.md": "Round 7 · Try all 16 models in Live 3D",
  "round-7/README.md": "Round 7 · What helped and what failed",
  "round-7/scale.md": "How much did a larger GPU model help?",
  "round-7/gpu-shortlist.md": "Which trained files reached the next test?",
  "round-7/physics.md": "Letting motor direction change during training",
  "round-7/model-latency.md": "Did all the GPU-trained models run in time?",
  "round-7/unseen.md": "Does lower prediction error lead to better control?",
  "round-7/gpu-files.md": "Comparing the six finalists on identical starts",
  "round-7/learning-protocol.md": "How to compare step sizes and paired goals",
  "round-7/reward-evidence.md": "Which readings does the training reward depend on?",
  "round-7/decision-evidence.md": "Research on learning how to choose actions",
  "round-7/width-evidence.md": "How much does one update change a wide network?",
  "round-7/twin-audit-protocol.md": "Does past feedback identify the current goal?",
  "round-7/gpu-file-results.md": "Large 341 on 96 fresh starts",
  "round-7/compute.md": "What changed at equal GPU training time?",
  "round-7/volume.md": "More simulated worlds or more practice?",
  "round-7/scale-confirm.md": "Testing signed movement on 12 new fits",
  "round-7/physics-confirm.md": "Do changing motors help on 12 new fits?",
  "round-7/width.md": "Do smaller learning steps help wide networks?",
  "round-7/volume-confirm.md": "Testing repeated practice on 12 new fits",
  "round-7/density.md": "Does learning how to combine readings help?",
  "round-7/twins.md": "Learning from two goals on one trajectory",
  "round-7/twin-audit.md": "Past rewards and the choice of a command",
  "round-7/width-confirm.md": "Testing the million-weight model on 12 new fits",
  "round-7/checkpoint-choice.md": "Comparing 84 live controller options",
  "round-7/memory.md": "Which rewards should the model trust?",
  "round-7/motion.md": "Learning how a command moves the body",
  "round-7/horizon-results.md": "Comparing 8, 32 and 128 movements",
  "round-7/recovery.md": "Recovering from unexpected changes",
  "round-7/command-audit.md": "Which command did the model choose?",
  "round-7/motion-command.md": "Better forecasts and worse decisions",
  "round-7/latency.md": "Time per decision on one CPU",
  "round-7/drives.md": "Forecasts on real belt drives",
  "round-7/context-evidence.md": "Research on learning from history",
  "round-7/channel-evidence.md": "Research on anonymous channels",
  "round-7/limits.md": "What can the model infer?",
  "round-7/streams.md": "Generating longer visits",
  "round-7/scale-data.md": "Generating larger sets of matched visits",
  "round-7/checkpoint-protocol.md": "How to select a trained file",
  "round-7/memory-protocol.md": "How to test feedback rules",
  "round-7/motion-protocol.md": "How to test attention for movement",
  "round-7/horizon-protocol.md": "How to isolate history length",
  "round-7/recovery-protocol.md": "How to test unexpected changes",
  "round-7/command-audit-protocol.md": "How to measure the effect of a command",
  "round-7/reached-states.md": "Testing decisions on live histories",
  "round-7/reached-protocol.md": "How to test states the model reaches",
  "round-7/transfer-audit.md": "What made decisions worse on the new bodies?",
  "round-7/transfer-audit-protocol.md": "Where does an advantage disappear?",
  "round-7/gpu-files-protocol.md": "How to select a GPU-trained file",
  "round-7/compute-protocol.md": "How to match GPU training time",
  "round-7/tick-feedback.md": "Scoring each physics tick",
  "round-7/channel-density.md": "How the number of sensors affects reward",
  "round-7/redundancy.md": "Same readings, more copies",
  "round-7/density-protocol.md": "Can the model learn how to combine readings?",
  "round-7/redundancy-protocol.md": "Do extra copies change the command?",
  "round-7/volume-protocol.md": "More experience or more varied worlds?",
  "round-7/physics-protocol.md": "Do broader simulated dynamics transfer?",
  "round-7/scale-protocol.md": "How to test larger models on the GPU",
  "round-7/reproduce.md": "Reproduce Round 7",
  "round-6/README.md": "Round 6 · Findings and next steps",
  "round-6/control.md": "How the new controller performed",
  "round-6/checkpoints.md": "Comparing the two live files",
  "round-6/file-choice.md": "Picking one of six checkpoints",
  "round-6/file-results.md": "Testing the chosen file on new starts",
  "round-6/motion.md": "Learning the movement a command causes",
  "round-6/motion-results.md": "Command effect measurements",
  "round-6/wheel-balance.md": "How long the arm stayed upright",
  "round-6/motion-choice.md": "Which motion losses helped?",
  "round-6/motion-protocol.md": "Testing command effects on motion",
  "round-6/two-step.md": "Why predict a second step?",
  "round-6/budget.md": "More worlds or more training?",
  "round-6/capacity.md": "How much history and model capacity?",
  "round-6/train-penalty.md": "Changing how the model learns reward",
  "round-6/selection-protocol.md": "Choosing a model for the live viewer",
  "round-6/refinements.md": "Four studies of the shared model",
  "round-6/command-history.md": "How to explore the training worlds",
  "round-6/instability.md": "Learning from unstable worlds",
  "round-6/reward-window-protocol.md": "Testing separate reward and motion histories",
  "round-6/reward-window.md": "How much reward history to keep",
  "round-6/adaptive-protocol.md": "Estimating how long to remember",
  "round-6/adaptive-choice.md": "Selecting a reward history from prediction errors",
  "round-6/adaptive-results.md": "Adaptive memory on new starts",
  "round-6/history-protocol.md": "Testing feedback across training runs",
  "round-6/history-results.md": "Adaptive memory on 12 retrained models",
  "round-6/feedback-audit.md": "Does timing the feedback matter?",
  "round-6/replanning-protocol.md": "Testing one action followed by replanning",
  "round-6/replanning.md": "Do better actions stay better a second later?",
  "round-6/averaged-protocol.md": "Testing four possible futures",
  "round-6/averaged.md": "Can four possible futures teach us more than one?",
  "round-6/experience-protocol.md": "Which examples should the model learn from?",
  "round-6/experience-choice.md": "Testing nine changes to two-step training",
  "round-6/disturbance.md": "Learning to recover from repeated disturbances",
  "round-6/reward-shape.md": "Varying the reward scale during training",
  "round-6/second-action.md": "Changing the second training command",
  "round-6/pair-protocol.md": "Testing one command against zero",
  "round-6/pair-audit.md": "Which command is more useful a second later?",
  "round-6/branch-protocol.md": "How to test longer feedback during pretraining",
  "round-6/branch-choice.md": "Can the model learn useful first moves?",
  "round-6/wheel.md": "Balancing with a reaction wheel",
  "round-6/rover.md": "Why the rover gets stuck turning",
  "round-6/recordings.md": "Predicting a real motor from recordings",
  "round-6/averaging.md": "Averaging weights during training",
  "round-6/planning.md": "Should the model plan from the start?",
  "round-6/practice.md": "Training on the model’s own experience",
  "round-6/practice-results.md": "Practice measurements",
  "round-6/timing.md": "Testing faster decisions",
  "round-6/timing-results.md": "Control interval measurements",
  "round-6/control-results.md": "Command size measurements",
  "round-6/checkpoints-protocol.md": "Checking the two live files",
  "round-6/control-protocol.md": "Command size test design",
  "round-6/control-choice.md": "Selecting the command distribution",
  "round-6/tanks.md": "How the new water tanks work",
  "round-6/latency.md": "When commands arrive late",
  "round-6/latency-results.md": "Motor delay measurements",
  "round-6/latency-protocol.md": "Motor delay test design",
  "round-6/results.md": "All controller comparisons",
  "round-6/search.md": "Which methods did we try?",
  "round-6/choice.md": "Why this controller?",
  "round-6/protocol.md": "Test design and decision rules",
  "round-6/planning-protocol.md": "Planning test design",
  "round-6/practice-protocol.md": "Practice test design",
  "round-6/timing-protocol.md": "Control interval test design",
  "round-6/diverse-training.md": "Training with reached goals",
  "round-6/rank-training.md": "Learning from alternative commands",
  "round-6/context-learning.md": "Using the last eight rewards",
  "round-6/decision-horizon.md": "What does a short plan miss?",
  "round-6/delayed-effect.md": "Training on delayed consequences",
  "round-6/exploration-cost.md": "How much does exploration cost?",
  "round-6/soft-planning.md": "Averaging possible commands",
  "round-6/ensemble-planning.md": "Do three models do better?",
  "round-6/command-scale.md": "Learning a cost for large commands",
  "round-6/motion-calibration.md": "Calibrating predicted motion",
  "round-6/closed-loop-training.md": "Learning from chosen actions",
  "round-6/adaptation.md": "How many rounds of practice?",
  "round-6/command-interval.md": "Learning at different speeds",
  "round-6/delay-calibration.md": "Reward correction under delay",
  "round-6/proposal-sampling.md": "Choosing candidate command sizes",
  "round-6/latency-training.md": "Learning with hidden motor delays",
  "round-6/timed-cost.md": "Command cost at faster speeds",
  "round-6/symmetry.md": "Reversing sensor signs",
  "round-6/reproduce.md": "Reproduce Round 6",
  "README.md": "Round 5 · Research decisions and next steps",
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
export function availableNotes(data) {
  const available = new Set([...(data.loop?.notes ?? []), ...(data.proposals?.notes ?? []), ...(data.trust?.notes ?? [])]);
  return Object.fromEntries(
    entries(notes).filter(
      ([file]) => !(Object.hasOwn(loopNotes, file) || Object.hasOwn(trustNotes, file) || Object.hasOwn(proposalNotes, file)) || available.has(file),
    ),
  );
}

function designFor(file) {
  if (Object.hasOwn(loopNotes, file)) {
    const key = file.slice("round-12/".length, -3);
    const other = { scaling:"capacity", interactions:"interaction", consequences:"consequence", corrections:"correction", decisions:"effect", "coverage-transfer":"coverage" };
    const paired = "round-12/" + (other[key] ?? key) + "-design.md";
    return Object.hasOwn(loopNotes, paired) ? paired : "round-12/protocol.md";
  }
  if (Object.hasOwn(proposalNotes, file)) {
    for (const [prefix, design] of [
      ["cable", "cable"],
      ["selection", "selection"],
      ["budget", "budget"],
      ["timing", "budget"],
      ["horizon", "horizon"],
    ]) {
      if (file.startsWith("round-11/" + prefix)) return "round-11/" + design + "-plan.md";
    }
    return "round-11/protocol.md";
  }
  if (Object.hasOwn(trustNotes, file)) {
    if (file.includes("stress")) return "round-10/stress-design.md";
    if (file.includes("replication")) return "round-10/replication-plan.md";
    if (file.includes("diversity")) return "round-10/diversity-plan.md";
    return "round-10/protocol.md";
  }
  if (file.startsWith("round-9/")) {
    if (file.includes("deployment")) return "round-9/deployment-protocol.md";
    if (file.includes("swap")) return "round-9/swap-protocol.md";
    if (file.includes("saturation")) return "round-9/saturation-protocol.md";
    if (file.includes("calibration")) return "round-9/calibration-protocol.md";
    if (file.includes("replication")) return "round-9/replication-protocol.md";
    if (file.includes("selection")) return "round-9/selection-protocol.md";
    if (file.includes("sensor")) return "round-9/sensor-protocol.md";
    return "round-9/protocol.md";
  }
  if (file.startsWith("round-8/")) {
    if (file.includes("reuse")) return "round-8/reuse-protocol.md";
    if (file.includes("coverage")) return "round-8/coverage-protocol.md";
    if (file.includes("scoring")) return "round-8/scoring-protocol.md";
    if (file.includes("balance")) return "round-8/balance-protocol.md";
    if (file.includes("stages") || file.endsWith("generated.md")) return "round-8/stages-protocol.md";
    return "round-8/protocol.md";
  }
  if (file.startsWith("round-7/")) return "round-7/motion-protocol.md";
  return file.startsWith("round-6/") ? "round-6/protocol.md" : "protocol.md";
}

function notebook(data, f) {
  const list = availableNotes(data);
  const files = Object.keys(list);
  const file = valid(f.file, files, files[0]);
  const design = designFor(file);
  return `${section("Research notebook", "The experiments, design choices and failures behind the charts.")}
    <div class="toolbar">${select("file", "Open a note", list, file)}
      ${
        snapshot
          ? `<a class="arrow" href="data:text/markdown;charset=utf-8,${encodeURIComponent(snapshot.notes[file])}" download="${file.replaceAll("/", "-")}">Save Markdown</a>`
          : `<a class="arrow" href="/api/notes/${notePath(file)}" target="_blank" rel="noopener">Open source ↗</a>`
      }</div>
    <article class="panel prose" id="note" data-file="${file}" aria-live="polite"><p>Loading this note…</p></article>
    <div class="more-notes"><button type="button" class="button" id="top">Back to top</button>${Object.hasOwn(list, design) ? link("notes?file=" + design, "Experiment design") : ""}<a href="${researchLink("TREE.md")}">Research tree ↗</a>
      <a href="${researchLink("round-4/README.md")}">Earlier pilot ↗</a></div>`;
}
const renderers = {
  overview,
  model: modelPage,
  research: researchPage,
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
  const files = page === "notes" ? Object.keys(availableNotes(data)) : [];
  const note = valid(filters.file, files, files[0]);
  const round = page === "research" ? researchViews[studyGroup(data, filters.group)].round : null;
  const model = page === "model" && modelExample(filters, data);
  const loop = model === "loop" || round === 12 || (page === "notes" && Object.hasOwn(loopNotes, note));
  const proposals = round === 11 || (page === "notes" && Object.hasOwn(proposalNotes, note));
  const trust = round === 10 || (page === "notes" && Object.hasOwn(trustNotes, note));
  const rewards =
    (model === "alternatives" && rewardExample(data.research, filters)) ||
    round === 9 ||
    (page === "notes" && note.startsWith("round-9/"));
  const decisions =
    round === 8 ||
    ["phases", "alternatives"].includes(model) ||
    (page === "notes" && note.startsWith("round-8/"));
  const research =
    page === "research" ||
    (page === "overview" && overviewSet(data, filters) === "gpu") ||
    (page === "notes" && note.startsWith("round-7/"));
  const latest =
    (page === "overview" && Object.hasOwn(experiments, overviewSet(data, filters))) ||
    model === "planning" ||
    (page === "notes" && note.startsWith("round-6/"));
  return `<div class="eyebrow"><span>Round ${loop ? 12 : proposals ? 11 : trust ? 10 : rewards ? 9 : decisions ? 8 : research ? 7 : latest ? 6 : 5}</span><span class="slash">/</span><span>${pages[page]}</span><span class="scope">${scope}</span></div>${renderers[page](data, filters)}`;
}

export function noteHref(href, file = "README.md") {
  // Allow same-folder notebook pages, other project research notes and source links.
  if (!href || (href.startsWith("#") && !/^#[\p{L}\d_-]+$/u.test(href)) || /[\u0000-\u0020\\]/.test(href)) return "";
  let url;
  try {
    url = new URL(href, "https://lab.invalid/research/" + notePath(file));
  } catch {
    return "";
  }
  if (url.origin === "http://127.0.0.1:8770" && url.pathname === "/dashboard.html") return url.hash || "#overview";
  if (!snapshot && url.origin === "http://127.0.0.1:8770" && url.pathname === "/live.html")
    return "live.html" + url.search;
  if (/^https?:\/\//i.test(href)) return url.href;
  if (url.origin !== "https://lab.invalid") return "";
  const parts = url.pathname.split("/");
  const key = parts[2] === "round-5" ? parts[3] : parts[2] + "/" + parts[3];
  if (parts[1] === "research" && parts.length === 4 && Object.hasOwn(notes, key)) {
    const section = url.hash.slice(1);
    return `#notes?file=${key}${section ? "&section=" + encodeURIComponent(section) : ""}`;
  }
  if (parts[1] === "research" && url.pathname.endsWith(".md")) return researchLink(parts.slice(2).join("/"));
  const kind = url.pathname.endsWith("/data") || url.pathname.endsWith("/") ? "tree" : "blob";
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
      const response = await fetch(`/api/notes/${notePath(file)}`);
      if (!response.ok) throw new Error("Missing file");
      source = await response.text();
    }
    node.innerHTML = markdown(source);
    for (const a of node.querySelectorAll("a[href]")) {
      const href = noteHref(a.getAttribute("href"), file);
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
  if (page === "research") {
    const group = studyGroup(data, f.group);
    if (group === "loop") return data.loop;
    if (group === "proposals") return data.proposals;
    return group === "trust" ? data.trust : { bodies: data.research.bodies, ...data.research.groups[group] };
  }
  if (page === "experiments") return Object.hasOwn(data.studies, f.study) ? data.studies[f.study] : data.studies;
  if (page === "model" && modelExample(f, data) === "loop") return data.loop.decision;
  if (page === "model" && modelExample(f, data) === "planning") return data.planning_decision;
  if (page === "model" && f.memory === "phases")
    return downloadData(data, "#research?group=" + (f.pool === "new" ? "reuseConfirm" : "stagesConfirm"));
  if (page === "model" && f.memory === "alternatives") return rewardExample(data.research, f) || data.research.example;
  if (page === "model" && f.memory === "centered") return data.centered_decision;
  if (page === "model" && f.memory === "rover") return data.rover;
  if (page === "model")
    return f.memory === "life" ? data.timeline : f.memory === "learned" ? data.wire_decision : data.decision;
  if (page === "overview") {
    const group = overviewSet(data, f);
    if (Object.hasOwn(experiments, group)) return data[group];
  }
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
    if (key === "set") {
      params.delete("body");
      params.delete("against");
      params.delete("delay");
    }
    if (key === "set" || key === "delay" || key === "lag") params.delete("onset");
    if (key === "delay" && !["files", "adaptive", "gpu"].includes(filters.set)) params.delete("against");
    if (key === "lag") {
      params.delete("delay");
      if (value !== "ordinary") params.set("delay", value === "delayed" ? "40" : "60");
      if (value === "change") params.set("onset", "10");
      if (value !== "ordinary" && !data[overviewSet(data, filters)].comparisons[filters.against]?.[value])
        params.delete("against");
    }
    if (
      page === "overview" &&
      !filters.set &&
      (key === "body" || key === "against" || key === "delay" || key === "lag")
    )
      params.set("set", overviewSet(data, filters));
    if (key === "memory") {
      params.delete("packet");
      params.delete("motor");
      params.delete("rank");
      params.delete("state");
      params.delete("visit");
      params.delete("step");
    }
    if (key === "visit") params.delete("step");
    if (page === "model" && ["memory", "timing", "observer", "round", "moment"].includes(key)) params.delete("command");
    if (page === "model" && key === "round") {
      params.delete("observer");
      params.delete("moment");
    }
    if (key === "memory" || key === "visit") params.delete("frame");
    if (key === "memory") params.delete("updates");
    if (key === "study") {
      params.delete("panel");
      params.delete("topic");
    }
    if (key === "panel" || key === "study") params.delete("variant");
    if (key === "group") {
      params.delete("first");
      params.delete("ref");
      params.delete("topic");
      if (["trust","proposals","loop"].includes(value)) params.delete("timing");
    }
    if (key === "swap") {
      params.set("first", value);
      params.set("ref", source.dataset.previous);
    }
    if (key === "file") params.delete("section");
    if (key !== "lag" && key !== "swap") params.set(key, value);
    const next = `#${page}?${params}`;
    if (next === location.hash) return;
    focusSelector =
      key === "swap"
        ? "#swap"
        : source.matches("[data-jump]")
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
    const liveShortcut = rail.querySelector(".resources a.live");
    if (liveShortcut) liveShortcut.href = content.querySelector("a.watch-now")?.getAttribute("href") || "live.html";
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
  function inspectPacket(control) {
    const packet = moveWire(data.loop.decision, control, { num, table, footnote });
    const params = new URLSearchParams(parseRoute(location.hash).filters);
    params.set("packet", String(packet));
    try {
      window.history.replaceState(null, "", "#model?" + params);
    } catch {
      // Some local file viewers prevent replacing the address of an offline page.
    }
  }
  content.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    if (button.dataset.wire) {
      const control = document.getElementById("wire-clock");
      control.value = button.dataset.wire;
      inspectPacket(control);
    } else if (button.dataset.jump) {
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
    if (e.target.id === "wire-clock") return inspectPacket(e.target);
    if (e.target.id === "loop-clock") return moveLoopMarker(e.target);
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
