import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { test } from "node:test";

import * as T from "../../dashboard/static/vendor/three.bundle.min.js";
import {
  bodyOptions,
  distance,
  hiddenDescription,
  referenceOptions,
  researchDemo,
  researchTrials,
  specification,
} from "../watch/static/live-core.js";
import { FlatView } from "../watch/static/live-flat.js";

// Use the server's Three bundle without a browser or graphics context.
const mounts = registerHooks({
  resolve(specifier, context, next) {
    if (specifier === "./vendor/three.bundle.min.js")
      return {
        shortCircuit: true,
        url: new URL("../../dashboard/static/vendor/three.bundle.min.js", import.meta.url).href,
      };
    return next(specifier, context);
  },
});
const { Stage } = await import("../watch/static/live-3d.js");
mounts.deregister();

test("the hidden-goal links preserve the requested pair and drop unsupported timing controls", () => {
  const model = {
    research: true,
    label: "Changing",
    timing: true,
    latency: true,
    bodies: ["arm"],
    hiddenBodies: ["hidden-slide", "hidden-lattice", "hidden-contact", "hidden-rotors"],
    frozen: ["r12-visible", "candidate"],
    hiddenReferences: ["r12-visible", "r12-fixed", "r10-rank", "r12-mixed", "r12-long", "previous"],
  };
  const menu = {
    models: {
      "r12-changing": model,
      "r12-changes-long": { ...model, hiddenReferences: ["r12-changes-short", ...model.hiddenReferences] },
      "r12-action-long": { ...model, hiddenReferences: ["r12-changes-long", ...model.hiddenReferences] },
      "r12-preserve": { ...model, label: "Preserve", hiddenReferences: ["r12-extended", ...model.hiddenReferences] },
      "r12-flight-long": { ...model, label: "Flight practice", hiddenReferences: ["r12-extended", ...model.hiddenReferences] },
      "r12-focus": { ...model, label: "Focus", hiddenReferences: ["r12-lag", ...model.hiddenReferences] },
      "r12-long-mixed": { ...model, label: "Longer + mixed" },
      "r12-long-changing": {
        ...model,
        label: "Longer + frequent",
        hiddenReferences: ["r12-long-mixed", ...model.hiddenReferences],
      },
    },
  };
  const guide = readFileSync(new URL("../../research/round-12/live.md", import.meta.url), "utf8");
  const queries = [...guide.matchAll(/live\.html\?(body=hidden-[^)]*)\)/g)];
  assert.equal(queries.length, 15);
  const expectedSeeds = {
    "r12-changes-long": [575000],
    "r12-action-long": [575000],
    "r12-preserve": [1380000],
    "r12-flight-long": [1280000],
    "r12-focus": [1300000],
    "r12-changing": [460000],
    "r12-long-mixed": [1090000],
    "r12-long-changing": [1120000, 1120005],
  };
  for (const [, query] of queries) {
    const params = new URLSearchParams(query);
    params.set("delay", "60");
    params.set("onset", "10");
    const trial = specification(menu, params);
    assert.ok(expectedSeeds[params.get("model")].includes(Number(params.get("seed"))));
    assert.deepEqual(trial, {
      model: params.get("model"),
      reference: params.get("reference"),
      body: params.get("body"),
      method: "frozen",
      seed: Number(params.get("seed")),
    });
    const selected = menu.models[trial.model];
    assert.ok(bodyOptions(selected).includes(trial.body));
    assert.ok(referenceOptions(selected, trial.body, trial.method).includes(trial.reference));
    assert.match(researchDemo(menu, trial).href, /topic=goals/);
  }
  const from = (values) => specification(menu, new URLSearchParams(values));
  assert.equal(from({ body: "arm", reference: "previous", delay: 40 }).delay, 40);
  assert.equal(from({ body: "arm", reference: "previous" }).reference, "r12-visible");
  assert.equal(from({ body: "hidden-lattice", reference: "candidate" }).reference, "r12-visible");
  const html = readFileSync(new URL("../watch/static/live.html", import.meta.url), "utf8");
  for (const key of [
    "hiddenGoal",
    "oldFeedback",
    "longFeedback",
    "frequentFeedback",
    "flightTray",
    "flightGoal",
    ...Object.keys(researchTrials).filter((key) => key.startsWith("r12-")),
  ])
    assert.ok(html.includes('option value="' + key + '"'), key);
});

function canvas() {
  const attrs = new Map(),
    calls = [];
  const context = new Proxy(
    { createRadialGradient: () => ({ addColorStop() {} }) },
    { get: (obj, key) => obj[key] ?? ((...args) => calls.push([key, ...args])) },
  );
  return {
    attrs,
    calls,
    clientWidth: 360,
    clientHeight: 420,
    setAttribute: (key, value) => attrs.set(key, value),
    removeAttribute: (key) => attrs.delete(key),
    getContext: () => context,
  };
}

const initial = {
  name: "hidden-lattice",
  scene: {
    puck: [0.2, 0.1],
    passive: [
      [0.35, -0.5],
      [0.2, 0.65],
    ],
    springs: [
      [0, 1],
      [1, 2],
    ],
    target: [0.1, 0.25],
  },
  other: {
    puck: [0.2, 0.1],
    passive: [
      [0.35, -0.5],
      [0.2, 0.65],
    ],
    target: [0.1, 0.25],
  },
};
const p = {
  puck: [-0.5, 0.25],
  passive: [
    [0.35, -0.8],
    [0.5, 0.2],
  ],
  target: [-0.8, -0.65],
};
const q = {
  puck: [0.18, 0.28],
  passive: [
    [0.25, 0.48],
    [0.2, 0.55],
  ],
  target: p.target,
};

test("actual 3D geometry follows the simulator while the camera stays still across the target jump", (t) => {
  globalThis.document = { createElement: canvas };
  t.after(() => delete globalThis.document);
  const camera = new T.PerspectiveCamera(39, 1, 0.01, 150);
  camera.up.set(0, 0, 1);
  const stage = Object.assign(Object.create(Stage.prototype), {
    camera,
    canvas: canvas(),
    world: new T.Scene(),
    controls: {
      target: new T.Vector3(),
      reset() {},
      update() {
        camera.lookAt(this.target);
        camera.updateMatrixWorld();
      },
    },
    renderer: {
      render(world) {
        world.updateMatrixWorld();
      },
    },
  });
  stage.setup(initial);
  for (const aspect of [0.45, 1, 1.8]) {
    camera.aspect = aspect;
    camera.updateProjectionMatrix();
    stage.setPose(initial.scene, initial.other);
    stage.cameraView("auto");
    const eye = camera.position.clone();
    stage.setPose(p, q);
    stage.render();
    assert.deepEqual(camera.position.toArray(), eye.toArray());
    for (const x of [-1.6, 1.6])
      for (const y of [-1.6, 1.6]) {
        const corner = new T.Vector3(x, y, 0.15).project(camera);
        assert.ok(Math.max(Math.abs(corner.x), Math.abs(corner.y)) < 1);
      }
  }
  const rods = [];
  let tether;
  stage.world.traverse((node) => {
    if (node.material?.isLineDashedMaterial) tether = node;
    if (node.geometry?.parameters?.radiusTop === 0.012 && !node.material.transparent) rods.push(node);
  });
  assert.equal(rods.length, 2);
  assert.ok(Math.abs(rods[0].scale.z - Math.hypot(0.85, 1.05)) < 1e-10);
  const points = tether.geometry.attributes.position;
  for (const [i, pair] of [p.puck, p.target].entries()) {
    assert.ok(Math.abs(points.getX(i) - pair[0]) < 1e-6);
    assert.ok(Math.abs(points.getY(i) - pair[1]) < 1e-6);
  }
  assert.equal(stage.canvas.attrs.get("aria-description"), hiddenDescription(p, q));
  assert.equal(distance(initial.name, p), Math.hypot(p.puck[0] - p.target[0], p.puck[1] - p.target[1]));
});

test("the flat fallback draws both bodies, their passive masses and the hidden goal", (t) => {
  globalThis.window = { devicePixelRatio: 1 };
  globalThis.ResizeObserver = class {
    observe() {}
  };
  t.after(() => {
    delete globalThis.window;
    delete globalThis.ResizeObserver;
  });
  const surface = canvas();
  const view = new FlatView(surface);
  view.setup(initial);
  view.display(true, true);
  view.setPose(p, q);
  view.render();
  for (const [x, y] of [p.puck, q.puck, ...p.passive, ...q.passive, p.target])
    assert.ok(surface.calls.some(([op, a, b]) => op === "arc" && a === x && b === y));
  assert.equal(surface.attrs.get("aria-description"), hiddenDescription(p, q));
  view.display(false, false);
  view.render();
  assert.doesNotMatch(surface.attrs.get("aria-description"), /Comparison/);
});
