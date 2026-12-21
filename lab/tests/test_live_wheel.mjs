import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

import * as T from "../../dashboard/static/vendor/three.bundle.min.js";
import { distance, position, target, wheelDescription } from "../watch/static/live-core.js";
import { FlatView } from "../watch/static/live-flat.js";
import { illustration } from "../watch/static/study-figure.js";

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

// Synthetic Wheel.view() records. Set speeds independently of phase so any
// integration by the renderer instead of using the recorded tick is visible.
function pose(angle, rotation, length = 0.52, radius = 0.135) {
  return Object.freeze({
    pivot: Object.freeze([0, 0, 0.8]),
    hub: Object.freeze([length * Math.sin(angle), 0, 0.8 + length * Math.cos(angle)]),
    target: Object.freeze([0, 0, 0.8 + length]),
    length,
    radius,
    angle,
    velocity: 0.82,
    wheelSpeed: -7.5,
    rotation,
  });
}
const pair = (p, q) => ({ name: "wheel", scene: p, other: q });
const initial = pair(pose(0, 0), pose(-Math.PI / 2, 1.6));
const xyz = (node) => node.getWorldPosition(new T.Vector3()).toArray();
const xz = ([x, , z]) => [x, z];
function near(actual, expected) {
  assert.equal(actual.length, expected.length);
  actual.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < 1e-6, `${actual} != ${expected}`));
}
function index(p) {
  const phase = p.angle + p.rotation;
  return [p.hub[0] + 0.68 * p.radius * Math.sin(phase), 0, p.hub[2] + 0.68 * p.radius * Math.cos(phase)];
}

function canvas() {
  const calls = [],
    attrs = new Map();
  const ctx = new Proxy(
    { createRadialGradient: () => ({ addColorStop() {} }) },
    {
      get: (obj, k) => obj[k] ?? ((...args) => calls.push([k, ...args])),
    },
  );
  return {
    attrs,
    calls,
    clientWidth: 700,
    clientHeight: 450,
    setAttribute: (k, v) => attrs.set(k, v),
    removeAttribute: (k) => attrs.delete(k),
    getContext: () => ctx,
  };
}

function stageFor(t, scene = initial) {
  globalThis.document = { createElement: canvas };
  t.after(() => delete globalThis.document);
  const camera = new T.PerspectiveCamera(39, 1, 0.01, 150);
  camera.up.set(0, 0, 1);
  const stage = Object.assign(Object.create(Stage.prototype), {
    camera,
    canvas: canvas(),
    world: new T.Scene(),
    controls: new T.OrbitControls(camera, null),
    renderer: {
      render(world, eye) {
        world.updateMatrixWorld();
        eye.updateMatrixWorld();
      },
    },
  });
  stage.controls.maxPolarAngle = Math.PI / 2 - 0.044;
  stage.setup(scene);
  return stage;
}

test("the arm reaches the measured hub and a single index tracks absolute phase for each rotor", (t) => {
  const stage = stageFor(t);
  const actual = stage.world.getObjectByName("wheel"),
    comparison = stage.other.getObjectByName("wheel-comparison");
  assert.ok(actual.getObjectByName("pedestal"));
  assert.equal(comparison.getObjectByName("pedestal"), undefined);
  const check = (root, p) => {
    const arm = root.getObjectByName("arm"),
      hub = root.getObjectByName("hub");
    near(xyz(arm), p.pivot);
    near(arm.localToWorld(new T.Vector3(0, 0, 1)).toArray(), p.hub);
    near(xyz(hub), p.hub);
    near(xyz(hub.getObjectByName("phase")), index(p));
    near(position("wheel", p), p.hub);
    near(target("wheel", p), p.target);
  };
  for (const [a, b] of [
    [0, 0],
    [Math.PI / 2, -Math.PI / 2],
    [-0.23, 1.34],
    [Math.PI, 0.4],
    [2 * Math.PI + 0.1, -392.4],
    [0, 0],
  ]) {
    const p = pose(a, b),
      q = pose(-a, -b + 0.7);
    stage.setPose(p, q);
    stage.render();
    check(actual, p);
    check(comparison, q);
    near(xyz(stage.world.getObjectByName("upright")), p.target);
    near([distance("wheel", p)], [(Math.acos(Math.cos(a)) * 180) / Math.PI]);
    assert.equal(stage.canvas.attrs.get("aria-description"), wheelDescription(p, q));
  }
  // The actual endpoint takes precedence over reconstruction from a rounded angle.
  const rounded = { ...pose(0.347, 0.19), angle: 0.35 };
  stage.setPose(rounded, initial.other);
  stage.render();
  check(actual, rounded);
});

test("upright guide, hub histories, comparison toggle and follow mode stay on measured ticks", (t) => {
  const stage = stageFor(t);
  const p = pose(-1.11, 18.3),
    q = pose(2.94, -42);
  stage.setPose(p, q);
  stage.cameraView("follow");
  stage.render();
  near(stage.controls.target.toArray(), p.hub);
  let guide;
  stage.world.traverse((node) => {
    if (node.material?.isLineDashedMaterial) guide = node;
  });
  const vertex = (obj, i) => new T.Vector3().fromBufferAttribute(obj.geometry.attributes.position, i).toArray();
  near(vertex(guide, 0), p.pivot);
  near(vertex(guide, 1), p.target);
  for (const [trace, before, after] of [
    [stage.trace.obj, initial.scene, p],
    [stage.ghostTrace.obj, initial.other, q],
  ]) {
    const { start, count } = trace.geometry.drawRange;
    assert.equal(count, 2);
    near(vertex(trace, start), before.hub);
    near(vertex(trace, start + 1), after.hub);
  }
  stage.rewind([{ model: { poses: [p] }, reference: { poses: [q] } }]);
  assert.equal(stage.trace.obj.geometry.drawRange.count, 1);
  stage.display(false, false);
  stage.render();
  assert.equal(stage.other.visible, false);
  assert.equal(stage.trace.obj.visible, false);
  assert.equal(stage.canvas.attrs.get("aria-description"), wheelDescription(p, false));
  stage.display(true, true);
  stage.setPose(q, p);
  stage.render();
  near(stage.controls.target.toArray(), q.hub);
  assert.equal(stage.other.visible, true);
  assert.equal(stage.trace.obj.visible, true);
  const tracker = { puck: [0, 0], target: [0.3, -0.2] };
  stage.setup({ name: "tracker", scene: tracker, other: tracker });
  assert.equal(stage.canvas.attrs.has("aria-description"), false);
  assert.equal(stage.world.getObjectByName("wheel"), undefined);
});

test("auto, wide and side views keep the pedestal, upright halo and both swing envelopes visible", (t) => {
  const stage = stageFor(t);
  for (const length of [0.36, 0.52])
    for (const radius of [0.095, 0.135]) {
      const f = (a) => pose(a, 2.37, length, radius);
      stage.setup(pair(f(0), f(Math.PI)));
      for (const aspect of [0.42, 1, 1.8, 2.4]) {
        stage.camera.aspect = aspect;
        stage.camera.updateProjectionMatrix();
        stage.cameraView("auto");
        const autoDistance = stage.camera.position.distanceTo(stage.controls.target);
        for (const mode of ["auto", "orbit", "side"]) {
          stage.cameraView(mode);
          if (mode === "orbit") assert.ok(stage.camera.position.distanceTo(stage.controls.target) > autoDistance);
          const eye = stage.camera.position.toArray();
          const visible = (pt) => {
            const ndc = new T.Vector3(...pt).project(stage.camera).toArray();
            assert.ok(
              ndc.every((v) => Math.abs(v) < 1),
              `${pt} projects to ${ndc} at aspect ${aspect}`,
            );
          };
          for (let j = 0; j < 24; j++) {
            const a = (j * Math.PI) / 12;
            const p = f(a),
              q = f(-a);
            stage.setPose(p, q);
            stage.render();
            near(stage.camera.position.toArray(), eye);
            for (const [x, , z] of [p.hub, q.hub])
              for (const dx of [-radius, radius])
                for (const dz of [-radius, radius]) {
                  visible([x + dx, -0.03, z + dz]);
                }
            visible([0, 0, p.target[2] + radius * 1.65]);
            for (const x of [-0.275, 0.275]) for (const y of [-0.045, 0.335]) visible([x, y, 0]);
          }
        }
      }
    }
});

test("flat view projects both phase marks in XZ, clears the comparison and labels upright", (t) => {
  globalThis.window = { devicePixelRatio: 2 };
  t.after(() => delete globalThis.window);
  const c = canvas(),
    view = Object.assign(Object.create(FlatView.prototype), { canvas: c, ctx: c.getContext("2d") });
  const p = pose(Math.PI / 2, -Math.PI / 2),
    q = pose(-Math.PI / 2, Math.PI);
  view.setup(pair(p, q));
  view.display(true, true);
  view.render();
  const arcs = (r) => c.calls.filter(([k, , , radius]) => k === "arc" && radius === r).map((row) => row.slice(1, 3));
  near(arcs(1.14 * p.radius)[0], xz(p.target));
  const indices = arcs(0.115 * p.radius);
  assert.equal(indices.length, 2);
  near(indices[0], xz(index(p)));
  near(indices[1], xz(index(q)));
  for (const [k, ...args] of c.calls) assert.ok(args.flat().every(Number.isFinite), k);
  assert.equal(c.attrs.get("aria-description"), wheelDescription(p, q));
  c.calls.length = 0;
  view.display(false, true);
  view.rewind([{ model: { poses: [q] }, reference: { poses: [p] } }]);
  view.render();
  assert.equal(arcs(0.115 * p.radius).length, 1);
  near(arcs(0.115 * p.radius)[0], xz(index(q)));
  assert.equal(c.attrs.get("aria-description"), wheelDescription(q, false));
  assert.match(illustration("wheel"), /class="target"/);
});
