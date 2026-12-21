import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

import * as T from "../../dashboard/static/vendor/three.bundle.min.js";
import { distance, position, target } from "../watch/static/live-core.js";
import { FlatView } from "../watch/static/live-flat.js";
import { illustration } from "../watch/static/study-figure.js";
import { bodies, icon, labBodies } from "../watch/static/study-ui.js";

// Match the lab server's /vendor mount without a browser, a server or WebGL.
const mounts = registerHooks({
  resolve(specifier, context, next) {
    if (specifier === "./vendor/three.bundle.min.js") {
      return {
        shortCircuit: true,
        url: new URL("../../dashboard/static/vendor/three.bundle.min.js", import.meta.url).href,
      };
    }
    return next(specifier, context);
  },
});
const { Stage } = await import("../watch/static/live-3d.js");
mounts.deregister();

// Same wire format as Crane.view(). Sweep the entire possible swing for framing.
const pose = (x = 0, angle = 0, length = 1.02) => ({
  pivot: [x, 0, 1.35],
  load: [x + length * Math.sin(angle), 0, 1.35 - length * Math.cos(angle)],
  target: [-0.52, 0, 1.35 - length],
  limit: 1.05,
  length,
  angle,
});
const scene = (p, q) => ({ name: "crane", scene: p, other: q });
const close = (actual, expected, tolerance = 1e-10) => {
  assert.equal(actual.length, expected.length);
  actual.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < tolerance, `${v} != ${expected[i]}`));
};

function canvas() {
  const calls = [];
  const ctx = new Proxy(
    { createRadialGradient: () => ({ addColorStop() {} }) },
    {
      get: (obj, key) => obj[key] ?? ((...args) => calls.push([key, ...args])),
    },
  );
  const attrs = new Map();
  return {
    attrs,
    calls,
    clientWidth: 700,
    clientHeight: 450,
    setAttribute: (key, value) => attrs.set(key, value),
    removeAttribute: (key) => attrs.delete(key),
    getContext: () => ctx,
  };
}

function stageFor(t, p, q) {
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
  stage.setup(scene(p, q));
  return stage;
}

test("distance uses both load coordinates, including when directly above the goal", () => {
  for (const length of [0.58, 1.02]) {
    const p = pose(-0.52, Math.PI, length);
    close(position("crane", p), p.load);
    close(target("crane", p), p.target);
    close([distance("crane", p)], [2 * length]);
    close([distance("crane", pose(-0.52, 0, length))], [0]);
    close([distance("crane", pose(0, Math.PI / 2, length))], [Math.hypot(0.52 + length, length)]);
  }
});

test("one rail carries two independent trolleys with rods between the recorded endpoints", (t) => {
  const stage = stageFor(t, pose(), pose());
  const model = stage.world.getObjectByName("crane"),
    reference = stage.other.getObjectByName("crane-comparison");
  assert.ok(model.getObjectByName("gantry"));
  assert.equal(reference.getObjectByName("gantry"), undefined);
  const check = (root, p) => {
    close(root.getObjectByName("trolley").getWorldPosition(new T.Vector3()).toArray(), p.pivot);
    close(root.getObjectByName("load").getWorldPosition(new T.Vector3()).toArray(), p.load);
    const rod = root.getObjectByName("rod");
    close(rod.localToWorld(new T.Vector3(0, 0, -0.5)).toArray(), p.pivot);
    close(rod.localToWorld(new T.Vector3(0, 0, 0.5)).toArray(), p.load);
  };
  for (const angle of [0, -0.5, Math.PI / 2, Math.PI, -Math.PI / 2]) {
    const p = pose(1.05, angle),
      q = pose(-0.98, -angle);
    // Rounding separately reported angles must never change a measured endpoint.
    stage.setPose({ ...p, angle: Math.round(angle) }, q);
    stage.render();
    check(model, p);
    check(reference, q);
  }
  stage.cameraView("follow");
  const p = pose(-0.37, 0.4);
  stage.setPose(p, pose());
  stage.render();
  close(stage.controls.target.toArray(), p.load);
});

test("goal, distance line, trails and descriptions track the correct run through rewind and hide", (t) => {
  const p = pose(0.51, 0.3, 0.58),
    q = pose(-0.38, -0.6, 0.58);
  const stage = stageFor(t, p, q);
  let tether, marker;
  stage.world.traverse((node) => {
    if (node.material?.isLineDashedMaterial) tether = node;
    if (node.geometry?.type === "TorusGeometry" && node.geometry.parameters.radius === stage.cfg.marker) marker = node;
  });
  const a = pose(0.1, 0.2, 0.58),
    b = pose(-0.45, -0.7, 0.58);
  stage.setPose(a, b);
  stage.render();
  const vertex = (obj, i) => obj.localToWorld(new T.Vector3().fromBufferAttribute(obj.geometry.attributes.position, i));
  close(marker.getWorldPosition(new T.Vector3()).toArray(), a.target);
  close(marker.localToWorld(new T.Vector3(0, 0, 1)).toArray(), [a.target[0], -1, a.target[2]]);
  close(vertex(tether, 0).toArray(), a.load, 1e-6);
  close(vertex(tether, 1).toArray(), a.target, 1e-6);
  close([tether.geometry.attributes.lineDistance.getX(1)], [distance("crane", a)], 1e-6);
  assert.equal(stage.otherTarget.visible, false);
  for (const [trail, before, after] of [
    [stage.trace.obj, p, a],
    [stage.ghostTrace.obj, q, b],
  ]) {
    const { start, count } = trail.geometry.drawRange;
    assert.equal(count, 2);
    close(vertex(trail, start).toArray(), before.load, 1e-6);
    close(vertex(trail, start + 1).toArray(), after.load, 1e-6);
  }
  assert.match(stage.canvas.attrs.get("aria-description"), /Model trolley.*Comparison trolley/);
  stage.rewind([{ model: { poses: [a] }, reference: { poses: [b] } }]);
  assert.equal(stage.trace.obj.geometry.drawRange.count, 1);
  stage.display(false, false);
  stage.render();
  assert.equal(stage.other.visible, false);
  assert.equal(stage.trace.obj.visible, false);
  assert.doesNotMatch(stage.canvas.attrs.get("aria-description"), /Comparison/);
});

test("Auto holds the camera steady with both full swing envelopes visible, even in portrait", (t) => {
  const stage = stageFor(t, pose(0, 0, 0.58), pose());
  for (const aspect of [0.45, 1, 1.8, 2.4]) {
    stage.camera.aspect = aspect;
    stage.camera.updateProjectionMatrix();
    stage.cameraView("auto");
    const eye = stage.camera.position.clone();
    const visible = (point) => {
      const ndc = new T.Vector3(...point).project(stage.camera).toArray();
      assert.ok(
        ndc.every((v) => Math.abs(v) < 1),
        `${point} projects to ${ndc} at aspect ${aspect}`,
      );
    };
    for (const sign of [-1, 1]) {
      visible([sign * 1.36, 0.47, 0]);
      visible([sign * 1.36, 0.21, 1.535]);
      for (let k = 0; k < 24; k++) {
        const angle = (k * Math.PI) / 12;
        const p = pose(-sign * 1.05, -angle, 0.58),
          q = pose(sign * 1.05, angle);
        stage.setPose(p, q);
        stage.render();
        close(stage.camera.position.toArray(), eye.toArray());
        close(stage.otherTarget.position.toArray(), q.target);
        assert.equal(stage.otherTarget.visible, true);
        for (const {
          load: [x, , z],
        } of [p, q]) {
          for (const dx of [-0.09, 0.09]) for (const dz of [-0.09, 0.09]) visible([x + dx, 0, z + dz]);
        }
      }
    }
  }
});

test("flat view preserves measured x and z, comparison visibility, and accessible text", (t) => {
  globalThis.window = { devicePixelRatio: 2 };
  t.after(() => delete globalThis.window);
  const c = canvas();
  const view = Object.assign(Object.create(FlatView.prototype), { canvas: c, ctx: c.getContext("2d") });
  const p = pose(1.05, Math.PI / 2),
    q = pose(-1.05, -Math.PI / 2);
  view.setup(scene(p, q));
  view.display(true, true);
  view.render();
  const arcs = (r) => c.calls.filter(([k, , , radius]) => k === "arc" && radius === r).map((a) => a.slice(1, 3));
  const xz = ([x, , z]) => [x, z];
  assert.deepEqual(arcs(0.068), [xz(q.load), xz(p.load)]);
  assert.deepEqual(arcs(0.051), [xz(q.pivot), xz(p.pivot)]);
  assert.deepEqual(arcs(0.106), [xz(p.target)]);
  assert.match(c.attrs.get("aria-description"), /load at \(2.07, 1.35\), swing 90°.*Comparison trolley/);
  for (const [k, ...args] of c.calls) assert.ok(args.flat().every(Number.isFinite), k);
  c.calls.length = 0;
  view.display(false, true);
  view.render();
  assert.deepEqual(arcs(0.068), [xz(p.load)]);
  assert.doesNotMatch(c.attrs.get("aria-description"), /Comparison/);
  const tracker = { puck: [0, 0], target: [0, 1] };
  view.setup({ name: "tracker", scene: tracker, other: tracker });
  assert.equal(c.attrs.has("aria-description"), false);
});

test("the crane has a study illustration and icon outside the original lab cohort", () => {
  assert.match(illustration("crane"), /class="target"/);
  assert.notEqual(icon("crane"), icon("control"));
  assert.equal(bodies.crane, "Overhead crane");
  assert.equal(labBodies.includes("crane"), false);
});
