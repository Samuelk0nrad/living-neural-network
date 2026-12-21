import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

import * as T from "../../dashboard/static/vendor/three.bundle.min.js";
import { distance, position, target, trayHeight, trayPoint } from "../watch/static/live-core.js";
import { FlatView } from "../watch/static/live-flat.js";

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

const pose = (angles = [0, 0], ball = [0.23, -0.46]) => ({
  edge: 0.95,
  radius: 0.06,
  ball,
  angles,
  target: [-0.38, 0.42],
});
const scene = (p, q) => ({ name: "tray", scene: p, other: q });
const close = (actual, expected, tolerance = 1e-10) => {
  assert.equal(actual.length, expected.length);
  actual.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < tolerance, `${v} != ${expected[i]}`));
};

test("tray coordinates use local roll then pitch, with one ball radius along the normal", () => {
  for (const angles of [
    [0, 0],
    [0.3, 0],
    [0, -0.3],
    [0.32, -0.27],
    [-0.36, 0.36],
  ]) {
    const p = pose(angles);
    const rotate = (xy, z) => {
      const v = new T.Vector3(...xy, z);
      v.applyAxisAngle(new T.Vector3(1, 0, 0), angles[1]);
      v.applyAxisAngle(new T.Vector3(0, 1, 0), angles[0]);
      v.z += trayHeight(p.edge);
      return v.toArray();
    };
    close(position("tray", p), rotate(p.ball, p.radius));
    close(target("tray", p), rotate(p.target, p.radius));
    close(trayPoint(p, p.ball), rotate(p.ball, 0));
    close([distance("tray", p)], [Math.hypot(p.ball[0] - p.target[0], p.ball[1] - p.target[1])]);
    close([distance("tray", { ...p, ball: p.target })], [0]);
  }
  const p = pose([0.3, 0.2]);
  assert.ok(trayPoint(p, [1, 0])[2] < trayHeight(p.edge));
  assert.ok(trayPoint(p, [0, 1])[2] > trayHeight(p.edge));
});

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

test("the two moving decks, trail and beacon stay attached to their own recorded poses", (t) => {
  const p = pose([0.27, -0.29]);
  const q = pose([-0.15, 0.23], [-0.6, 0.22]);
  const stage = stageFor(t, p, q);
  const spheres = [];
  let tether;
  stage.world.traverse((node) => {
    if (node.geometry?.type === "SphereGeometry" && node.geometry.parameters.radius === p.radius) spheres.push(node);
    if (node.material?.isLineDashedMaterial) tether = node;
  });
  assert.equal(spheres.length, 2);
  const model = spheres.find((s) => !s.material.transparent);
  const reference = spheres.find((s) => s.material.transparent);
  assert.equal(reference.material.depthTest, false);
  const moved = pose([-0.22, 0.19], [-0.08, 0.34]);
  stage.setPose(moved, q);
  stage.render();
  close(model.getWorldPosition(new T.Vector3()).toArray(), position("tray", moved));
  close(reference.getWorldPosition(new T.Vector3()).toArray(), position("tray", q));
  const vertex = (obj, i) => obj.localToWorld(new T.Vector3().fromBufferAttribute(obj.geometry.attributes.position, i));
  close(vertex(tether, 1).toArray(), trayPoint(moved, moved.target, 0.008), 1e-6);
  const trail = stage.trace.obj;
  assert.equal(trail.geometry.drawRange.count, 2);
  // The earlier point follows the current board even when the tilt reverses.
  close(vertex(trail, trail.geometry.drawRange.start).toArray(), trayPoint(moved, p.ball, 0.005), 1e-6);
  stage.display(false, false);
  stage.render();
  assert.equal(stage.other.visible, false);
  assert.equal(trail.visible, false);
  assert.doesNotMatch(stage.canvas.attrs.get("aria-description"), /Comparison/);
  stage.rewind([{ model: { poses: [moved] }, reference: { poses: [q] } }]);
  assert.equal(trail.geometry.drawRange.count, 1);
});

test("auto fit leaves all four rails visible through opposite tilts in tall and wide viewports", (t) => {
  const stage = stageFor(t, pose(), pose());
  for (const aspect of [0.48, 1, 1.8]) {
    stage.camera.aspect = aspect;
    stage.camera.updateProjectionMatrix();
    stage.cameraView("auto");
    const eye = stage.camera.position.clone();
    for (const pitch of [-0.36, 0, 0.36]) {
      for (const roll of [-0.36, 0, 0.36]) {
        const p = pose([pitch, roll], [0.89, 0.89]);
        stage.setPose(p, pose([-pitch, -roll]));
        stage.render();
        close(stage.camera.position.toArray(), eye.toArray());
        for (const x of [-0.99, 0.99]) {
          for (const y of [-0.99, 0.99]) {
            for (const z of [-0.076, 0.067]) {
              const corner = new T.Vector3(...trayPoint(p, [x, y], z));
              assert.ok(corner.z > 0);
              assert.ok(
                corner
                  .project(stage.camera)
                  .toArray()
                  .every((v) => Math.abs(v) < 1),
              );
            }
          }
        }
      }
    }
  }
});

test("flat fallback draws independent tilts, hides the comparison and describes the live state", (t) => {
  globalThis.window = { devicePixelRatio: 2 };
  t.after(() => delete globalThis.window);
  const c = canvas();
  const view = Object.assign(Object.create(FlatView.prototype), { canvas: c, ctx: c.getContext("2d") });
  const p = pose([0.31, -0.24]),
    q = pose([-0.31, 0.24]);
  view.setup(scene(p, q));
  view.display(true, true);
  view.render();
  const transforms = c.calls.filter(([name]) => name === "transform");
  assert.equal(transforms.length, 2);
  assert.notDeepEqual(transforms[0], transforms[1]);
  assert.ok(c.calls.filter(([k]) => k === "arc").every(([, ...values]) => values.every(Number.isFinite)));
  assert.match(c.attrs.get("aria-description"), /Ball at \(0.23, -0.46\).*Pitch 18°, roll -14°.*Comparison ball/);
  c.calls.length = 0;
  view.display(false, true);
  view.render();
  assert.equal(c.calls.filter(([name]) => name === "transform").length, 1);
  assert.doesNotMatch(c.attrs.get("aria-description"), /Comparison/);
  const tracker = { puck: [0, 0], target: [0, 1] };
  view.setup({ name: "tracker", scene: tracker, other: tracker });
  assert.equal(c.attrs.has("aria-description"), false);
});
