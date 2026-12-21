import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

import * as T from "../../dashboard/static/vendor/three.bundle.min.js";
import { distance, tankBase, tankRadius, tankX } from "../watch/static/live-core.js";
import { FlatView } from "../watch/static/live-flat.js";
import { illustration } from "../watch/static/study-figure.js";

// Use the same vendor mount as the viewer with real Three geometry and
// orbit controls, a synthetic canvas and no browser or policy execution.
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

const pose = (levels, flow = 0, target = [0.24, 0.72]) => ({ levels, target, flow, areas: [0.08, 0.12] });
const scene = { name: "tanks", scene: pose([0.85, 0.3], 0.003), other: pose([0.6, 0.2]) };
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, `${a} != ${b}`);
const world = (node) => node.getWorldPosition(new T.Vector3());

function canvas() {
  const calls = [],
    attrs = new Map();
  const ctx = new Proxy(
    { createRadialGradient: () => ({ addColorStop() {} }) },
    {
      get: (obj, key) => obj[key] ?? ((...args) => calls.push([key, ...args])),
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

function stageFor(t) {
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
      setPixelRatio() {},
      setSize() {},
    },
  });
  stage.controls.maxPolarAngle = Math.PI / 2 - 0.044;
  stage.setup(scene);
  return stage;
}

test("actual levels, changing targets and comparison marks stay in physical left/right order", (t) => {
  const stage = stageFor(t);
  const main = stage.world.getObjectByName("tanks"),
    ghost = stage.other.getObjectByName("tanks-comparison");
  const arrows = main.getObjectByName("flow");
  assert.equal(ghost.getObjectByName("water-0"), undefined);
  for (const [p, q] of [
    [scene.scene, scene.other],
    [pose([0, 1], -0.006, [0.72, 0.24]), pose([0.7, 0.13])],
    [pose([0.24, 0.72]), pose([0.24, 0.72])],
  ]) {
    stage.setPose(p, q);
    stage.render();
    for (const i of [0, 1]) {
      const water = main.getObjectByName(`water-${i}`);
      near(Math.PI * water.geometry.parameters.radiusTop ** 2, p.areas[i]);
      near(world(water).z - water.scale.z / 2, tankBase);
      near(world(water).z + water.scale.z / 2, tankBase + p.levels[i]);
      assert.equal(water.visible, p.levels[i] > 0);
      for (const [node, height] of [
        [main.getObjectByName(`level-${i}`), p.levels[i]],
        [main.getObjectByName(`target-${i}`), p.target[i]],
        [ghost.getObjectByName(`comparison-${i}`), q.levels[i]],
      ]) {
        near(world(node).x, tankX(i));
        near(world(node).z, tankBase + height);
      }
    }
    assert.equal(arrows.visible, !!p.flow);
    if (p.flow) near(Math.cos(arrows.rotation.y), Math.sign(p.flow));
    assert.match(stage.canvas.attrs.get("aria-description"), /Model .*Targets .*Comparison /);
    near(distance("tanks", p), Math.hypot(p.levels[0] - p.target[0], p.levels[1] - p.target[1]));
  }
});

test("separate level histories preserve ticks through rewind and ghost toggles", (t) => {
  const stage = stageFor(t);
  const a = pose([0.6, 0.45]),
    b = pose([0.2, 0.8]);
  stage.rewind([{ model: { poses: [scene.scene, a] }, reference: { poses: [scene.other, b] } }]);
  for (const [trace, first, last] of [
    [stage.trace, scene.scene, a],
    [stage.ghostTrace, scene.other, b],
  ]) {
    assert.equal(trace.obj.children.length, 2);
    trace.obj.children.forEach(({ geometry }, i) => {
      const { count, start } = geometry.drawRange;
      assert.equal(count, 2);
      const points = geometry.attributes.position;
      near(points.getZ(start), tankBase + first.levels[i]);
      near(points.getZ(start + 1), tankBase + last.levels[i]);
      assert.ok(points.getX(start) < points.getX(start + 1));
      assert.ok(Math.abs(points.getX(start) - tankX(i)) < tankRadius(first.areas[i]));
    });
  }
  for (let j = 0; j <= 255; j++) stage.setPose(pose([j / 255, 1 - j / 255]), b);
  const { attributes, drawRange } = stage.trace.obj.children[0].geometry;
  assert.equal(drawRange.count, 251);
  near(attributes.position.getZ(0), tankBase + 5 / 255);
  near(attributes.position.getZ(250), tankBase + 1);
  near(attributes.position.getX(0) + attributes.position.getX(250), 2 * tankX(0));
  stage.rewind([]);
  assert.equal(stage.trace.obj.children[0].geometry.drawRange.count, 0);
  stage.display(false, false);
  stage.render();
  assert.equal(stage.other.visible, false);
  assert.equal(stage.trace.obj.visible, false);
  assert.doesNotMatch(stage.canvas.attrs.get("aria-description"), /Comparison/);
});

test("both cylinders fit without perspective distortion and switching bodies restores the camera", (t) => {
  const stage = stageFor(t);
  globalThis.window = { devicePixelRatio: 2 };
  t.after(() => delete globalThis.window);
  assert.ok(stage.camera.isOrthographicCamera);
  for (const aspect of [0.42, 1, 1.8, 2.4]) {
    stage.canvas.clientWidth = aspect * stage.canvas.clientHeight;
    stage.resize();
    stage.cameraView("auto");
    stage.render();
    const eye = stage.camera.position.clone();
    stage.setPose(pose([0, 1], -0.002, [0.72, 0.24]), pose([0.9, 0.1]));
    stage.render();
    near(eye.distanceTo(stage.camera.position), 0);
    for (const mode of ["auto", "side", "orbit", "top"]) {
      stage.cameraView(mode);
      stage.render();
      for (const x of [-0.73, 0.73])
        for (const y of [-0.295, 0.295])
          for (const z of [0, 1.21]) {
            const projected = new T.Vector3(x, y, z).project(stage.camera).toArray();
            assert.ok(
              projected.every((v) => Math.abs(v) < 1),
              `${mode} ${aspect}: ${projected}`,
            );
          }
    }
  }
  stage.cameraView("follow");
  stage.setPose(pose([0.7, 0.9]), pose([0.1, 0.25]));
  stage.render();
  near(stage.controls.target.z, tankBase + 0.8);
  const tracker = { puck: [0, 0], target: [0.2, 0.1] };
  stage.setup({ name: "tracker", scene: tracker, other: tracker });
  stage.render();
  assert.ok(stage.camera.isPerspectiveCamera);
  assert.equal(stage.controls.object, stage.camera);
  near(stage.camera.aspect, 2.4);
  assert.equal(stage.canvas.attrs.has("aria-description"), false);
});

test("flat view uses the same areas, levels, targets and optional comparison marks", (t) => {
  globalThis.window = { devicePixelRatio: 2 };
  t.after(() => delete globalThis.window);
  const c = canvas();
  const view = Object.assign(Object.create(FlatView.prototype), { canvas: c, ctx: c.getContext("2d") });
  view.setup(scene);
  view.display(true, true);
  view.render();
  const { scene: p, other: q } = scene;
  for (const i of [0, 1]) {
    const r = tankRadius(p.areas[i]);
    assert.ok(
      c.calls.some(
        ([k, x, z, w, h]) =>
          k === "fillRect" && x === tankX(i) - r && z === tankBase && w === 2 * r && h === p.levels[i],
      ),
    );
    assert.ok(c.calls.some(([k, , z]) => k === "lineTo" && z === tankBase + p.target[i]));
    assert.ok(c.calls.some(([k, , z]) => k === "arc" && z === tankBase + q.levels[i]));
  }
  for (const [k, ...args] of c.calls) assert.ok(args.flat().every(Number.isFinite), k);
  assert.match(c.attrs.get("aria-description"), /Comparison/);
  c.calls.length = 0;
  const reversed = pose([0, 1], -0.003, [0.72, 0.24]);
  view.setPose(reversed, q);
  view.display(false, false);
  view.render();
  assert.equal(
    c.calls.some(([k]) => k === "arc"),
    false,
  );
  for (const i of [0, 1]) {
    const z = tankBase + reversed.target[i];
    assert.ok(c.calls.some(([k, x, height]) => k === "lineTo" && height === z && Math.abs(x - tankX(i)) < 0.23));
  }
  assert.doesNotMatch(c.attrs.get("aria-description"), /Comparison/);
  assert.equal(illustration("tanks").match(/class="target"/g).length, 2);
});
