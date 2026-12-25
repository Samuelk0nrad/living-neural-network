import * as T from "./vendor/three.bundle.min.js";
import { group, mesh, hoop, cylinder, box, ball, plain, buildBody, orientTray } from "./live-bodies.js";
import {
  clamp,
  craneDescription,
  craneFrame,
  hiddenDescription,
  physical,
  position,
  tankBase,
  tankDescription,
  tankRadius,
  tankX,
  target,
  trayDescription,
  trayHeight,
  wheelDescription,
} from "./live-core.js";

const TAU = Math.PI * 2;
const vector = (...v) => new T.Vector3(...v);
const presets = {
  arm: { radius: 1.04, focus: [0, 0, 0.12], direction: [1.36, -2.14, 2.4], step: 0.2, marker: 0.078 },
  tracker: { radius: 1.66, focus: [0, 0, 0], direction: [0.7, -2.1, 2.9], step: 0.25, marker: 0.13 },
  hidden: { radius: 2, focus: [0, 0, 0.07], direction: [0, -1.7, 3.8], step: 0.25, marker: 0.13 },
  rover: { radius: 1.45, focus: [0, 0, 0.1], direction: [1.4, -2.5, 2.1], step: 0.25, marker: 0.13 },
  cartpole: { radius: 2.28, focus: [0, 0, 0.57], direction: [0.3, -4.2, 1.3], step: 0.25, marker: 0.07 },
  raw_drone: { radius: 2.55, focus: [0, 0, 1.42], direction: [0.28, -3.3, 1.06], step: 0.5, marker: 0.14 },
  quad: { radius: 5.7, focus: [0, 0, 1.32], direction: [0.9, -1.62, 1.38], step: 1, marker: 0.22 },
  tanks: { radius: 0.87, focus: [0, 0, 0.61], direction: [0, -4, 0.75], step: 0.2 },
};
presets.polar = presets.arm;

// Both hanging mechanisms reserve horizontal padding beyond the longest swing.
// Retain more vertical margin for the readouts above and below the scene.
const swingRange = (cfg, aspect) => Math.max(cfg.halfHeight * 3.48, (cfg.radius * 3.15) / aspect);

function line(root, points, color, opacity = 1, closed = false) {
  const shape = new T.BufferGeometry().setFromPoints(points.map((p) => vector(...p)));
  const mat = new T.LineBasicMaterial({ color, opacity, transparent: true, depthWrite: false });
  const obj = closed ? new T.LineLoop(shape, mat) : new T.Line(shape, mat);
  root.add(obj);
  return obj;
}

// The board fades into the stage rather than cutting off at a hard horizon.
// All marks are in world units, so zooming or orbiting never changes scale.
function board(root, kind, cfg) {
  const radius = cfg.radius,
    span = radius * 3;
  const canvas = document.createElement("canvas");
  const side = (canvas.width = canvas.height = 1536);
  const ctx = canvas.getContext("2d");
  ctx.translate(side / 2, side / 2);
  const unit = side / (2 * span);
  ctx.scale(unit, -unit);
  const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, span);
  grad.addColorStop(0, "#253d49");
  grad.addColorStop(0.52, "#182e3b");
  grad.addColorStop(1, "#11212d");
  ctx.fillStyle = grad;
  ctx.fillRect(-span, -span, 2 * span, 2 * span);
  ctx.lineWidth = 1.2 / unit;
  const path = (x, y, a, b) => {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(a, b);
    ctx.stroke();
  };
  for (let n = -Math.floor(span / cfg.step); n <= span / cfg.step; n++) {
    ctx.strokeStyle = n === 0 ? "#a0c8ce58" : n % 5 === 0 ? "#accde839" : "#9dbfd123";
    const p = n * cfg.step;
    path(-span, p, span, p);
    path(p, -span, p, span);
  }
  ctx.strokeStyle = "#acd3df4d";
  ctx.lineWidth = 1.5 / unit;
  if (kind === "arm" || kind === "rover" || kind === "polar") {
    const r = kind === "arm" ? 1 : kind === "polar" ? 0.95 : 1.25;
    const ring = (radius) => {
      ctx.beginPath();
      ctx.arc(0, 0, radius, 0, TAU);
      ctx.stroke();
    };
    ring(r);
    ctx.strokeStyle = "#b9dae377";
    for (let i = 0; i < 120; i++) {
      const c = Math.cos((TAU * i) / 120),
        s = Math.sin((TAU * i) / 120);
      const l = i % 10 === 0 ? 0.052 : i % 5 === 0 ? 0.029 : 0.012;
      path(r * c, r * s, (r + l) * c, (r + l) * s);
    }
    ctx.strokeStyle = "#acd3df4d";
    ctx.setLineDash([0.012, 0.03]);
    ring(r * 0.5);
    ctx.setLineDash([]);
  } else if (kind === "tracker" || kind === "quad" || kind === "hidden") {
    const bound = kind === "quad" ? 5 : 1.5;
    ctx.strokeStyle = "#9fdfdf93";
    ctx.lineWidth = 2 / unit;
    ctx.strokeRect(-bound, -bound, 2 * bound, 2 * bound);
  }
  for (let i = -5; i <= 5; i++)
    for (let j = -5; j <= 5; j++) {
      const x = i * 2 * cfg.step,
        y = j * 2 * cfg.step;
      ctx.lineWidth = 1.7 / unit;
      ctx.strokeStyle = "#add5e657";
      path(x - 0.045 * cfg.step, y, x + 0.045 * cfg.step, y);
      path(x, y - 0.045 * cfg.step, x, y + 0.045 * cfg.step);
    }
  ctx.globalCompositeOperation = "destination-in";
  const alpha = ctx.createRadialGradient(0, 0, 0, 0, 0, span);
  alpha.addColorStop(0, "#fff");
  alpha.addColorStop(0.38, "#fff");
  alpha.addColorStop(1, "#fff0");
  ctx.fillStyle = alpha;
  ctx.fillRect(-span, -span, 2 * span, 2 * span);
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 4;
  const floor = mesh(
    root,
    new T.PlaneGeometry(2 * span, 2 * span),
    new T.MeshBasicMaterial({ map, transparent: true, depthWrite: false }),
  );
  floor.renderOrder = -5;
  const shade = mesh(
    root,
    new T.PlaneGeometry(2 * span, 2 * span),
    new T.ShadowMaterial({ opacity: 0.5 }),
    0,
    0,
    0.001,
  );
  shade.receiveShadow = true;
  shade.renderOrder = -4;
}

function obstacles(root, kind, s) {
  if (kind === "quad") {
    const material = new T.MeshStandardMaterial({
      color: 0x567b8d,
      transparent: true,
      depthWrite: false,
      opacity: 0.36,
    });
    const edge = new T.LineBasicMaterial({ color: 0xd9e9ff, transparent: true, opacity: 0.49 });
    for (const [x, y, z, xx, yy, zz] of s.boxes) {
      const shape = box(root, material, [xx - x, yy - y, zz - z], (x + xx) / 2, (y + yy) / 2, (z + zz) / 2);
      shape.add(new T.LineSegments(new T.EdgesGeometry(shape.geometry), edge));
    }
    const outline = plain(0x9bcbdf, 0.7);
    for (const [x, y, r, z, zz] of s.cylinders) {
      cylinder(root, material, r, zz - z, x, y, (zz + z) / 2);
      hoop(root, outline, r, 0.012, x, y, z + 0.015);
      hoop(root, outline, r, 0.012, x, y, zz);
    }
    const [x, y, z, xx, yy, zz] = s.room;
    const vertices = [
      [x, y, zz],
      [xx, y, zz],
      [xx, yy, zz],
      [x, yy, zz],
    ];
    line(root, vertices, 0xb7d2ef, 0.4, true);
    for (const [a, b] of vertices)
      line(
        root,
        [
          [a, b, z],
          [a, b, zz],
        ],
        0xb7d2ef,
        0.38,
      );
  }
  if (kind === "cartpole") {
    const steel = new T.MeshStandardMaterial({ color: 0x5e8089, metalness: 0.3 });
    for (const y of [-0.16, 0.16]) box(root, steel, [5.45, 0.055, 0.043], 0, y, 0.022);
    for (const side of [-1, 1]) box(root, plain(0xfaac68), [0.025, 0.46, 0.012], side * 2.4, 0, 0.05);
    line(
      root,
      [
        [0, 0, 0],
        [0, 0, 1.25],
      ],
      0xc8ffef,
      0.25,
    );
  }
  if (kind === "raw_drone") {
    line(
      root,
      [
        [-2.2, 0, 0],
        [-2.2, 0, 3.2],
        [2.2, 0, 3.2],
        [2.2, 0, 0],
      ],
      0xbcd9dc,
      0.52,
      true,
    );
  }
}

function beacon(root, kind, r) {
  const tray = kind === "tray";
  const wheel = kind === "wheel";
  const vertical = kind === "crane" || wheel;
  const frame = tray ? group(root) : root;
  const goal = group(frame);
  const orange = plain(0xffad5c),
    hot = plain(0xffdd9b);
  const ground = group(goal);
  if (vertical) ground.rotation.x = Math.PI / 2;
  if (wheel) {
    ground.name = "upright";
    ball(ground, orange, 0.085 * r);
  }
  const air = kind === "quad" || kind === "raw_drone";
  if (kind !== "cartpole") {
    hoop(ground, orange, r, 0.054 * r);
    hoop(ground, plain(0xfca04b, 0.45), r * 1.42, 0.021 * r);
    cylinder(ground, plain(0xff9031, 0.21), r, 0.003);
    for (let j = 0; j < 4; j++) {
      const arm = group(ground);
      arm.rotation.z = (j * TAU) / 4;
      box(arm, hot, [r * 0.44, r * 0.062, r * 0.033], r * 1.06, 0, 0.004);
    }
  }
  const lamp = group(goal);
  lamp.visible = !tray && !wheel;
  ball(lamp, orange, r * (air ? 0.69 : 0.39));
  ball(lamp, plain(0xff9426, 0.18), r * (air ? 1 : 0.6));
  if (air) hoop(lamp, hot, r * 1.15, r * 0.037).rotation.x = Math.PI / 2;
  const pin = cylinder(goal, plain(0xffb464, 0.52), r * 0.023, 1);
  const tether = line(
    frame,
    [
      [0, 0, 0],
      [0, 0, 0],
    ],
    0xffbd73,
    0.6,
  );
  tether.frustumCulled = false;
  const distances = new T.Float32BufferAttribute([0, 0], 1).setUsage(T.DynamicDrawUsage);
  tether.geometry.setAttribute("lineDistance", distances);
  tether.material.dispose();
  tether.material = new T.LineDashedMaterial({
    color: 0xffc079,
    transparent: true,
    opacity: 0.68,
    dashSize: r * 0.4,
    gapSize: r * 0.4,
  });
  return (p) => {
    if (tray) orientTray(frame, p);
    const goalAt = tray ? p.target : target(kind, p);
    const [x, y, h] = goalAt;
    goal.position.set(x, y, 0);
    ground.position.z = vertical ? h : 0.008;
    lamp.position.z = air || vertical || kind === "cartpole" ? h : r * 0.89;
    pin.position.z = lamp.position.z / 2;
    pin.scale.z = lamp.position.z;
    pin.visible = !tray && !vertical && kind !== "cartpole";
    // On the wheel the dashed guide shows upright, even during a full turn.
    const start = tray ? [...p.ball, ground.position.z] : wheel ? p.pivot : position(kind, p);
    if (kind === "arm" || kind === "polar") start[2] = 0.078;
    const vertex = tether.geometry.attributes.position;
    vertex.setXYZ(0, ...start);
    const endZ = tray ? ground.position.z : lamp.position.z;
    vertex.setXYZ(1, x, y, endZ);
    vertex.needsUpdate = true;
    distances.setX(1, Math.hypot(start[0] - x, start[1] - y, start[2] - endZ));
    distances.needsUpdate = true;
    tether.visible = !p.down;
  };
}

function pathTrace(parent, name, color, tank) {
  if (name === "tanks" && tank === undefined) {
    const obj = group(parent);
    const levels = [0, 1].map((i) => pathTrace(obj, name, color, i));
    return {
      obj,
      record: (p) => levels.forEach((trace) => trace.record(p)),
      clear: () => levels.forEach((trace) => trace.clear()),
    };
  }
  const size = 251,
    history = new Float32Array(size * 3);
  const points = new T.BufferGeometry();
  const vertices = new T.BufferAttribute(history, 3).setUsage(T.DynamicDrawUsage);
  points.setAttribute("position", vertices);
  const colors = [];
  for (let i = 0; i < size; i++) {
    const fade = (i / (size - 1)) ** 1.25;
    colors.push(color.r, color.g, color.b, fade);
  }
  points.setAttribute("color", new T.Float32BufferAttribute(colors, 4));
  const obj = new T.Line(points, new T.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false }));
  parent.add(obj);
  obj.frustumCulled = false;
  let length = 0,
    down = false;
  const clear = () => {
    length = 0;
    points.setDrawRange(0, 0);
  };
  function record(p) {
    if (down && !p.down) clear();
    down = !!p.down;
    length = Math.min(size, length + 1);
    if (name === "tanks") {
      // Height history scrolls left on the face of each vessel. Rightmost
      // sample is the current tick. The two levels aren't an XY trajectory.
      const r = tankRadius(p.areas[tank]);
      const start = size - length;
      vertices.setXY(start, tankX(tank) + 0.72 * r * ((2 * start) / (size - 1) - 1), -r - 0.024);
      for (let i = start; i < size - 1; i++) vertices.setZ(i, vertices.getZ(i + 1));
      vertices.setZ(size - 1, tankBase + p.levels[tank]);
    } else {
      // Historical positions move with the plate. A world-space trail would
      // disappear through the deck whenever the pitch or roll changes.
      const a = name === "tray" ? [...p.ball, 0.005] : position(name, p);
      if (name === "tray") orientTray(obj, p);
      if (["arm", "polar"].includes(physical(name))) a[2] = 0.024;
      history.copyWithin(0, 3);
      history.set(a, history.length - 3);
    }
    vertices.needsUpdate = true;
    points.setDrawRange(size - length, length);
  }
  clear();
  return { obj, record, clear };
}

function release(root) {
  const assets = new Set();
  root.traverse((node) => {
    if (node.geometry) assets.add(node.geometry);
    if (node.material) {
      assets.add(node.material);
      if (node.material.map) assets.add(node.material.map);
    }
    if (node.shadow) node.shadow.dispose();
  });
  for (const entry of assets) entry.dispose();
  root.clear();
}

export class Stage {
  constructor(canvas, lost) {
    this.canvas = canvas;
    this.renderer = new T.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "low-power" });
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = T.PCFShadowMap;
    this.world = new T.Scene();
    this.camera = new T.PerspectiveCamera(39, 1, 0.01, 150);
    this.camera.up.set(0, 0, 1);
    this.controls = new T.OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.15;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.044;
    this.controls.screenSpacePanning = false;
    this.controls.addEventListener("change", () => {
      this.dirty = true;
    });
    this.controls.addEventListener("start", () => {
      this.mode = "manual";
      this.tracking = false;
      this.onOrbit?.();
    });
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
    this.contextLost = (e) => {
      e.preventDefault();
      lost();
    };
    canvas.addEventListener("webglcontextlost", this.contextLost);
    this.resize();
  }

  resize() {
    const w = this.canvas.clientWidth,
      h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2, 2048 / Math.max(w, h)));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    if (this.camera.isOrthographicCamera) this.tankProjection();
    else this.camera.updateProjectionMatrix();
    if (this.current && this.mode !== "manual") this.cameraView(this.mode);
    this.dirty = true;
  }

  setup(initial) {
    release(this.world);
    if (this.describe) this.canvas.removeAttribute("aria-description");
    this.kind = physical(initial.name);
    this.describe = {
      tray: trayDescription,
      crane: craneDescription,
      tanks: tankDescription,
      wheel: wheelDescription,
      hidden: hiddenDescription,
    }[this.kind];
    // Keep the graduations at exactly the same scale on both vessels.
    const { aspect } = this.camera;
    if (this.kind === "tanks" && !this.camera.isOrthographicCamera) {
      this.perspective = this.camera;
      this.camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.01, 150);
      this.camera.up.set(0, 0, 1);
      this.camera.aspect = aspect;
      this.controls.object = this.camera;
    } else if (this.kind !== "tanks" && this.camera.isOrthographicCamera) {
      this.camera = this.controls.object = this.perspective;
      this.camera.aspect = aspect;
      this.camera.updateProjectionMatrix();
    }
    this.cfg = presets[this.kind];
    if (this.kind === "tray") {
      const { edge, radius } = initial.scene;
      this.cfg = {
        radius: 1.66 * edge,
        focus: [0, 0, trayHeight(edge)],
        direction: [1.32, -2.62, 3.55],
        step: 0.25,
        marker: 1.45 * radius,
      };
    } else if (this.kind === "wheel") {
      const { pivot, length, radius } = initial.scene;
      const center = (pivot[2] + length + 1.65 * radius) / 2;
      this.cfg = {
        radius: length + radius + 0.2,
        halfHeight: center + 0.1,
        focus: [0, 0, center],
        direction: [0.52, -4, 0.62],
        step: 0.2,
        marker: 1.14 * radius,
      };
    } else if (this.kind === "crane") {
      const { halfWidth, halfHeight, center } = craneFrame(initial.scene, initial.other);
      this.cfg = {
        radius: halfWidth,
        halfHeight,
        focus: [0, 0, center],
        direction: [0.63, -4.8, 1.05],
        step: 0.25,
        marker: 0.106,
      };
    }
    const radius = this.cfg.radius;
    const fill = new T.HemisphereLight(0xe4f6ff, 0xa7beb8, 1.76);
    fill.position.set(0, 0, 1);
    this.world.add(fill);
    const sun = new T.DirectionalLight(0xfff3df, 2.22);
    sun.position.set(-1.6 * radius, -2.7 * radius, 5 * radius);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    Object.assign(sun.shadow.camera, {
      left: -radius * 1.55,
      right: radius * 1.55,
      top: radius * 1.55,
      bottom: -radius * 1.55,
      near: 0.02,
      far: radius * 12,
    });
    sun.shadow.normalBias = 0.002 * radius;
    sun.shadow.bias = -0.00035;
    this.world.add(sun);
    const rim = new T.DirectionalLight(0x86cfff, 1.45);
    rim.position.set(2, 2, 3);
    this.world.add(rim);
    board(this.world, this.kind, this.cfg);
    obstacles(this.world, this.kind, initial.scene);
    this.other = group(this.world);
    this.modelPose = buildBody(this.world, this.kind, initial.scene);
    this.ghostPose = buildBody(this.other, this.kind, initial.scene, true);
    this.marker = this.kind === "tanks" ? null : beacon(this.world, this.kind, this.cfg.marker);
    // A quad can reach a beacon early. A second crane can have a different rod length.
    this.otherTarget = null;
    if (this.kind === "quad" || this.kind === "crane") {
      this.otherTarget = group(this.other);
      ball(this.otherTarget, plain(0xb3bde5, 0.7), this.cfg.marker * 0.69);
      hoop(this.otherTarget, plain(0xd0d8ff, 0.8), this.cfg.marker * 1.15, this.cfg.marker * 0.04).rotation.x =
        Math.PI / 2;
    }
    this.trace = pathTrace(this.world, this.kind, new T.Color(0x60ffd4));
    this.ghostTrace = pathTrace(this.other, this.kind, new T.Color(0xc9d2fa));
    if (this.kind === "tray") {
      this.ghostTrace.obj.material.depthTest = false;
      this.ghostTrace.obj.material.opacity = 0.63;
    }
    this.controls.minDistance = radius * 0.24;
    this.controls.maxDistance = radius * 7;
    this.setPose(initial.scene, initial.other);
    this.cameraView(this.kind === "quad" ? "follow" : "auto");
  }

  tankProjection() {
    const { aspect } = this.camera;
    const halfHeight = Math.max(0.82, this.cfg.radius / aspect) * (this.mode === "orbit" ? 1.22 : 1);
    const halfWidth = halfHeight * aspect;
    Object.assign(this.camera, { left: -halfWidth, right: halfWidth, top: halfHeight, bottom: -halfHeight });
    this.camera.updateProjectionMatrix();
  }

  followPoint() {
    if (this.kind === "tanks") {
      const [a, b] = this.current.levels;
      return vector(0, 0, tankBase + (a + b) / 2);
    }
    return vector(...position(this.kind, this.current));
  }

  cameraView(mode) {
    if (!this.cfg) return;
    this.mode = mode;
    this.tracking = mode === "follow";
    if (mode === "manual") return;
    this.controls.reset();
    if (this.kind === "tanks") this.tankProjection();
    else if (mode === "auto") {
      this.fit(true);
      this.controls.update();
      this.dirty = true;
      return;
    }
    const { focus, direction, radius } = this.cfg;
    let look = vector(...focus);
    if (this.tracking) look = this.followPoint();
    let orientation = direction;
    if (mode === "top") orientation = [0, -0.001, 1];
    else if (mode === "side") orientation = [0, -1, 0.14];
    else if ((this.kind === "tanks" || this.kind === "wheel") && mode === "orbit") orientation = [2, -4, 1.8];
    const factor = this.tracking ? (this.kind === "quad" ? 0.58 : 1.96) : mode === "top" ? 3.42 : 3.26;
    // In a narrow viewport keep enough horizontal room for the whole apparatus.
    const distance =
      this.kind === "wheel" && (mode === "orbit" || mode === "side")
        ? swingRange(this.cfg, this.camera.aspect) * (mode === "orbit" ? 1.18 : 1)
        : (radius * factor) / Math.min(1, this.camera.aspect);
    this.controls.target.copy(look);
    this.camera.position.copy(look).add(
      vector(...orientation)
        .normalize()
        .multiplyScalar(distance),
    );
    this.camera.lookAt(look);
    this.controls.update();
    this.dirty = true;
  }

  // Fit the relevant parts of this scene in the frame. Only the camera eases
  // toward a new target. The robot is always at an actual recorded tick.
  fit(snap) {
    const { radius, direction } = this.cfg,
      p = this.current;
    const goal = vector(...target(this.kind, p));
    const key = vector(...position(this.kind, p));
    const points = [key, goal];
    if (this.other.visible) {
      const other = this.comparison;
      points.push(vector(...position(this.kind, other)));
      if (this.kind === "arm") points.push(vector(...other.elbow, 0.23));
      if (this.kind === "polar")
        points.push(
          vector(...other.hand, 0)
            .normalize()
            .multiplyScalar(other.reach),
        );
      if (this.kind === "cartpole") points.push(vector(other.x, 0, 0));
      if (this.kind === "quad") points.push(vector(...other.target));
    }
    if (this.kind === "arm") points.push(vector(0, 0, 0.12), vector(...p.elbow, 0.23));
    if (this.kind === "polar") {
      points.push(
        vector(0, 0, 0.15),
        vector(...p.hand, 0)
          .normalize()
          .multiplyScalar(p.reach),
      );
    }
    if (this.kind === "cartpole") points.push(vector(p.x, 0, 0), vector(0, 0, 0.6));
    if (this.kind === "raw_drone") points.push(vector(p.pos[0], 0, 0));
    const box = new T.Box3().setFromPoints(points);
    // Keep a fixed view of the full swing or tray. Following the moving
    // load in Auto mode would make stationary hardware appear to move.
    const tray = this.kind === "tray";
    const swing = this.kind === "crane" || this.kind === "wheel";
    // Keep the frame still when the invisible reward target jumps.
    const hidden = this.kind === "hidden";
    const center = tray || swing || hidden ? vector(...this.cfg.focus) : box.getCenter(vector());
    const height = box.getSize(vector()).length();
    const scale = this.kind === "arm" ? 0.56 : this.kind === "rover" ? 0.41 : 0.51;
    const extent = hidden ? radius : tray ? radius * 0.9 : Math.max(radius * scale, height * 0.55 + radius * 0.16);
    const range = swing ? swingRange(this.cfg, this.camera.aspect) : (extent * 3.48) / Math.min(1, this.camera.aspect);
    // The rover can travel beyond the starting grid during an open-ended run.
    this.controls.maxDistance = Math.max(radius * 7, range * 1.25);
    if (range * 2 > this.camera.far) {
      this.camera.far = range * 4;
      this.camera.updateProjectionMatrix();
    }
    const eye = vector(...direction)
      .normalize()
      .multiplyScalar(range)
      .add(center);
    if (!snap && eye.distanceToSquared(this.camera.position) < 1e-8) return;
    const blend = snap ? 1 : 0.092;
    this.camera.position.lerp(eye, blend);
    this.controls.target.lerp(center, blend);
    this.dirty = true;
  }

  rewind(rows) {
    this.trace.clear();
    this.ghostTrace.clear();
    for (const row of rows.slice(-50)) {
      for (const p of row.model.poses) this.trace.record(p);
      for (const q of row.reference.poses) this.ghostTrace.record(q);
    }
  }

  setPose(p, q) {
    this.current = p;
    this.comparison = q;
    if (this.otherTarget) {
      this.otherTarget.visible = p.target.some((v, i) => v !== q.target[i]);
      this.otherTarget.position.set(...q.target);
    }
    this.modelPose(p);
    this.ghostPose(q);
    this.marker?.(p);
    this.trace.record(p);
    this.ghostTrace.record(q);
    this.dirty = true;
  }

  display(ghost, trail) {
    this.other.visible = ghost;
    this.trace.obj.visible = this.ghostTrace.obj.visible = trail;
    this.dirty = true;
  }

  render() {
    if (!this.current) return;
    if (this.mode === "auto" && this.kind !== "tanks") this.fit(false);
    if (this.tracking) {
      const current = this.followPoint();
      const d = current.sub(this.controls.target);
      if (d.lengthSq() > 1e-10) {
        this.controls.target.add(d);
        this.camera.position.add(d);
        this.dirty = true;
      }
    }
    this.controls.update();
    if (this.dirty && this.describe)
      this.canvas.setAttribute("aria-description", this.describe(this.current, this.other.visible && this.comparison));
    if (this.dirty) this.renderer.render(this.world, this.camera);
    this.dirty = false;
  }

  dispose() {
    this.observer.disconnect();
    this.controls.dispose();
    this.canvas.removeEventListener("webglcontextlost", this.contextLost);
    release(this.world);
    this.renderer.dispose();
  }
}
