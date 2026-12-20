// The 3D stage for the `quad` world: the room, its obstacles, the ball, the drone and
// a ghost of the expert flying the same course. Loaded only when a quad body shows up.
//
// The server sends about 30 frames a second; this view draws at the screen's rate and
// interpolates between the last two frames, so the flight looks smooth.

import * as THREE from "./vendor/three.bundle.min.js";
import { COLORS } from "./worlds.js";

const DELAY = 45; // ms the picture runs behind the newest frame, to always have two to blend
const TRAIL_SECONDS = 8; // simulated seconds of path kept behind the drone
const TRAIL_MAX = 480;
const BUFFER = 12; // frames kept for interpolation
const FOLLOW_OFFSET = new THREE.Vector3(-2.7, -2.7, 1.9);

const css = document.createElement("link");
css.rel = "stylesheet";
css.href = "quad3d.css";
document.head.append(css);

const hex = (c) => new THREE.Color(c);

function clock(seconds) {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

// A soft round glow, drawn once on a canvas and used for sprites.
function glowTexture() {
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.25, "rgba(255,255,255,0.45)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

const GLOW = glowTexture();

function glowSprite(color, size, opacity = 1) {
  const material = new THREE.SpriteMaterial({
    map: GLOW,
    color: hex(color),
    transparent: true,
    opacity,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const sprite = new THREE.Sprite(material);
  sprite.scale.setScalar(size);
  return sprite;
}

// The rotation matrix the world sends (body -> world, row by row) as a quaternion.
function quaternion(rot) {
  const m = new THREE.Matrix4().set(
    rot[0], rot[1], rot[2], 0,
    rot[3], rot[4], rot[5], 0,
    rot[6], rot[7], rot[8], 0,
    0, 0, 0, 1,
  );
  return new THREE.Quaternion().setFromRotationMatrix(m);
}

// ---------- the drone model ----------

// Built in the body frame: x forward, y left, z up, rotors at (±arm, ±arm).
// Rotor order as in the world: front-right, front-left, back-left, back-right.
function makeDrone(arm, { ghost = false } = {}) {
  const group = new THREE.Group();
  const tint = ghost ? hex(COLORS.good) : hex(COLORS.body);
  const material = (color, extra = {}) =>
    ghost
      ? new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.28, depthWrite: false })
      : new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.25, ...extra });

  const shell = material(tint);
  const hull = new THREE.Mesh(new THREE.BoxGeometry(0.15, 0.1, 0.05), shell);
  group.add(hull);
  const nose = new THREE.Mesh(
    new THREE.ConeGeometry(0.025, 0.07, 12),
    material(ghost ? tint : hex(COLORS.accent), ghost ? {} : { emissive: hex(COLORS.accent), emissiveIntensity: 0.8 }),
  );
  nose.rotation.z = -Math.PI / 2; // the cone points along +x: forward
  nose.position.set(0.1, 0, 0);
  group.add(nose);

  const reach = Math.SQRT2 * arm;
  for (const angle of [Math.PI / 4, -Math.PI / 4]) {
    const beam = new THREE.Mesh(new THREE.BoxGeometry(2 * reach, 0.018, 0.014), shell);
    beam.rotation.z = angle;
    group.add(beam);
  }

  const rotors = [];
  const positions = [
    [arm, -arm],
    [arm, arm],
    [-arm, arm],
    [-arm, -arm],
  ];
  for (const [x, y] of positions) {
    const motor = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.035, 12), shell);
    motor.rotation.x = Math.PI / 2;
    motor.position.set(x, y, 0.012);
    group.add(motor);

    const discMaterial = ghost
      ? new THREE.MeshBasicMaterial({ color: tint, transparent: true, opacity: 0.18, depthWrite: false })
      : new THREE.MeshStandardMaterial({
          color: hex(COLORS.accent),
          emissive: hex(COLORS.accent),
          emissiveIntensity: 0.4,
          transparent: true,
          opacity: 0.55,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
    const disc = new THREE.Mesh(new THREE.CircleGeometry(0.075, 28), discMaterial);
    disc.position.set(x, y, 0.032);
    group.add(disc);

    // A downwash cone under each rotor: longer and brighter with more thrust.
    let wash = null;
    if (!ghost) {
      wash = new THREE.Mesh(
        new THREE.ConeGeometry(0.05, 1, 16, 1, true),
        new THREE.MeshBasicMaterial({
          color: hex(COLORS.spike),
          transparent: true,
          opacity: 0.13,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
          side: THREE.DoubleSide,
        }),
      );
      wash.rotation.x = Math.PI / 2; // apex up at the rotor, opening downwards
      wash.position.set(x, y, 0);
      group.add(wash);
    }
    rotors.push({ disc, wash });
  }
  return { group, rotors, shell };
}

// ---------- the view ----------

export class QuadView {
  constructor(stage) {
    this.stage = stage;
    this.frames = [];
    this.mode = "follow";
    this.showGhost = true;
    this.showRays = false;
    this.trail = [];
    this.trailKey = "";
    this.layoutKey = "";
    this.wasDown = false;
    this.active = false;
    this.lastTime = 0;

    this.canvas = document.createElement("canvas");
    this.canvas.className = "quad-canvas";
    stage.insertBefore(this.canvas, stage.querySelector(".stage-caption"));
    this._buildOverlay();

    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;

    this.scene = new THREE.Scene();
    this.scene.background = hex("#030a18");
    this.scene.fog = new THREE.Fog(hex("#030a18"), 14, 30);

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.05, 80);
    this.camera.up.set(0, 0, 1); // the world's z axis points up
    this.camera.position.set(-4, -8, 6);
    this.controls = new THREE.OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.8;
    this.controls.maxDistance = 30;
    this.controls.target.set(0, 0, 1.5);
    this.controls.maxPolarAngle = Math.PI * 0.495; // never under the floor

    // Bright things (ball, rotors, rays) are rendered brighter than white and bloom.
    const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new THREE.EffectComposer(this.renderer, target);
    this.composer.setPixelRatio(this.renderer.getPixelRatio());
    this.composer.addPass(new THREE.RenderPass(this.scene, this.camera));
    this.bloom = new THREE.UnrealBloomPass(new THREE.Vector2(1, 1), 0.55, 0.5, 0.85);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new THREE.OutputPass());

    this.scene.add(new THREE.HemisphereLight(hex("#9cc8ff"), hex("#0a1426"), 1.1));
    const sun = new THREE.DirectionalLight(hex("#ffffff"), 1.6);
    sun.position.set(-3, -5, 9);
    this.scene.add(sun);

    this.world = new THREE.Group(); // room and obstacles, rebuilt when the course changes
    this.scene.add(this.world);
    this._buildTarget();
    this._buildDrones();
    this._buildTrail();
    this._buildRays();

    this.loop = this.loop.bind(this);
    window.addEventListener("keydown", (e) => {
      const typing = e.target.tagName === "INPUT" && e.target.type !== "checkbox";
      if (!this.active || typing || e.metaKey || e.ctrlKey || e.altKey) return;
      const key = e.key.toLowerCase();
      if (key === "f") this.setMode("follow");
      else if (key === "t") this.setMode("top");
      else if (key === "o") this.setMode("free");
      else if (key === "g") this.toggle("ghost");
      else if (key === "r") this.toggle("rays");
    });
  }

  // ---------- page elements ----------

  _buildOverlay() {
    const el = (tag, className, text) => {
      const node = document.createElement(tag);
      if (className) node.className = className;
      if (text) node.textContent = text;
      return node;
    };
    this.flash = el("div", "quad-flash");
    this.hud = el("dl", "quad-hud");
    this.hudValues = {};
    for (const [key, label] of [
      ["reached", "targets"],
      ["crashes", "crashes"],
      ["air", "in the air"],
      ["longest", "longest flight"],
    ]) {
      const box = el("div", "quad-hud-item");
      box.append(el("dt", "", label));
      const value = el("dd", "", "–");
      box.append(value);
      this.hudValues[key] = value;
      this.hud.append(box);
    }
    this.banner = el("div", "quad-banner", "crashed · back in the air in a moment");

    const bar = el("div", "quad-controls");
    const camera = el("div", "segmented segmented-small quad-camera");
    this.modeButtons = {};
    for (const [mode, label, key] of [
      ["follow", "Follow", "F"],
      ["top", "Top", "T"],
      ["free", "Free", "O"],
    ]) {
      const b = el("button", "", label);
      b.title = `${label} camera (${key}) · drag to orbit, wheel to zoom`;
      b.onclick = () => this.setMode(mode);
      camera.append(b);
      this.modeButtons[mode] = b;
    }
    this.toggleButtons = {};
    const toggles = el("div", "chips quad-toggles");
    for (const [name, label, key, title] of [
      ["ghost", "expert ghost", "G", "Where the hand-written expert is, flying the same course"],
      ["rays", "lidar rays", "R", "The 26 distance rays the drone senses"],
    ]) {
      const b = el("button", "chip", label);
      b.title = `${title} (${key})`;
      b.onclick = () => this.toggle(name);
      toggles.append(b);
      this.toggleButtons[name] = b;
    }
    bar.append(toggles, camera);
    this.overlay = [this.flash, this.hud, this.banner, bar];
    for (const node of this.overlay) this.stage.append(node);
    this._syncButtons();
  }

  _syncButtons() {
    for (const [mode, b] of Object.entries(this.modeButtons)) b.setAttribute("aria-pressed", String(mode === this.mode));
    this.toggleButtons.ghost.setAttribute("aria-pressed", String(this.showGhost));
    this.toggleButtons.rays.setAttribute("aria-pressed", String(this.showRays));
  }

  toggle(name) {
    if (name === "ghost") this.showGhost = !this.showGhost;
    if (name === "rays") this.showRays = !this.showRays;
    this._syncButtons();
  }

  setMode(mode) {
    this.mode = mode;
    const c = this.controls;
    if (mode === "top") {
      c.target.set(0, 0, 0.5);
      this.camera.position.set(0, -0.8, 19);
    } else if (mode === "free") {
      c.target.set(0, 0, 1.4);
      this.camera.position.set(-7.5, -10.5, 7.5);
    } else if (this.drone) {
      const p = this.drone.group.position;
      c.target.copy(p);
      this.camera.position.copy(p).add(FOLLOW_OFFSET);
    }
    this._syncButtons();
  }

  // ---------- scene parts ----------

  _buildRoom(view) {
    this.world.clear();
    const [x0, y0, z0, x1, y1, z1] = view.room;
    const w = x1 - x0;
    const d = y1 - y0;
    const h = z1 - z0;

    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(w, d),
      new THREE.MeshStandardMaterial({ color: hex("#07142a"), roughness: 0.95, metalness: 0 }),
    );
    floor.position.set((x0 + x1) / 2, (y0 + y1) / 2, z0 - 0.002);
    this.world.add(floor);
    const grid = new THREE.GridHelper(w, w * 2, hex("#24406c"), hex("#122440"));
    grid.rotation.x = Math.PI / 2; // GridHelper lies in x-z; the floor here is x-y
    grid.position.set((x0 + x1) / 2, (y0 + y1) / 2, z0);
    grid.material.transparent = true;
    grid.material.opacity = 0.7;
    this.world.add(grid);

    // Faint walls, and a brighter outline of the room.
    const wallMaterial = new THREE.MeshBasicMaterial({
      color: hex("#5c8fd6"),
      transparent: true,
      opacity: 0.045,
      side: THREE.BackSide,
      depthWrite: false,
    });
    const shell = new THREE.Mesh(new THREE.BoxGeometry(w, d, h), wallMaterial);
    shell.position.set((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
    this.world.add(shell);
    const outline = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(w, d, h)),
      new THREE.LineBasicMaterial({ color: hex("#3b5f94"), transparent: true, opacity: 0.55 }),
    );
    outline.position.copy(shell.position);
    this.world.add(outline);

    const solid = new THREE.MeshStandardMaterial({
      color: hex("#1b3a66"),
      roughness: 0.7,
      metalness: 0.1,
      emissive: hex("#0b2242"),
      emissiveIntensity: 0.6,
    });
    const edges = new THREE.LineBasicMaterial({ color: hex(COLORS.accent), transparent: true, opacity: 0.35 });
    for (const [bx0, by0, bz0, bx1, by1, bz1] of view.boxes) {
      const geometry = new THREE.BoxGeometry(bx1 - bx0, by1 - by0, bz1 - bz0);
      const mesh = new THREE.Mesh(geometry, solid);
      mesh.position.set((bx0 + bx1) / 2, (by0 + by1) / 2, (bz0 + bz1) / 2);
      const line = new THREE.LineSegments(new THREE.EdgesGeometry(geometry), edges);
      line.position.copy(mesh.position);
      this.world.add(mesh, line);
    }
    for (const [cx, cy, r, cz0, cz1] of view.cylinders) {
      const geometry = new THREE.CylinderGeometry(r, r, cz1 - cz0, 32);
      const mesh = new THREE.Mesh(geometry, solid);
      mesh.rotation.x = Math.PI / 2; // three.js cylinders stand along y; ours along z
      mesh.position.set(cx, cy, (cz0 + cz1) / 2);
      const line = new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 30), edges);
      line.rotation.copy(mesh.rotation);
      line.position.copy(mesh.position);
      this.world.add(mesh, line);
    }
  }

  _buildTarget() {
    const target = new THREE.Group();
    const ball = new THREE.Mesh(
      new THREE.SphereGeometry(0.09, 24, 16),
      new THREE.MeshBasicMaterial({ color: hex(COLORS.spike).multiplyScalar(2.2) }),
    );
    const zone = new THREE.Mesh(
      new THREE.SphereGeometry(1, 32, 20), // scaled to the reach distance
      new THREE.MeshBasicMaterial({
        color: hex(COLORS.spike),
        transparent: true,
        opacity: 0.07,
        depthWrite: false,
      }),
    );
    zone.scale.setScalar(0.4);
    const glow = glowSprite(COLORS.spike, 0.9, 0.8);
    target.add(ball, zone, glow);
    this.scene.add(target);
    this.target = { group: target, zone, glow };
    this.targetShadow = this._shadow(0.25, 0.35);
    this.targetPole = this._pole(COLORS.spike, 0.18);
  }

  _buildDrones() {
    this.drone = makeDrone(0.12);
    this.ghost = makeDrone(0.12, { ghost: true });
    this.scene.add(this.drone.group, this.ghost.group);
    this.droneShadow = this._shadow(0.45, 0.55);
    this.dronePole = this._pole(COLORS.accent, 0.16);
    this.gustArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.8, hex(COLORS.spike), 0.16, 0.09);
    this.gustArrow.visible = false;
    this.scene.add(this.gustArrow);
  }

  // A dark blot on the floor under a thing: the eye needs it to judge height.
  _shadow(size, opacity) {
    const blot = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1),
      new THREE.MeshBasicMaterial({ map: GLOW, color: hex("#000000"), transparent: true, opacity, depthWrite: false }),
    );
    blot.scale.setScalar(size);
    this.scene.add(blot);
    return blot;
  }

  // A thin vertical line from a thing down to the floor.
  _pole(color, opacity) {
    const geometry = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, -1)]);
    const line = new THREE.Line(geometry, new THREE.LineDashedMaterial({
      color: hex(color), transparent: true, opacity, dashSize: 0.08, gapSize: 0.08,
    }));
    line.computeLineDistances();
    this.scene.add(line);
    return line;
  }

  _buildTrail() {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(TRAIL_MAX * 3 + 3), 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(TRAIL_MAX * 3 + 3), 3));
    this.trailLine = new THREE.Line(
      geometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.trailLine.frustumCulled = false;
    this.scene.add(this.trailLine);
  }

  _buildRays() {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(26 * 6), 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(26 * 6), 3));
    this.rayLines = new THREE.LineSegments(
      geometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.rayLines.frustumCulled = false;
    this.rayLines.visible = false;
    this.scene.add(this.rayLines);
    const dot = new THREE.PointsMaterial({ color: hex(COLORS.spike), size: 0.06, transparent: true, depthWrite: false });
    this.rayHits = new THREE.Points(new THREE.BufferGeometry(), dot);
    this.rayHits.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(26 * 3), 3));
    this.rayHits.frustumCulled = false;
    this.rayHits.visible = false;
    this.scene.add(this.rayHits);
  }

  // ---------- incoming frames ----------

  push(frame, playback = null) {
    const v = frame.view;
    if (!this.active) this.show(true);
    const key = `${frame.brain.spec}|${frame.brain.seed}|${frame.body.key}`;
    if (key !== this.trailKey || frame.t < this.lastTime || playback?.seek) {
      this.trail = [];
      this.frames = [];
      this.trailKey = key;
    }
    this.lastTime = frame.t;
    const layout = JSON.stringify([v.room, v.boxes, v.cylinders]);
    if (layout !== this.layoutKey) {
      this.layoutKey = layout;
      this._buildRoom(v);
    }

    const entry = {
      at: performance.now(),
      t: frame.t,
      view: v,
      pos: new THREE.Vector3(...v.pos),
      quat: quaternion(v.rot),
      ghostPos: v.ghost ? new THREE.Vector3(...v.ghost.pos) : null,
      ghostQuat: v.ghost ? quaternion(v.ghost.rot) : null,
    };
    if (playback) {
      // The replay clock already identifies the two measured poses. Do not
      // interpolate again using the live stream's network delay.
      this.frames = [];
      const { next, fraction } = playback;
      if (next && fraction > 0) {
        entry.pos.lerp(new THREE.Vector3(...next.pos), fraction);
        entry.quat.slerp(quaternion(next.rot), fraction);
      }
    }
    const last = this.frames[this.frames.length - 1];
    if (last && (last.view.down !== v.down || last.pos.distanceTo(entry.pos) > 1)) this.frames = []; // a jump: don't blend
    this.frames.push(entry);
    if (this.frames.length > BUFFER) this.frames.shift();
    if (!this.placed) {
      this.placed = true;
      this.drone.group.position.copy(entry.pos);
      this.setMode(this.mode); // put the camera where the mode wants it, now that the drone is known
    }

    if (v.down && !this.wasDown) {
      this.flash.classList.remove("is-flashing");
      void this.flash.offsetWidth; // restart the animation
      this.flash.classList.add("is-flashing");
    }
    if (!v.down && this.wasDown) this.trail = [];
    this.wasDown = v.down;
    if (!v.down) {
      this.trail.push([entry.pos.x, entry.pos.y, entry.pos.z, frame.t, entry.at]);
      while (this.trail.length > TRAIL_MAX || (this.trail.length && this.trail[0][3] < frame.t - TRAIL_SECONDS)) this.trail.shift();
    }

    this.hudValues.reached.textContent = v.reached;
    this.hudValues.crashes.textContent = v.crashes;
    this.hudValues.air.textContent = v.down ? "down" : clock(v.air);
    this.hudValues.longest.textContent = clock(v.longest);
    this.hudValues.crashes.parentElement.classList.toggle("is-bad", v.down);
    this.banner.hidden = !v.down;
  }

  show(on) {
    this.active = on;
    this.canvas.hidden = !on;
    for (const node of this.overlay) node.hidden = !on;
    if (on) {
      this.banner.hidden = true;
      requestAnimationFrame(this.loop);
    }
  }

  hide() {
    if (this.active) this.show(false);
  }

  // ---------- drawing ----------

  // The frame pair around `now - DELAY` and how far between them we are.
  _sample() {
    const frames = this.frames;
    if (!frames.length) return null;
    const when = performance.now() - DELAY;
    let a = frames[0];
    let b = frames[0];
    for (let i = 1; i < frames.length; i++) {
      if (frames[i].at > when) {
        b = frames[i];
        a = frames[i - 1];
        break;
      }
      a = b = frames[i];
    }
    const span = b.at - a.at;
    const k = span > 0 ? Math.min(1, Math.max(0, (when - a.at) / span)) : 1;
    return { a, b, k };
  }

  loop() {
    if (!this.active) return;
    requestAnimationFrame(this.loop);
    this._resize();
    const s = this._sample();
    if (s) this._draw(s);
    this.controls.update();
    // Haze starts a little beyond what the camera looks at, however far it is zoomed out.
    const distance = this.camera.position.distanceTo(this.controls.target);
    this.scene.fog.near = distance + 3;
    this.scene.fog.far = distance + 20;
    this.composer.render();
  }

  _resize() {
    const w = this.stage.clientWidth;
    const h = this.stage.clientHeight;
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.renderer.setSize(w, h, false);
    this.composer.setSize(w, h);
    this.camera.aspect = w / Math.max(h, 1);
    this.camera.updateProjectionMatrix();
  }

  _draw({ a, b, k }) {
    const v = b.view;
    const time = performance.now() / 1000;
    const pos = a.pos.clone().lerp(b.pos, k);
    const quat = a.quat.clone().slerp(b.quat, k);

    // Follow: move the camera with the drone, keeping whatever angle the user orbited to.
    if (this.mode === "follow") {
      const shift = pos.clone().sub(this.controls.target);
      this.controls.target.add(shift);
      this.camera.position.add(shift);
    }

    const drone = this.drone;
    drone.group.position.copy(pos);
    drone.group.quaternion.copy(quat);
    const down = v.down;
    drone.shell.color.set(down ? COLORS.danger : COLORS.body);
    drone.shell.emissive.set(down ? COLORS.danger : "#000000");
    drone.shell.emissiveIntensity = down ? 0.35 + 0.25 * Math.sin(time * 10) : 0;
    v.thrust.forEach((_, i) => {
      const thrust = a.view.thrust[i] + (v.thrust[i] - a.view.thrust[i]) * k; // 0 (off) .. 1 (full)
      const { disc, wash } = drone.rotors[i];
      const weak = v.weak === i;
      disc.material.color.set(weak ? COLORS.danger : COLORS.accent).lerp(hex(COLORS.spike), Math.min(1, thrust * 1.4));
      disc.material.emissive.copy(disc.material.color);
      disc.material.emissiveIntensity = 0.25 + 3.5 * thrust * thrust;
      wash.scale.set(1, 0.03 + 0.3 * thrust, 1);
      wash.position.z = -wash.scale.y / 2;
      wash.visible = !down && thrust > 0.02;
    });

    const lift = Math.max(pos.z, 0);
    this.droneShadow.position.set(pos.x, pos.y, 0.004);
    this.droneShadow.scale.setScalar(0.35 + 0.12 * lift);
    this.droneShadow.material.opacity = 0.55 / (1 + 0.35 * lift);
    this.dronePole.position.copy(pos);
    this.dronePole.scale.set(1, 1, Math.max(lift, 0.001));

    // The ball: a slow pulse, and a halo that fills up while the drone holds still at it.
    const [tx, ty, tz] = v.target;
    this.target.group.position.set(tx, ty, tz);
    const pulse = 1 + 0.12 * Math.sin(time * 3);
    this.target.glow.scale.setScalar(0.9 * pulse);
    this.target.zone.material.opacity = 0.035 + 0.1 * Math.min(1, v.near);
    this.targetShadow.position.set(tx, ty, 0.004);
    this.targetPole.position.set(tx, ty, tz);
    this.targetPole.scale.set(1, 1, tz);

    // The expert's ghost.
    const ghost = this.ghost;
    ghost.group.visible = this.showGhost && !!b.ghostPos;
    if (ghost.group.visible) {
      const gp = a.ghostPos && b.ghostPos ? a.ghostPos.clone().lerp(b.ghostPos, k) : b.ghostPos;
      const gq = a.ghostQuat && b.ghostQuat ? a.ghostQuat.clone().slerp(b.ghostQuat, k) : b.ghostQuat;
      ghost.group.position.copy(gp);
      ghost.group.quaternion.copy(gq);
      ghost.shell.color.set(v.ghost.down ? COLORS.danger : COLORS.good);
    }

    // Gust: an arrow showing where the wind pushes.
    this.gustArrow.visible = !!v.gust && !down;
    if (v.gust) {
      const push = new THREE.Vector3(...v.gust);
      const size = push.length();
      if (size > 0) {
        this.gustArrow.setDirection(push.clone().normalize());
        this.gustArrow.position.copy(pos).addScaledVector(push, -0.6 / size);
      }
    }

    this._drawTrail(pos);
    this._drawRays(v, pos, quat);
  }

  _drawTrail(pos) {
    const position = this.trailLine.geometry.attributes.position;
    const color = this.trailLine.geometry.attributes.color;
    const when = performance.now() - DELAY;
    const points = this.trail.filter((p) => p[4] <= when);
    const n = points.length;
    const base = hex(COLORS.accent);
    for (let i = 0; i < n; i++) {
      const fade = ((i + 1) / (n + 1)) ** 1.6 * 0.9;
      position.setXYZ(i, points[i][0], points[i][1], points[i][2]);
      color.setXYZ(i, base.r * fade, base.g * fade, base.b * fade);
    }
    const count = this.wasDown ? n : n + 1; // end at the drawn drone, not the newest frame
    if (!this.wasDown) {
      position.setXYZ(n, pos.x, pos.y, pos.z);
      color.setXYZ(n, base.r * 0.9, base.g * 0.9, base.b * 0.9);
    }
    position.needsUpdate = true;
    color.needsUpdate = true;
    this.trailLine.geometry.setDrawRange(0, count >= 2 ? count : 0);
  }

  _drawRays(v, pos, quat) {
    this.rayLines.visible = this.rayHits.visible = this.showRays;
    if (!this.showRays) return;
    const position = this.rayLines.geometry.attributes.position;
    const color = this.rayLines.geometry.attributes.color;
    const hits = this.rayHits.geometry.attributes.position;
    const near = hex(COLORS.spike);
    const far = hex(COLORS.accent);
    const dir = new THREE.Vector3();
    for (let i = 0; i < v.rays.length; i++) {
      dir.set(v.ray_dirs[3 * i], v.ray_dirs[3 * i + 1], v.ray_dirs[3 * i + 2]).applyQuaternion(quat);
      const length = v.rays[i];
      const hit = length < v.range - 1e-3;
      const closeness = hit ? 1 - (length - v.radius) / (v.range - v.radius) : 0;
      const c = hit ? far.clone().lerp(near, closeness).multiplyScalar(0.45 + 1.2 * closeness) : far.clone().multiplyScalar(0.12);
      position.setXYZ(2 * i, pos.x, pos.y, pos.z);
      position.setXYZ(2 * i + 1, pos.x + dir.x * length, pos.y + dir.y * length, pos.z + dir.z * length);
      color.setXYZ(2 * i, c.r * 0.25, c.g * 0.25, c.b * 0.25);
      color.setXYZ(2 * i + 1, c.r, c.g, c.b);
      if (hit) hits.setXYZ(i, pos.x + dir.x * length, pos.y + dir.y * length, pos.z + dir.z * length);
      else hits.setXYZ(i, 0, 0, -100); // out of sight under the floor
    }
    position.needsUpdate = color.needsUpdate = hits.needsUpdate = true;
  }
}
