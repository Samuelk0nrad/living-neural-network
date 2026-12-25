// Meshes are display geometry. The pose comes exclusively from the simulator.
import * as T from "./vendor/three.bundle.min.js";
import { physical, position, tankBase, tankRadius, tankX, trayHeight } from "./live-core.js";

const TAU = 2 * Math.PI;
const v = (x, y, z) => new T.Vector3(x, y, z);

export function group(parent, x = 0, y = 0, z = 0) {
  const part = new T.Group();
  part.position.set(x, y, z);
  parent.add(part);
  return part;
}

export function mesh(parent, geometry, material, x = 0, y = 0, z = 0) {
  const object = new T.Mesh(geometry, material);
  object.position.set(x, y, z);
  object.castShadow = object.receiveShadow = !material.transparent;
  parent.add(object);
  return object;
}

export function box(parent, mat, size, ...at) {
  return mesh(parent, new T.BoxGeometry(...size), mat, ...at);
}

export function cylinder(parent, mat, radius, height, x = 0, y = 0, z = 0, bottom = radius) {
  const shape = new T.CylinderGeometry(radius, bottom, height, 40).rotateX(Math.PI / 2);
  return mesh(parent, shape, mat, x, y, z);
}

export function hoop(parent, mat, radius, width, x = 0, y = 0, z = 0) {
  return mesh(parent, new T.TorusGeometry(radius, width, 8, 72), mat, x, y, z);
}

export function ball(parent, mat, r, ...at) {
  return mesh(parent, new T.SphereGeometry(r, 24, 16), mat, ...at);
}

function beam(parent, mat, from, to, radius) {
  const a = v(...from),
    b = v(...to),
    axis = b.clone().sub(a);
  const mid = a.lerp(b, 0.5);
  const part = cylinder(parent, mat, radius, axis.length(), ...mid.toArray());
  part.quaternion.setFromUnitVectors(v(0, 0, 1), axis.normalize());
  return part;
}

// A machined link, including the rounded end caps and a small edge bevel.
function link(parent, mat, length, radius, height, z, x = 0) {
  const shape = new T.Shape();
  shape.moveTo(0, -radius);
  shape.lineTo(length, -radius);
  shape.absarc(length, 0, radius, -Math.PI / 2, Math.PI / 2, false);
  shape.lineTo(0, radius);
  shape.absarc(0, 0, radius, Math.PI / 2, (3 * Math.PI) / 2, false);
  const bevel = Math.min(0.009, height / 4, radius / 3);
  const geometry = new T.ExtrudeGeometry(shape, {
    depth: height - 2 * bevel,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 3,
    curveSegments: 12,
  });
  return mesh(parent, geometry, mat, x, 0, z - height / 2 + bevel);
}

const surface = (color, metalness = 0.1, roughness = 0.45) =>
  new T.MeshStandardMaterial({ color, metalness, roughness });
export const plain = (color, opacity = 1) =>
  new T.MeshBasicMaterial({
    color,
    transparent: opacity < 1,
    opacity,
    depthWrite: opacity === 1,
  });

function finishes(ghost) {
  if (ghost) {
    const body = plain(0xadc2ed, 0.22),
      rim = plain(0xcddeff, 0.56);
    return { white: body, steel: body, teal: body, ink: body, light: rim, black: body };
  }
  return {
    white: surface(0xe4eeed, 0.25, 0.31),
    steel: surface(0x698692, 0.65, 0.33),
    ink: surface(0x263e49, 0.48, 0.4),
    black: surface(0x0c1820, 0.18, 0.65),
    teal: surface(0x08a990, 0.29, 0.34),
    light: plain(0x69ffcf),
  };
}

function arm(root, m, ghost) {
  const upper = group(root),
    lower = group(root);
  if (!ghost) {
    cylinder(root, m.ink, 0.137, 0.039, 0, 0, 0.02, 0.153);
    cylinder(root, m.steel, 0.125, 0.012, 0, 0, 0.045);
    cylinder(root, m.white, 0.081, 0.075, 0, 0, 0.088, 0.112);
    cylinder(root, m.ink, 0.083, 0.03, 0, 0, 0.129);
    hoop(root, m.light, 0.085, 0.003, 0, 0, 0.117);
    for (let i = 0; i < 8; i++) {
      const a = (i * TAU) / 8;
      cylinder(root, m.black, 0.006, 0.005, 0.133 * Math.cos(a), 0.133 * Math.sin(a), 0.04);
    }
  }
  function cap(parent, x, z, r) {
    cylinder(parent, m.ink, r, 0.045, x, 0, z);
    cylinder(parent, m.steel, r * 0.92, 0.01, x, 0, z + 0.026);
    cylinder(parent, m.teal, r * 0.83, 0.014, x, 0, z + 0.036);
    hoop(parent, m.light, r * 0.67, r * 0.035, x, 0, z + 0.044);
    if (ghost) return;
    cylinder(parent, m.ink, r * 0.5, 0.012, x, 0, z + 0.045);
    cylinder(parent, m.steel, r * 0.37, 0.014, x, 0, z + 0.05);
    for (let i = 0; i < 3; i++) {
      const a = (i * TAU) / 3;
      cylinder(parent, m.black, r * 0.05, 0.003, x + r * 0.58 * Math.cos(a), r * 0.58 * Math.sin(a), z + 0.044);
    }
  }
  link(upper, m.white, 0.5, 0.066, 0.095, 0.183);
  link(lower, m.white, 0.5, 0.047, 0.07, 0.293);
  if (!ghost) {
    link(upper, m.ink, 0.216, 0.029, 0.009, 0.23, 0.133);
    link(upper, m.teal, 0.201, 0.021, 0.011, 0.233, 0.14);
    link(upper, m.light, 0.104, 0.003, 0.004, 0.24, 0.146);
    for (let i = 0; i < 5; i++) {
      box(upper, m.ink, [0.009, 0.004, 0.028], 0.281 + i * 0.019, -0.075, 0.18);
      box(lower, m.ink, [0.008, 0.033, 0.003], 0.32 + i * 0.014, 0, 0.329);
    }
    link(lower, m.steel, 0.123, 0.019, 0.009, 0.329, 0.13);
    link(lower, m.ink, 0.097, 0.012, 0.008, 0.333, 0.142);
    for (const sign of [-1, 1]) {
      box(lower, m.teal, [0.27, 0.005, 0.014], 0.239, sign * 0.054, 0.295);
    }
    cylinder(upper, m.ink, 0.056, 0.043, 0.5, 0, 0.244);
    hoop(upper, m.light, 0.056, 0.003, 0.5, 0, 0.243);
  }
  cap(upper, 0, 0.239, 0.078);
  cap(lower, 0, 0.339, 0.066);
  cylinder(lower, m.ink, 0.05, 0.128, 0.5, 0, 0.28);
  cylinder(lower, m.teal, 0.044, 0.026, 0.5, 0, 0.35);
  hoop(lower, m.light, 0.039, 0.004, 0.5, 0, 0.364);
  cylinder(lower, m.steel, 0.031, 0.112, 0.5, 0, 0.195);
  cylinder(lower, m.teal, 0.019, 0.058, 0.5, 0, 0.111, 0.011);
  ball(lower, m.light, 0.014, 0.5, 0, 0.08);
  cylinder(lower, plain(ghost ? 0xafc3ff : 0x50ffd1, 0.55), 0.003, 0.073, 0.5, 0, 0.042);
  hoop(lower, m.light, 0.023, 0.002, 0.5, 0, 0.007);
  return (p) => {
    const [x, y] = p.elbow;
    upper.rotation.z = Math.atan2(y, x);
    lower.position.set(x, y, 0);
    lower.rotation.z = Math.atan2(p.hand[1] - y, p.hand[0] - x);
  };
}

function polar(root, m, reach, ghost) {
  if (!ghost) {
    cylinder(root, m.ink, 0.132, 0.125, 0, 0, 0.062, 0.16);
    cylinder(root, m.white, 0.105, 0.06, 0, 0, 0.15);
    hoop(root, m.light, 0.106, 0.004, 0, 0, 0.158);
  }
  link(root, m.ink, reach, 0.076, 0.066, 0.215);
  for (const sign of [-1, 1]) {
    beam(root, m.steel, [0, 0.046 * sign, 0.26], [reach, 0.046 * sign, 0.26], 0.013);
    box(root, m.white, [reach, 0.024, 0.077], reach / 2, sign * 0.078, 0.231);
  }
  cylinder(root, m.teal, 0.092, 0.071, 0, 0, 0.253);
  hoop(root, m.light, 0.072, 0.004, 0, 0, 0.29);
  for (let i = 1; i < 10; i++) box(root, m.steel, [0.006, 0.045, 0.005], (reach * i) / 10, 0, 0.25);
  const slider = group(root);
  box(slider, m.teal, [0.116, 0.205, 0.102], 0, 0, 0.267);
  cylinder(slider, m.ink, 0.052, 0.06, 0, 0, 0.319);
  cylinder(slider, m.light, 0.034, 0.008, 0, 0, 0.35);
  cylinder(slider, m.white, 0.042, 0.105, 0, 0, 0.138);
  ball(slider, m.light, 0.028, 0, 0, 0.071);
  hoop(slider, m.light, 0.032, 0.003, 0, 0, 0.004);
  return (p) => {
    root.rotation.z = Math.atan2(p.hand[1], p.hand[0]);
    slider.position.x = Math.hypot(...p.hand);
  };
}

function rover(root, m, ghost, track) {
  box(root, m.ink, [0.34, 0.31, 0.09], 0, 0, 0.116);
  box(root, m.white, [0.33, 0.29, 0.065], 0, 0, 0.17);
  box(root, m.teal, [0.09, 0.3, 0.068], -0.085, 0, 0.175);
  box(root, m.ink, [0.075, 0.18, 0.056], 0.112, 0, 0.227);
  box(root, m.light, [0.005, 0.144, 0.016], 0.151, 0, 0.228);
  cylinder(root, m.teal, 0.048, 0.02, 0, 0, 0.215);
  hoop(root, m.light, 0.037, 0.004, 0, 0, 0.225);
  for (const s of [-1, 1]) {
    const wheel = group(root, 0, (s * track) / 2, 0.103);
    wheel.rotation.x = (-s * Math.PI) / 2;
    cylinder(wheel, m.black, 0.102, 0.078);
    cylinder(wheel, m.steel, 0.073, 0.015, 0, 0, 0.039);
    cylinder(wheel, m.teal, 0.054, 0.014, 0, 0, 0.054);
    hoop(wheel, m.light, 0.036, 0.003, 0, 0, 0.061);
    if (!ghost)
      for (let n = 0; n < 16; n++) {
        const a = (n * TAU) / 16;
        box(wheel, m.ink, [0.009, 0.015, 0.073], 0.099 * Math.cos(a), 0.099 * Math.sin(a), 0).rotation.z = a;
      }
  }
  return (p) => {
    root.position.set(...p.pos, 0);
    root.rotation.z = p.heading;
  };
}

function tracker(root, m) {
  cylinder(root, m.ink, 0.134, 0.066, 0, 0, 0.047);
  cylinder(root, m.teal, 0.127, 0.025, 0, 0, 0.085);
  hoop(root, m.light, 0.127, 0.005, 0, 0, 0.095);
  cylinder(root, m.white, 0.098, 0.053, 0, 0, 0.122, 0.127);
  cylinder(root, m.ink, 0.073, 0.015, 0, 0, 0.153);
  hoop(root, m.teal, 0.064, 0.007, 0, 0, 0.164);
  cylinder(root, m.light, 0.03, 0.005, 0, 0, 0.164);
  return (p) => root.position.set(...p.puck, 0);
}

function hiddenGoal(root, m, scene) {
  const drive = tracker(group(root), m);
  const passive = scene.passive.map(() => {
    const node = group(root);
    cylinder(node, m.steel, 0.145, 0.09, 0, 0, 0.055);
    hoop(node, m.white, 0.11, 0.006, 0, 0, 0.103);
    return node;
  });
  const links = scene.springs.map(() => cylinder(root, m.white, 0.012, 1));
  const up = v(0, 0, 1);
  return (pose) => {
    drive(pose);
    passive.forEach((node, i) => node.position.set(...pose.passive[i], 0));
    const points = [pose.puck, ...pose.passive];
    links.forEach((rod, i) => {
      const [a, b] = scene.springs[i];
      const start = v(...points[a], 0.06);
      const axis = v(...points[b], 0.06).sub(start);
      rod.position.copy(start).addScaledVector(axis, 0.5);
      rod.scale.z = axis.length();
      rod.quaternion.setFromUnitVectors(up, axis.normalize());
    });
  };
}

// Keep the sphere, goal and trail in the local frame of their own tray.
export function orientTray(object, p) {
  const [pitch, roll] = p.angles;
  object.position.z = trayHeight(p.edge);
  object.rotation.set(roll, pitch, 0, "YXZ");
}

function tray(root, m, ghost, { edge, radius }) {
  const deck = group(root);
  const span = 2 * edge,
    rim = 0.038,
    height = trayHeight(edge);
  if (ghost) {
    // The comparison may tilt *under* the solid tray. Leave its outline and
    // ball readable without drawing a second opaque platform.
    const points = [v(-edge, -edge, 0), v(edge, -edge, 0), v(edge, edge, 0), v(-edge, edge, 0)];
    const wire = new T.LineBasicMaterial({
      color: 0xc1d4ff,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      depthTest: false,
    });
    deck.add(new T.LineLoop(new T.BufferGeometry().setFromPoints(points), wire));
    m.light.depthTest = m.white.depthTest = false;
  } else {
    // Stationary foot and pivot. The playing surface is local z = 0 and
    // the inner faces of the four rails coincide with the collision limits.
    cylinder(root, m.ink, 0.35, 0.07, 0, 0, 0.035, 0.39);
    cylinder(root, m.steel, 0.26, 0.052, 0, 0, 0.096, 0.32);
    hoop(root, m.light, 0.285, 0.006, 0, 0, 0.104);
    cylinder(root, m.ink, 0.12, height - 0.26, 0, 0, height / 2 - 0.01, 0.19);
    ball(root, m.steel, 0.128, 0, 0, height - 0.175);
    cylinder(deck, m.teal, 0.21, 0.108, 0, 0, -0.123, 0.147);
    box(deck, m.ink, [span + 2 * rim, span + 2 * rim, 0.058], 0, 0, -0.047);
    box(deck, surface(0x244654, 0.16, 0.62), [span, span, 0.018], 0, 0, -0.009);
    const grid = [];
    for (let i = -4; i <= 4; i++) {
      const a = (edge * i) / 5;
      grid.push(v(a, -edge, 0.001), v(a, edge, 0.001), v(-edge, a, 0.001), v(edge, a, 0.001));
    }
    const lines = new T.LineBasicMaterial({ color: 0xb9e8ef, transparent: true, opacity: 0.18, depthWrite: false });
    deck.add(new T.LineSegments(new T.BufferGeometry().setFromPoints(grid), lines));
    for (const sign of [-1, 1]) {
      const offset = sign * (edge + rim / 2);
      box(deck, m.white, [span + 2 * rim, rim, 0.083], 0, offset, 0.023);
      box(deck, m.white, [rim, span, 0.083], offset, 0, 0.023);
      box(deck, m.teal, [0.26, rim + 0.002, 0.02], 0, offset, 0.057);
      box(deck, m.teal, [rim + 0.002, 0.26, 0.02], offset, 0, 0.057);
      for (const end of [-1, 1]) cylinder(deck, m.ink, 0.011, 0.004, end * offset, offset, 0.065);
    }
  }
  const sphere = ball(deck, ghost ? m.light : surface(0x23e8b3, 0.17, 0.24), radius);
  const halo = hoop(deck, m.light, radius * 1.15, 0.003);
  const comparisonGoal = ghost ? hoop(deck, m.light, radius * 1.45, 0.003) : null;
  return (p) => {
    orientTray(deck, p);
    sphere.position.set(...p.ball, p.radius);
    halo.position.set(...p.ball, 0.004);
    if (comparisonGoal) comparisonGoal.position.set(...p.target, 0.004);
  };
}

function cart(root, m) {
  box(root, m.ink, [0.6, 0.33, 0.15], 0, 0, 0.153);
  box(root, m.white, [0.57, 0.36, 0.078], 0, 0, 0.213);
  const pin = group(root, 0, 0, 0.25);
  for (const s of [-1, 1]) {
    for (const side of [-1, 1]) {
      const wheel = group(root, s * 0.195, side * 0.16, 0.125);
      wheel.rotation.x = (-side * Math.PI) / 2;
      cylinder(wheel, m.black, 0.087, 0.06);
      cylinder(wheel, m.teal, 0.062, 0.011, 0, 0, 0.035);
    }
  }
  cylinder(pin, m.white, 0.038, 1, 0, 0, 0.5);
  cylinder(pin, m.teal, 0.045, 0.12, 0, 0, 0.885);
  ball(pin, m.light, 0.057, 0, 0, 1);
  cylinder(pin, m.teal, 0.087, 0.38).rotation.x = Math.PI / 2;
  hoop(pin, m.light, 0.057, 0.005, 0, -0.194, 0).rotation.x = Math.PI / 2;
  return (p) => {
    root.position.x = p.x;
    pin.rotation.y = p.angle;
  };
}

// Mount the rail and its supports behind the XZ swing plane. The stops
// constrain the trolley only. Both pendulums can travel past the uprights.
function crane(root, m, ghost, { pivot, limit }) {
  root.name = ghost ? "crane-comparison" : "crane";
  const railHeight = pivot[2] + 0.095;
  if (!ghost) {
    const gantry = group(root, 0, 0.21, 0);
    gantry.name = "gantry";
    const end = limit + 0.19;
    const amber = plain(0xffb565);
    box(gantry, m.ink, [2 * end + 0.13, 0.15, 0.136], 0, 0, railHeight);
    box(gantry, m.steel, [2 * end + 0.16, 0.17, 0.026], 0, 0, railHeight + 0.077);
    box(gantry, m.white, [2 * end, 0.018, 0.034], 0, -0.084, railHeight - 0.047);
    for (let i = -10; i <= 10; i++) {
      const major = i % 5 === 0;
      box(
        gantry,
        major ? m.white : m.steel,
        [0.008, 0.01, major ? 0.047 : 0.022],
        (i * limit) / 10,
        -0.077,
        railHeight + (major ? 0.02 : 0.032),
      );
    }
    for (const sign of [-1, 1]) {
      const x = sign * end;
      box(gantry, m.ink, [0.24, 0.52, 0.048], x, 0, 0.024);
      box(gantry, m.steel, [0.16, 0.24, 0.08], x, 0, 0.088);
      box(gantry, m.steel, [0.095, 0.12, railHeight - 0.18], x, 0, railHeight / 2 + 0.03);
      box(gantry, m.ink, [0.045, 0.008, railHeight - 0.32], x, -0.061, railHeight / 2);
      beam(gantry, m.steel, [x, 0, railHeight - 0.34], [x - sign * 0.27, 0, railHeight - 0.05], 0.027);
      box(gantry, m.teal, [0.125, 0.165, 0.165], x, 0, railHeight);
      box(gantry, amber, [0.019, 0.012, 0.113], sign * limit, -0.096, railHeight);
      for (const y of [-0.18, 0.18]) cylinder(gantry, m.black, 0.015, 0.008, x, y, 0.052);
    }
  }
  const trolley = group(root);
  trolley.name = "trolley";
  box(trolley, m.white, [0.269, 0.143, 0.145], 0, 0.049, 0.097);
  box(trolley, m.teal, [0.205, 0.046, 0.103], 0, 0.014, 0.039);
  if (!ghost) {
    for (const x of [-0.087, 0.087]) {
      cylinder(trolley, m.ink, 0.038, 0.026, x, -0.028, 0.12).rotation.x = Math.PI / 2;
      cylinder(trolley, m.steel, 0.02, 0.009, x, -0.044, 0.12).rotation.x = Math.PI / 2;
    }
    box(trolley, m.light, [0.064, 0.007, 0.016], 0, -0.026, 0.117);
  }
  cylinder(trolley, m.ink, 0.053, 0.104).rotation.x = Math.PI / 2;
  hoop(trolley, m.light, 0.034, 0.006, 0, -0.053, 0).rotation.x = Math.PI / 2;
  const rod = cylinder(root, ghost ? m.light : m.white, 0.015, 1);
  rod.name = "rod";
  const load = group(root);
  load.name = "load";
  ball(load, m.teal, 0.081);
  hoop(load, m.light, 0.081, 0.006).rotation.x = Math.PI / 2;
  if (!ghost) {
    cylinder(load, m.ink, 0.043, 0.02, 0, -0.07, 0).rotation.x = Math.PI / 2;
    cylinder(load, m.light, 0.03, 0.005, 0, -0.081, 0).rotation.x = Math.PI / 2;
  }
  const axis = v(0, 0, 1),
    span = v();
  return (p) => {
    trolley.position.set(...p.pivot);
    load.position.set(...p.load);
    span.subVectors(load.position, trolley.position);
    rod.position.copy(trolley.position).lerp(load.position, 0.5);
    rod.scale.z = span.length();
    rod.quaternion.setFromUnitVectors(axis, span.normalize());
  };
}

// A horizontal axle leaves the whole XZ plane free for the hanging arm.
// The hub is a measured endpoint. Its single bright index shows the phase
// of the rotor in world space, including the motion of the mounting arm.
function reactionWheel(root, m, ghost, { pivot, radius: r }) {
  root.name = ghost ? "wheel-comparison" : "wheel";
  const horizontal = (part) => {
    part.rotation.x = Math.PI / 2;
    return part;
  };
  if (!ghost) {
    const stand = group(root, pivot[0], pivot[1] + 0.145, 0);
    stand.name = "pedestal";
    const h = pivot[2];
    box(stand, m.ink, [0.55, 0.38, 0.048], 0, 0, 0.033);
    box(stand, m.steel, [0.54, 0.37, 0.016], 0, 0, 0.065);
    for (const x of [-0.225, 0.225])
      for (const y of [-0.145, 0.145]) {
        cylinder(stand, m.black, 0.032, 0.013, x, y, 0.0065);
        cylinder(stand, m.white, 0.012, 0.008, x, y, 0.077);
      }
    box(stand, m.ink, [0.088, 0.084, h - 0.07], 0, 0, (h + 0.07) / 2);
    box(stand, m.steel, [0.052, 0.006, h - 0.18], 0, -0.043, (h + 0.06) / 2);
    for (const side of [-1, 1]) {
      beam(stand, m.steel, [side * 0.17, 0, 0.07], [side * 0.035, 0, 0.39], 0.018);
    }
    horizontal(cylinder(stand, m.teal, 0.07, 0.106, 0, 0, h));
    horizontal(cylinder(stand, m.steel, 0.038, 0.12, 0, -0.1, h));
    horizontal(cylinder(root, m.ink, 0.05, 0.029, pivot[0], -0.018, h));
    horizontal(hoop(root, m.light, 0.035, 0.003, pivot[0], -0.033, h));
    horizontal(cylinder(root, m.steel, 0.018, 0.012, pivot[0], -0.034, h));
  }

  const arm = group(root),
    rotor = group(root);
  arm.name = "arm";
  rotor.name = "hub";
  const index = ghost ? plain(0xc9bbff, 0.78) : m.light;
  if (ghost) {
    // Keep an outline and phase indicator visible even as the bodies cross.
    index.depthTest = false;
    box(arm, index, [0.013, 0.01, 1], 0, 0, 0.5);
    horizontal(hoop(rotor, index, r, 0.004));
  } else {
    box(arm, m.white, [0.051, 0.036, 1], 0, 0.049, 0.5);
    box(arm, m.teal, [0.018, 0.005, 0.78], 0, 0.029, 0.5);
    horizontal(cylinder(rotor, m.steel, 0.028, 0.05, 0, 0.045));
    horizontal(cylinder(rotor, m.ink, r, 0.036));
    horizontal(cylinder(rotor, m.teal, r * 0.81, 0.04));
    for (const y of [-0.018, 0.018]) horizontal(hoop(rotor, m.steel, r * 0.94, r * 0.055, 0, y));
    for (let j = 1; j < 6; j++) {
      const a = (j * TAU) / 6;
      horizontal(cylinder(rotor, m.ink, 0.126 * r, 0.042, r * 0.6 * Math.sin(a), 0, r * 0.6 * Math.cos(a)));
    }
    horizontal(cylinder(rotor, m.white, r * 0.285, 0.051));
    horizontal(cylinder(rotor, m.ink, r * 0.166, 0.054));
  }
  box(rotor, index, [r * 0.105, 0.044, r * 0.36], 0, 0, r * 0.49);
  horizontal(cylinder(rotor, index, r * 0.115, 0.048, 0, 0, r * 0.68)).name = "phase";
  return (p) => {
    arm.position.set(...p.pivot);
    rotor.position.set(...p.hub);
    arm.rotation.y = Math.atan2(p.hub[0] - p.pivot[0], p.hub[2] - p.pivot[2]);
    arm.scale.z = arm.position.distanceTo(rotor.position);
    rotor.rotation.y = p.angle + p.rotation;
  };
}

function drone(root, m, quad, span) {
  const rotor = quad ? span : 0.2;
  const radius = quad ? 0.098 : 0.148;
  box(root, m.ink, [0.146, 0.103, 0.067]);
  box(root, m.white, [0.13, 0.098, 0.049], 0, 0, 0.037);
  box(root, m.teal, [0.045, 0.1, 0.056], -0.009, 0, 0.038);
  box(root, m.light, [0.009, 0.064, 0.014], 0.075, 0, 0.012);
  const offsets = quad
    ? [
        [1, -1],
        [1, 1],
        [-1, 1],
        [-1, -1],
      ]
    : [
        [-1, 0],
        [1, 0],
      ];
  const disks = offsets.map(([x, y]) => {
    const base = group(root, x * rotor, y * rotor, 0);
    beam(root, m.steel, [0, 0, 0], [x * rotor, y * rotor, 0], 0.017);
    cylinder(base, m.black, 0.027, 0.047);
    cylinder(base, m.teal, 0.022, 0.029, 0, 0, 0.036);
    hoop(base, m.light, radius, 0.002, 0, 0, 0.057);
    const mat = plain(m.light.color, 0.21);
    cylinder(base, mat, radius, 0.003, 0, 0, 0.054);
    return mat;
  });
  const matrix = new T.Matrix4();
  return (p) => {
    root.position.set(...position(quad ? "quad" : "raw_drone", p));
    if (quad) {
      const a = p.rot;
      matrix.set(a[0], a[1], a[2], 0, a[3], a[4], a[5], 0, a[6], a[7], a[8], 0, 0, 0, 0, 1);
      root.quaternion.setFromRotationMatrix(matrix).normalize();
    } else root.rotation.y = p.tilt;
    disks.forEach((disk, i) => {
      disk.opacity = p.down ? 0.015 : 0.09 + 0.38 * (p.thrust?.[i] ?? 0.38);
    });
  };
}

// The open cylinders are one metre tall. Only the water, set points and
// direction of flow change. Both controllers share the same hardware.
function tanks(root, m, ghost, { areas }) {
  root.name = ghost ? "tanks-comparison" : "tanks";
  if (ghost) {
    const violet = plain(0xc9bbff, 0.94);
    const marks = areas.map((area, i) => {
      const r = tankRadius(area);
      const mark = group(root, tankX(i));
      mark.name = `comparison-${i}`;
      hoop(mark, violet, r + 0.031, 0.006).renderOrder = 4;
      ball(mark, violet, 0.021, (i ? -1 : 1) * (r + 0.031)).renderOrder = 4;
      return mark;
    });
    return (p) => marks.forEach((mark, i) => (mark.position.z = tankBase + p.levels[i]));
  }

  const glass = plain(0xbdeaff, 0.12),
    highlight = plain(0xd7faff, 0.38),
    blue = surface(0x1085aa, 0.16, 0.24),
    surfaceTint = plain(0x50e6da),
    orange = plain(0xffa64c);
  box(root, m.ink, [1.46, 0.59, 0.089], 0, 0, 0.069);
  box(root, m.steel, [1.46, 0.59, 0.019], 0, 0, 0.123);
  for (const x of [-0.65, 0.65])
    for (const y of [-0.23, 0.23]) {
      cylinder(root, m.black, 0.046, 0.026, x, y, 0.013);
      cylinder(root, m.white, 0.013, 0.008, x, y, 0.136);
    }
  const pipe = tankBase + 0.046;
  const ends = areas.map((a, i) => tankX(i) + (i ? -1 : 1) * tankRadius(a));
  beam(root, m.ink, [ends[0], 0, pipe], [ends[1], 0, pipe], 0.039);
  const flow = group(root, 0, -0.042, pipe);
  flow.name = "flow";
  for (const dx of [-0.045, 0, 0.045])
    for (const dz of [-0.019, 0.019]) {
      beam(flow, m.light, [dx - 0.012, 0, dz], [dx + 0.012, 0, 0], 0.005);
    }

  const vessels = areas.map((area, i) => {
    const r = tankRadius(area),
      side = i ? 1 : -1,
      x = ends[i];
    beam(root, m.steel, [x + side * 0.013, 0, pipe], [x - side * 0.062, 0, pipe], 0.051);
    beam(root, m.white, [x - side * 0.039, 0, pipe], [x - side * 0.054, 0, pipe], 0.059);

    const tank = group(root, tankX(i), 0, tankBase);
    cylinder(tank, m.ink, r + 0.031, 0.046, 0, 0, -0.024);
    hoop(tank, m.steel, r + 0.011, 0.012, 0, 0, -0.005);
    hoop(tank, m.white, r + 0.004, 0.011, 0, 0, 1.007);
    const wall = new T.CylinderGeometry(r + 0.006, r + 0.006, 1, 48, 1, true);
    mesh(tank, wall.rotateX(Math.PI / 2), glass, 0, 0, 0.5).renderOrder = 1;
    for (const sign of [-1, 1])
      box(tank, highlight, [0.008, 0.003, 0.984], sign * r * 0.87, -r * 0.55, 0.5).renderOrder = 2;
    for (let j = 1; j < 10; j++) {
      const arc = j === 5 ? 0.55 : 0.31;
      const tick = new T.TorusGeometry(r + 0.009, 0.003, 6, 8, arc);
      tick.rotateZ(-Math.PI / 2 + side * (1.13 - arc / 2) - arc / 2);
      mesh(tank, tick, m.white, 0, 0, j / 10);
    }
    const water = cylinder(tank, blue, r, 1);
    water.name = `water-${i}`;
    const level = cylinder(tank, surfaceTint, r, 0.006);
    level.name = `level-${i}`;
    hoop(level, m.light, r, 0.005);
    const goal = group(tank);
    goal.name = `target-${i}`;
    hoop(goal, orange, r + 0.012, 0.009);
    // The outside pointer remains visible even when the rings coincide.
    cylinder(goal, orange, 0.001, 0.07, side * (r + 0.055), 0, 0, 0.033).rotation.y = (-side * Math.PI) / 2;
    return { water, level, goal };
  });
  return (p) => {
    vessels.forEach(({ water, level, goal }, i) => {
      const h = p.levels[i];
      water.visible = level.visible = h > 0;
      water.scale.z = h;
      water.position.z = h / 2;
      level.position.z = h;
      goal.position.z = p.target[i];
    });
    flow.visible = p.flow !== 0;
    flow.rotation.y = p.flow < 0 ? Math.PI : 0;
  };
}

export function buildBody(parent, name, scene, ghost = false) {
  const root = group(parent);
  const m = finishes(ghost);
  const kind = physical(name);
  if (kind === "arm") return arm(root, m, ghost);
  if (kind === "polar") return polar(root, m, scene.reach, ghost);
  if (kind === "rover") return rover(root, m, ghost, scene.track);
  if (kind === "tracker") return tracker(root, m);
  if (kind === "hidden") return hiddenGoal(root, m, scene);
  if (kind === "tray") return tray(root, m, ghost, scene);
  if (kind === "crane") return crane(root, m, ghost, scene);
  if (kind === "wheel") return reactionWheel(root, m, ghost, scene);
  if (kind === "tanks") return tanks(root, m, ghost, scene);
  if (kind === "cartpole") return cart(root, m);
  return drone(root, m, kind === "quad", scene.arm);
}
