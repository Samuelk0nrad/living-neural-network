// Meshes are display geometry. The pose comes exclusively from the simulator.
import * as T from "./vendor/three.bundle.min.js";
import { physical, position } from "./live-core.js";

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

export function buildBody(parent, name, scene, ghost = false) {
  const root = group(parent);
  const m = finishes(ghost);
  const kind = physical(name);
  if (kind === "arm") return arm(root, m, ghost);
  if (kind === "polar") return polar(root, m, scene.reach, ghost);
  if (kind === "rover") return rover(root, m, ghost, scene.track);
  if (kind === "tracker") return tracker(root, m);
  if (kind === "cartpole") return cart(root, m);
  return drone(root, m, kind === "quad", scene.arm);
}
