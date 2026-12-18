// The 3D view: glowing cell bodies, the fibers between them and the spikes
// travelling along those fibers.

import * as THREE from "./vendor/three.bundle.min.js";

const WORLD = 100; // edge of the cube the unit-cube positions are scaled to
const SPIKE_SLOTS = 4; // spike times remembered per neuron, for pulses still in flight
const FIBER_SEGMENTS = 14;
const WEIGHT_ROW = 1024; // synapse weights live in a texture this many texels wide
const NEVER = -1e9;

// Index 0 is excitatory, 1 is inhibitory.
const COLORS = {
  backgroundInner: "#0b2a52",
  backgroundOuter: "#020611",
  fog: "#040c1c",
  body: ["#0a3f7d", "#3d1773"],
  rim: ["#5ccaff", "#c58bff"],
  hot: ["#ffb24a", "#ff4f8f"],
  fiber: ["#2d8fe6", "#9a5cf5"],
  dustCool: "#6fb8ff",
  dustWarm: "#ffc98a",
};

const color = (hex) => new THREE.Color(hex);
const colorPair = (pair) => pair.map(color);

const FOG_GLSL = /* glsl */ `
  uniform vec2 uFog; // view depth where the haze starts and where it is complete
  float haze(float depth) { return 0.94 * smoothstep(uFog.x, uFog.y, depth); }
`;

const SOMA_VERTEX = /* glsl */ `
  attribute vec3 iPos;
  attribute vec3 iMeta;  // 0 excitatory / 1 inhibitory, random seed, radius scale
  attribute vec2 iState; // membrane potential (0 reset .. 1 threshold), spike glow
  uniform float uSize, uTime, uSelected, uHovered;
  varying vec3 vNormal, vViewPos;
  varying vec2 vState;
  varying float vKind, vPicked;

  void main() {
    float seed = iMeta.y;
    vec3 dir = normalize(position);

    // A few soft lumps so the cell bodies are not perfect spheres.
    vec3 freq = vec3(3.3, 2.9, 3.7);
    vec3 phase = seed * vec3(19.0, 31.0, 11.0);
    vec3 s = sin(dir * freq + phase), c = cos(dir * freq + phase);
    float lump = s.x * s.y * s.z;
    vec3 grad = freq * vec3(c.x * s.y * s.z, s.x * c.y * s.z, s.x * s.y * c.z);
    vec3 normal = normalize(dir - 0.11 * (grad - dir * dot(grad, dir)));

    float id = float(gl_InstanceID);
    vPicked = max(float(id == uSelected), 0.5 * float(id == uHovered));
    float breathe = 0.04 * sin(uTime * (0.7 + seed) + seed * 50.0);
    float radius = uSize * iMeta.z * (1.0 + 0.11 * lump + breathe)
      * (1.0 + 0.32 * iState.y + 0.3 * vPicked);

    vec4 mv = modelViewMatrix * vec4(iPos + dir * radius, 1.0);
    vNormal = normalMatrix * normal;
    vViewPos = mv.xyz;
    vKind = iMeta.x;
    vState = iState;
    gl_Position = projectionMatrix * mv;
  }
`;

const SOMA_FRAGMENT = /* glsl */ `
  uniform vec3 uBody[2], uRim[2], uHot[2], uFogColor;
  uniform float uShowPotential;
  varying vec3 vNormal, vViewPos;
  varying vec2 vState;
  varying float vKind, vPicked;
  ${FOG_GLSL}

  void main() {
    vec3 n = normalize(vNormal);
    float facing = clamp(dot(n, normalize(-vViewPos)), 0.0, 1.0);
    float fresnel = pow(1.0 - facing, 2.2);
    vec3 body = mix(uBody[0], uBody[1], vKind);
    vec3 rim = mix(uRim[0], uRim[1], vKind);
    vec3 hot = mix(uHot[0], uHot[1], vKind);

    float charge = uShowPotential * clamp(vState.x, 0.0, 1.0);

    // Translucent cell: dark interior, bright membrane at the silhouette.
    vec3 col = body * (0.2 + 0.4 * facing);
    col += rim * fresnel * 0.8;
    // The nucleus brightens as the potential climbs towards threshold ...
    col += mix(body, rim, 0.45) * pow(facing, 5.0) * charge * charge * charge * 0.9;
    // ... and the spike itself is far brighter than white, so it blooms.
    col += hot * vState.y * (0.8 + 6.0 * pow(facing, 2.4));
    col += vec3(0.75, 0.9, 1.0) * vPicked * (0.2 + fresnel);

    col = mix(col, uFogColor, haze(-vViewPos.z));
    gl_FragColor = vec4(col, 1.0);
  }
`;

const FIBER_VERTEX = /* glsl */ `
  attribute vec3 aTangent;
  attribute vec3 aInfo;  // position along the fiber 0..1, ribbon side -1/+1, source neuron
  attribute vec3 aStyle; // 0 excitatory / 1 inhibitory source, brightness boost, synapse
  uniform sampler2D uAges; // per neuron: ms since each of its last spikes
  uniform sampler2D uWeights; // per synapse: strength relative to the start
  uniform float uWidth, uFlare, uPixel, uWeightContrast;
  varying float vAlong, vSide, vKind, vBoost, vThin, vHaze, vStrength;
  varying vec4 vAges;
  ${FOG_GLSL}

  void main() {
    float along = aInfo.x;
    // Learned strength: 1 as wired, 0 for a synapse STDP has erased. Contrast
    // exaggerates the change around 1 so slow learning is visible.
    int synapse = int(aStyle.z + 0.5);
    float weight = texelFetch(uWeights, ivec2(synapse % ${WEIGHT_ROW}, synapse / ${WEIGHT_ROW}), 0).r;
    float strength = clamp(1.0 + (weight - 1.0) * uWeightContrast, 0.0, 3.0);
    if (weight <= 0.0) strength = 0.0;
    vStrength = strength;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vec3 tangent = normalize((modelViewMatrix * vec4(aTangent, 0.0)).xyz);
    vec3 across = normalize(cross(tangent, mv.xyz)); // ribbon always faces the camera

    // Thick where it leaves the cell body, thin at the far end.
    float width = uWidth * (mix(1.0, 0.38, along) + uFlare * exp(-along * 13.0));
    width *= 0.3 + 0.7 * strength;
    // Never thinner than about a pixel: fade it instead, or distant fibers shimmer.
    float minWidth = 0.65 * uPixel * -mv.z;
    vThin = min(1.0, width / minWidth);
    mv.xyz += across * aInfo.y * max(width, minWidth);

    vAlong = along;
    vSide = aInfo.y;
    vKind = aStyle.x;
    vBoost = aStyle.y;
    vHaze = haze(-mv.z);
    vAges = texelFetch(uAges, ivec2(int(aInfo.z + 0.5), 0), 0);
    gl_Position = projectionMatrix * mv;
  }
`;

const FIBER_FRAGMENT = /* glsl */ `
  uniform vec3 uFiber[2], uHot[2];
  uniform float uBase, uDelay, uTail;
  varying float vAlong, vSide, vKind, vBoost, vThin, vHaze, vStrength;
  varying vec4 vAges;

  // A spike that left the cell body 'age' ms ago is at age / uDelay along the
  // fiber. Bright head, glow fading behind it.
  float pulse(float age) {
    float behind = age / uDelay - vAlong;
    return behind < 0.0 ? exp(-behind * behind * 220.0) : exp(-behind * uTail);
  }

  void main() {
    float edge = 1.0 - abs(vSide);
    float profile = edge * edge * (3.0 - 2.0 * edge);
    float lit = max(max(pulse(vAges.x), pulse(vAges.y)), max(pulse(vAges.z), pulse(vAges.w)));

    vec3 col = mix(uFiber[0], uFiber[1], vKind) * uBase * (0.55 + 0.45 * (1.0 - vAlong));
    col *= 0.15 + 0.85 * vStrength; // weak synapses dim, strong ones glow
    col += mix(uHot[0], uHot[1], vKind) * lit * 3.2 * min(0.25 + 0.75 * vStrength, 1.6);
    gl_FragColor = vec4(col * profile * vThin * vBoost * (1.0 - vHaze), 1.0);
  }
`;

const BACKGROUND_VERTEX = /* glsl */ `
  varying vec2 vScreen;
  void main() {
    vScreen = position.xy;
    gl_Position = vec4(position.xy, 1.0, 1.0);
  }
`;

const BACKGROUND_FRAGMENT = /* glsl */ `
  uniform vec3 uInner, uOuter;
  uniform vec2 uCenter;
  uniform float uAspect, uTime;
  varying vec2 vScreen;

  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }

  void main() {
    vec2 p = (vScreen - uCenter) * vec2(uAspect, 1.0);
    float r = length(p);
    float clouds = noise(p * 1.6 + uTime * 0.013) * 0.6 + noise(p * 3.7 - uTime * 0.02) * 0.4;
    vec3 col = mix(uInner, uOuter, smoothstep(0.0, 1.35, r + 0.3 * (clouds - 0.5)));
    col += (hash(gl_FragCoord.xy) - 0.5) / 255.0; // hide banding in the dark gradient
    gl_FragColor = vec4(col, 1.0);
  }
`;

const DUST_VERTEX = /* glsl */ `
  attribute vec3 aRand; // size, phase, warmth
  uniform float uTime, uScale;
  varying float vAlpha, vWarm;
  ${FOG_GLSL}

  void main() {
    vec3 drift = vec3(
      sin(uTime * 0.11 + aRand.y * 6.3),
      cos(uTime * 0.09 + aRand.y * 12.1),
      sin(uTime * 0.07 + aRand.y * 20.3));
    vec4 mv = modelViewMatrix * vec4(position + 4.0 * drift, 1.0);
    float depth = -mv.z;
    float radius = 0.35 + 1.9 * aRand.x * aRand.x;
    gl_PointSize = clamp(2.0 * radius * uScale / depth, 1.5, 110.0);
    vAlpha = (1.0 - haze(depth)) * smoothstep(3.0, 26.0, depth) * (0.35 + 0.65 * aRand.x);
    vWarm = step(0.86, aRand.z);
    gl_Position = projectionMatrix * mv;
  }
`;

const DUST_FRAGMENT = /* glsl */ `
  uniform vec3 uCool, uWarm;
  varying float vAlpha, vWarm;

  void main() {
    float r = length(gl_PointCoord * 2.0 - 1.0);
    // Out-of-focus disc: soft edge, slightly brighter towards the rim.
    float disc = smoothstep(1.0, 0.8, r) * (0.5 + 0.5 * smoothstep(0.4, 0.95, r));
    gl_FragColor = vec4(mix(uCool, uWarm, vWarm) * disc * vAlpha * 0.11, 1.0);
  }
`;

const BILLBOARD_VERTEX = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv * 2.0 - 1.0;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

// Thin ring around the selected neuron.
const RING_FRAGMENT = /* glsl */ `
  uniform float uTime;
  varying vec2 vUv;
  void main() {
    float r = length(vUv);
    float ring = smoothstep(0.035, 0.0, abs(r - 0.86));
    gl_FragColor = vec4(vec3(0.75, 0.92, 1.0) * ring * (0.75 + 0.25 * sin(uTime * 3.0)), 1.0);
  }
`;

// Expanding shell that shows where a stimulus was injected.
const SHELL_VERTEX = /* glsl */ `
  varying float vFacing;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vFacing = abs(dot(normalize(normalMatrix * normal), normalize(-mv.xyz)));
    gl_Position = projectionMatrix * mv;
  }
`;

const SHELL_FRAGMENT = /* glsl */ `
  uniform float uOpacity;
  varying float vFacing;
  void main() {
    gl_FragColor = vec4(vec3(1.0, 0.8, 0.5) * pow(1.0 - vFacing, 4.0) * uOpacity, 1.0);
  }
`;

function mulberry32(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const additive = { blending: THREE.AdditiveBlending, transparent: true, depthWrite: false };

// A set of curved ribbons, one per synapse shown. `links` is a flat list of
// [source, target, brightness, synapse number, ...]; spikes travel from
// source to target.
class Fibers {
  constructor(material) {
    this.mesh = new THREE.Mesh(new THREE.BufferGeometry(), material);
    this.mesh.frustumCulled = false;
  }

  build(world, inhibitory, links) {
    const count = links.length / 4;
    const points = FIBER_SEGMENTS + 1;
    const position = new Float32Array(count * points * 6);
    const tangent = new Float32Array(count * points * 6);
    const info = new Float32Array(count * points * 6);
    const style = new Float32Array(count * points * 6);
    const index = new Uint32Array(count * FIBER_SEGMENTS * 6);

    for (let f = 0; f < count; f++) {
      const src = links[4 * f];
      const dst = links[4 * f + 1];
      const a = [world[3 * src], world[3 * src + 1], world[3 * src + 2]];
      const b = [world[3 * dst], world[3 * dst + 1], world[3 * dst + 2]];
      const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
      const length = Math.hypot(d[0], d[1], d[2]) || 1;
      const random = mulberry32(src * 65537 + dst);

      // u and w span the plane perpendicular to the straight line a -> b.
      const helper = Math.abs(d[0]) < 0.9 * length ? [1, 0, 0] : [0, 1, 0];
      const u = normalized(cross(d, helper));
      const w = normalized(cross(d, u));
      // Two control points bowed off that line make each fiber an organic curve.
      const angle1 = random() * Math.PI * 2;
      const angle2 = angle1 + (random() - 0.5) * 2.6;
      const bow1 = length * (0.1 + 0.2 * random());
      const bow2 = length * (0.1 + 0.2 * random());
      const c1 = [0, 0, 0];
      const c2 = [0, 0, 0];
      for (let k = 0; k < 3; k++) {
        c1[k] = a[k] + d[k] * 0.3 + (u[k] * Math.cos(angle1) + w[k] * Math.sin(angle1)) * bow1;
        c2[k] = a[k] + d[k] * 0.7 + (u[k] * Math.cos(angle2) + w[k] * Math.sin(angle2)) * bow2;
      }
      const kind = inhibitory[src];
      const boost = links[4 * f + 2];
      const synapse = links[4 * f + 3];

      for (let p = 0; p < points; p++) {
        const s = p / FIBER_SEGMENTS;
        const r = 1 - s;
        for (let side = 0; side < 2; side++) {
          const vertex = (f * points + p) * 2 + side;
          for (let k = 0; k < 3; k++) {
            position[vertex * 3 + k] =
              r * r * r * a[k] + 3 * r * r * s * c1[k] + 3 * r * s * s * c2[k] + s * s * s * b[k];
            tangent[vertex * 3 + k] =
              3 * r * r * (c1[k] - a[k]) + 6 * r * s * (c2[k] - c1[k]) + 3 * s * s * (b[k] - c2[k]);
          }
          info.set([s, side * 2 - 1, src], vertex * 3);
          style.set([kind, boost, synapse], vertex * 3);
        }
      }
      for (let p = 0; p < FIBER_SEGMENTS; p++) {
        const v = (f * points + p) * 2;
        index.set([v, v + 1, v + 2, v + 1, v + 3, v + 2], (f * FIBER_SEGMENTS + p) * 6);
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
    geometry.setAttribute("aTangent", new THREE.BufferAttribute(tangent, 3));
    geometry.setAttribute("aInfo", new THREE.BufferAttribute(info, 3));
    geometry.setAttribute("aStyle", new THREE.BufferAttribute(style, 3));
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
    this.mesh.geometry.dispose();
    this.mesh.geometry = geometry;
  }
}

function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function normalized(v) {
  const length = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / length, v[1] / length, v[2] / length];
}

export class Scene3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.view = null;
    this.topology = null;
    this.selected = null;
    this.insets = { right: 0, bottom: 0 };
    this.speed = 10;
    this.hovering = false;
    this.shells = [];

    this.renderer = new THREE.WebGLRenderer({ canvas, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(42, 1, 1, 1500);
    this.camera.position.set(78, 44, 135);

    this.controls = new THREE.OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 10;
    this.controls.maxDistance = 520;
    this.controls.autoRotateSpeed = 0.4;

    // Render in HDR so spikes can be brighter than white and bloom.
    const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new THREE.EffectComposer(this.renderer, target);
    this.composer.setPixelRatio(this.renderer.getPixelRatio());
    this.composer.addPass(new THREE.RenderPass(this.scene, this.camera));
    this.bloom = new THREE.UnrealBloomPass(new THREE.Vector2(1, 1), 0.8, 0.6, 0.5);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new THREE.OutputPass());

    this.uTime = { value: 0 };
    this.uFog = { value: new THREE.Vector2(100, 300) };
    this.uAges = { value: null };
    this.uPixel = { value: 0.001 };
    this.uDelay = { value: 1.5 };
    this.uTail = { value: 1.0 };
    this.uFiberWidth = { value: 0.11 };
    this.uWeights = { value: null };
    this.uWeightContrast = { value: 1 };

    this._addBackground();
    this._addDust();

    this.somaMaterial = new THREE.ShaderMaterial({
      vertexShader: SOMA_VERTEX,
      fragmentShader: SOMA_FRAGMENT,
      uniforms: {
        uTime: this.uTime,
        uFog: this.uFog,
        uFogColor: { value: color(COLORS.fog) },
        uBody: { value: colorPair(COLORS.body) },
        uRim: { value: colorPair(COLORS.rim) },
        uHot: { value: colorPair(COLORS.hot) },
        uSize: { value: 0.9 },
        uShowPotential: { value: 1 },
        uSelected: { value: -1 },
        uHovered: { value: -1 },
      },
    });
    this.somas = null;

    this.fibers = new Fibers(this._fiberMaterial(0.5, 1.9));
    // All synapses of the selected neuron: no flare at the cell body, or a
    // few hundred of them would bury it in light.
    this.selectionFibers = new Fibers(this._fiberMaterial(0.8, 0));
    this.selectionFibers.mesh.visible = false;
    this.scene.add(this.fibers.mesh, this.selectionFibers.mesh);

    this.ring = new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      new THREE.ShaderMaterial({
        vertexShader: BILLBOARD_VERTEX,
        fragmentShader: RING_FRAGMENT,
        uniforms: { uTime: this.uTime },
        depthTest: false,
        ...additive,
      }),
    );
    this.ring.visible = false;
    this.ring.renderOrder = 5;
    this.scene.add(this.ring);

    this.shellGeometry = new THREE.IcosahedronGeometry(1, 5);
    this.resize();
  }

  _fiberMaterial(base, flare) {
    return new THREE.ShaderMaterial({
      vertexShader: FIBER_VERTEX,
      fragmentShader: FIBER_FRAGMENT,
      uniforms: {
        uFog: this.uFog,
        uAges: this.uAges,
        uPixel: this.uPixel,
        uDelay: this.uDelay,
        uTail: this.uTail,
        uWidth: this.uFiberWidth,
        uWeights: this.uWeights,
        uWeightContrast: this.uWeightContrast,
        uBase: { value: base },
        uFlare: { value: flare },
        uFiber: { value: colorPair(COLORS.fiber) },
        uHot: { value: colorPair(COLORS.hot) },
      },
      side: THREE.DoubleSide,
      ...additive,
    });
  }

  _addBackground() {
    this.background = new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      new THREE.ShaderMaterial({
        vertexShader: BACKGROUND_VERTEX,
        fragmentShader: BACKGROUND_FRAGMENT,
        uniforms: {
          uTime: this.uTime,
          uInner: { value: color(COLORS.backgroundInner) },
          uOuter: { value: color(COLORS.backgroundOuter) },
          uCenter: { value: new THREE.Vector2() },
          uAspect: { value: 1 },
        },
        depthTest: false,
        depthWrite: false,
      }),
    );
    this.background.frustumCulled = false;
    this.background.renderOrder = -10;
    this.scene.add(this.background);
  }

  _addDust() {
    const count = 520;
    const random = mulberry32(7);
    const position = new Float32Array(count * 3);
    const rand = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      // uniform inside a sphere well larger than the network
      const radius = 170 * Math.cbrt(random());
      const cosTheta = random() * 2 - 1;
      const sinTheta = Math.sqrt(1 - cosTheta * cosTheta);
      const phi = random() * Math.PI * 2;
      position.set(
        [radius * sinTheta * Math.cos(phi), radius * cosTheta, radius * sinTheta * Math.sin(phi)],
        i * 3,
      );
      rand.set([random(), random(), random()], i * 3);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
    geometry.setAttribute("aRand", new THREE.BufferAttribute(rand, 3));
    this.uDustScale = { value: 1 };
    this.dust = new THREE.Points(
      geometry,
      new THREE.ShaderMaterial({
        vertexShader: DUST_VERTEX,
        fragmentShader: DUST_FRAGMENT,
        uniforms: {
          uTime: this.uTime,
          uFog: this.uFog,
          uScale: this.uDustScale,
          uCool: { value: color(COLORS.dustCool) },
          uWarm: { value: color(COLORS.dustWarm) },
        },
        ...additive,
      }),
    );
    this.dust.frustumCulled = false;
    this.scene.add(this.dust);
  }

  // ---- data ----

  setTopology(topology) {
    this.topology = topology;
    const { n, pos, inhibitory } = topology;

    this.world = new Float32Array(n * 3);
    for (let i = 0; i < n * 3; i++) this.world[i] = (pos[i] - 0.5) * WORLD;

    const meta = new Float32Array(n * 3);
    this.radiusScale = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const random = mulberry32(i + 1);
      const seed = random();
      // inhibitory interneurons are drawn a little smaller
      this.radiusScale[i] = inhibitory[i] ? 0.7 + 0.2 * random() : 0.88 + 0.36 * random();
      meta.set([inhibitory[i], seed, this.radiusScale[i]], i * 3);
    }
    this.state = new Float32Array(n * 2);
    this.stateAttribute = new THREE.InstancedBufferAttribute(this.state, 2);
    this.stateAttribute.setUsage(THREE.DynamicDrawUsage);

    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute("position", new THREE.IcosahedronGeometry(1, 4).getAttribute("position"));
    geometry.setAttribute("iPos", new THREE.InstancedBufferAttribute(this.world, 3));
    geometry.setAttribute("iMeta", new THREE.InstancedBufferAttribute(meta, 3));
    geometry.setAttribute("iState", this.stateAttribute);
    geometry.instanceCount = n;
    if (this.somas) {
      this.scene.remove(this.somas);
      this.somas.geometry.dispose();
    }
    this.somas = new THREE.Mesh(geometry, this.somaMaterial);
    this.somas.frustumCulled = false;
    this.scene.add(this.somas);

    this.spikeTimes = new Float64Array(n * SPIKE_SLOTS).fill(NEVER);
    this.spikeSlot = new Uint8Array(n);
    this.ages = new Float32Array(n * SPIKE_SLOTS);
    this.uAges.value?.dispose();
    this.uAges.value = new THREE.DataTexture(this.ages, n, 1, THREE.RGBAFormat, THREE.FloatType);

    // Every synapse starts at its wired strength until the server sends weights.
    const rows = Math.max(1, Math.ceil(topology.synapses / WEIGHT_ROW));
    this.weights = new Float32Array(rows * WEIGHT_ROW).fill(1);
    this.uWeights.value?.dispose();
    this.uWeights.value = new THREE.DataTexture(this.weights, WEIGHT_ROW, rows, THREE.RedFormat, THREE.FloatType);
    this.uWeights.value.needsUpdate = true;

    // Every neuron's targets in a fixed random order: showing k fibers per
    // neuron then means "the first k", so the slider adds and removes fibers
    // without reshuffling the rest. Synapse numbers are shuffled alongside.
    this.shuffledTargets = topology.outTargets.slice();
    this.shuffledSynapses = topology.outSynapse.slice();
    for (let j = 0; j < n; j++) {
      const random = mulberry32(j * 7919 + 13);
      const start = topology.outStart[j];
      for (let k = topology.outStart[j + 1] - start - 1; k > 0; k--) {
        const swap = Math.floor(random() * (k + 1));
        const tmp = this.shuffledTargets[start + k];
        this.shuffledTargets[start + k] = this.shuffledTargets[start + swap];
        this.shuffledTargets[start + swap] = tmp;
        const synapse = this.shuffledSynapses[start + k];
        this.shuffledSynapses[start + k] = this.shuffledSynapses[start + swap];
        this.shuffledSynapses[start + swap] = synapse;
      }
    }

    this._buildFibers();
    this.setSelected(null);
    this.setHovered(null);
  }

  _distance(a, b) {
    const p = this.topology.pos;
    return Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]);
  }

  _buildFibers() {
    if (!this.topology || !this.view) return;
    const { n, outStart, inhibitory } = this.topology;
    const links = [];
    for (let j = 0; j < n; j++) {
      let shown = 0;
      for (let k = outStart[j]; k < outStart[j + 1] && shown < this.view.fibersPerNeuron; k++) {
        const target = this.shuffledTargets[k];
        if (this._distance(j, target) > this.view.fiberLength) continue;
        links.push(j, target, 1, this.shuffledSynapses[k]);
        shown++;
      }
    }
    this.fibers.build(this.world, inhibitory, links);
  }

  setView(view, changed) {
    this.view = view;
    this.somaMaterial.uniforms.uSize.value = 0.9 * view.neuronSize;
    this.somaMaterial.uniforms.uShowPotential.value = view.showPotential ? 1 : 0;
    this.fibers.mesh.material.uniforms.uBase.value = 0.5 * view.fiberBrightness;
    this.uWeightContrast.value = view.weightContrast;
    this.bloom.strength = 0.8 * view.bloom;
    this.controls.autoRotate = view.autoRotate && !this.hovering;
    this.dust.visible = view.dust;
    if (!changed || changed === "fibersPerNeuron" || changed === "fiberLength") this._buildFibers();
    if (this.selected !== null) this._placeRing();
  }

  setTiming(delayMs, speed) {
    this.uDelay.value = delayMs;
    if (speed <= 0) return; // paused: keep everything as it was
    this.speed = speed; // simulated ms per real second
    // The glow behind a pulse fades over ~0.12 s of real time: a short comet
    // in slow motion, longer trails as the simulation speeds up. It never
    // outlasts 4 simulated ms though, or fast runs would light every fiber.
    this.uTail.value = Math.min(Math.max(delayMs / (speed * 0.12), delayMs / 4), 80);
  }

  // Strength of every synapse relative to the start, in topology order.
  setWeights(strength) {
    if (!this.topology || strength.length !== this.topology.synapses) return;
    this.weights.set(strength);
    this.uWeights.value.needsUpdate = true;
  }

  spike(neuron, t) {
    this.spikeTimes[neuron * SPIKE_SLOTS + this.spikeSlot[neuron]] = t;
    this.spikeSlot[neuron] = (this.spikeSlot[neuron] + 1) % SPIKE_SLOTS;
    this.state[neuron * 2 + 1] = 1;
  }

  clearActivity() {
    if (!this.topology) return;
    this.spikeTimes.fill(NEVER);
    for (let i = 0; i < this.topology.n; i++) this.state[i * 2 + 1] = 0;
  }

  setPotential(neuron, value) {
    this.state[neuron * 2] = value;
  }

  // ---- interaction ----

  setSelected(neuron) {
    this.selected = neuron;
    this.somaMaterial.uniforms.uSelected.value = neuron ?? -1;
    this.ring.visible = neuron !== null;
    this.selectionFibers.mesh.visible = neuron !== null;
    if (neuron === null) return;
    const { outStart, outTargets, outSynapse, inStart, inSources, inSynapse, inhibitory } = this.topology;
    const links = [];
    for (let k = outStart[neuron]; k < outStart[neuron + 1]; k++) links.push(neuron, outTargets[k], 1, outSynapse[k]);
    for (let k = inStart[neuron]; k < inStart[neuron + 1]; k++) links.push(inSources[k], neuron, 0.5, inSynapse[k]);
    this.selectionFibers.build(this.world, inhibitory, links);
    this._placeRing();
  }

  _placeRing() {
    const i = this.selected;
    this.ring.position.fromArray(this.world, i * 3);
    this.ring.scale.setScalar(this.somaMaterial.uniforms.uSize.value * this.radiusScale[i] * 3.4);
  }

  setHovered(neuron) {
    this.somaMaterial.uniforms.uHovered.value = neuron ?? -1;
    // hold still while a neuron is under the pointer, so it can be clicked
    this.hovering = neuron !== null;
    this.controls.autoRotate = this.view.autoRotate && !this.hovering;
  }

  // Neuron under a screen position (canvas CSS pixels), or null.
  pick(x, y) {
    if (!this.topology) return null;
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    const m = new THREE.Matrix4()
      .multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse)
      .elements;
    const pixelsPerUnit = (height / 2) * this.camera.projectionMatrix.elements[5];
    const size = this.somaMaterial.uniforms.uSize.value;
    let best = null;
    let bestScore = 0;
    for (let i = 0; i < this.topology.n; i++) {
      const px = this.world[3 * i];
      const py = this.world[3 * i + 1];
      const pz = this.world[3 * i + 2];
      const w = m[3] * px + m[7] * py + m[11] * pz + m[15];
      if (w <= 0.5) continue;
      const sx = ((m[0] * px + m[4] * py + m[8] * pz + m[12]) / w + 1) * 0.5 * width;
      const sy = (1 - (m[1] * px + m[5] * py + m[9] * pz + m[13]) / w) * 0.5 * height;
      // generous target: small distant neurons stay clickable
      const radius = Math.max(9, (1.3 * size * this.radiusScale[i] * pixelsPerUnit) / w);
      const score = Math.hypot(sx - x, sy - y) - radius;
      if (score < bestScore) {
        bestScore = score;
        best = i;
      }
    }
    return best;
  }

  // Flash an expanding shell where a stimulus was injected (radius in unit-cube units).
  showStimulus(neuron, radius) {
    const shell = new THREE.Mesh(
      this.shellGeometry,
      new THREE.ShaderMaterial({
        vertexShader: SHELL_VERTEX,
        fragmentShader: SHELL_FRAGMENT,
        uniforms: { uOpacity: { value: 1 } },
        side: THREE.DoubleSide,
        ...additive,
      }),
    );
    shell.position.fromArray(this.world, neuron * 3);
    shell.userData = { age: 0, radius: Math.max(radius * WORLD, 2.5) };
    this.shells.push(shell);
    this.scene.add(shell);
  }

  // ---- frame ----

  // Panels cover the right and bottom of the canvas; keep the network centered in what is left.
  setInsets(right, bottom) {
    this.insets = { right, bottom };
    this.resize();
  }

  resize() {
    const width = this.canvas.clientWidth || 1;
    const height = this.canvas.clientHeight || 1;
    this.renderer.setSize(width, height, false);
    this.composer.setSize(width, height);
    this.camera.aspect = width / height;
    const { right, bottom } = this.insets;
    this.camera.setViewOffset(width, height, right / 2, bottom / 2, width, height);
    this.background.material.uniforms.uAspect.value = width / height;
    this.background.material.uniforms.uCenter.value.set(-right / width, bottom / height);
    const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const pixelHeight = height * this.renderer.getPixelRatio();
    this.uPixel.value = (2 * tanHalfFov) / pixelHeight; // world units per pixel at depth 1
    this.uDustScale.value = pixelHeight / (2 * tanHalfFov);
  }

  // dt: real seconds since the last frame. t: simulated time shown (ms).
  render(dt, t, running) {
    this.uTime.value += dt;
    this.controls.update(dt);

    const distance = this.camera.position.length();
    this.uFog.value.set(Math.max(distance - 55, 20), distance + 120);

    if (this.topology) {
      const n = this.topology.n;
      if (running) {
        // A spike glows for the afterglow setting, but never longer than
        // 8 simulated ms: at high speed every cell would stay lit otherwise.
        const fade = Math.exp((-dt * 1000) / Math.min(this.view.afterglow, 8000 / this.speed));
        for (let i = 0; i < n; i++) this.state[i * 2 + 1] *= fade;
      }
      for (let k = 0; k < n * SPIKE_SLOTS; k++) this.ages[k] = Math.min(t - this.spikeTimes[k], 1e5);
      this.stateAttribute.needsUpdate = true;
      this.uAges.value.needsUpdate = true;
    }

    if (this.ring.visible) this.ring.quaternion.copy(this.camera.quaternion);
    for (const shell of this.shells) {
      shell.userData.age += dt;
      const progress = Math.min(shell.userData.age / 0.7, 1);
      shell.scale.setScalar(shell.userData.radius * (1 - (1 - progress) ** 3));
      shell.material.uniforms.uOpacity.value = 0.3 * (1 - progress);
      if (progress >= 1) {
        this.scene.remove(shell);
        shell.material.dispose();
      }
    }
    this.shells = this.shells.filter((shell) => shell.userData.age < 0.7);

    this.composer.render(dt);
  }
}
