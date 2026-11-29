import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const DATA = JSON.parse(document.getElementById("data").textContent);
const MODEL_SCALE = 2.6;
const ROTOR_NAMES = ["FL", "RL", "RR", "FR"];
const ROTOR_SIGN = [[1, 1], [-1, 1], [-1, -1], [1, -1]];
const ROTOR_SPIN = [1, -1, 1, -1];

const $ = (id) => document.getElementById(id);
const canvas = $("scene");

// Phones and tablets get a lighter profile: lower pixel-ratio cap, smaller shadow map,
// and a frame-time governor that steps resolution down if the GPU can't keep up.
const COARSE = window.matchMedia("(pointer: coarse)").matches;
const LOW_POWER = COARSE || Math.min(window.screen.width, window.screen.height) < 700;
const AUTOMATED = navigator.webdriver === true;
const EMBEDDED = window.self !== window.top;
let pixelRatio = Math.min(window.devicePixelRatio, LOW_POWER ? 1.5 : 2);

const renderer = new THREE.WebGLRenderer({
  canvas, antialias: true, powerPreference: LOW_POWER ? "default" : "high-performance",
  preserveDrawingBuffer: AUTOMATED,
});
renderer.setPixelRatio(pixelRatio);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = LOW_POWER ? THREE.PCFShadowMap : THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.35;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x12161c);
scene.fog = new THREE.Fog(0x12161c, 30, 95);

const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 400);
camera.position.set(-9, -13, 8);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.12;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 1.5;
controls.maxDistance = 90;
controls.addEventListener("change", () => wake());

scene.add(new THREE.HemisphereLight(0xcfdcff, 0x2a2d33, 1.7));
const sun = new THREE.DirectionalLight(0xfff1dc, 3.2);
sun.castShadow = true;
sun.shadow.mapSize.setScalar(LOW_POWER ? 1024 : 2048);
sun.shadow.camera.near = 1;
sun.shadow.camera.far = 80;
sun.shadow.bias = -0.0005;
scene.add(sun, sun.target);

const ground = new THREE.Mesh(
  new THREE.PlaneGeometry(400, 400),
  new THREE.MeshStandardMaterial({ color: 0x252a31, roughness: 0.96, metalness: 0 }),
);
ground.receiveShadow = true;
scene.add(ground);
const grid = new THREE.GridHelper(80, 80, 0x8693a6, 0x8693a6);
grid.rotation.x = Math.PI / 2;
grid.position.z = 0.01;
grid.material.transparent = true;
grid.material.opacity = 0.22;
grid.material.depthWrite = false;
scene.add(grid);
const coarse = new THREE.GridHelper(200, 40, 0xa3b0c4, 0xa3b0c4);
coarse.rotation.x = Math.PI / 2;
coarse.position.z = 0.012;
coarse.material.transparent = true;
coarse.material.opacity = 0.38;
coarse.material.depthWrite = false;
scene.add(coarse);

function buildQuad(color, ghost) {
  const group = new THREE.Group();
  const opacity = ghost ? 0.4 : 1;
  const mat = (c, extra = {}) => new THREE.MeshStandardMaterial({
    color: c, roughness: 0.45, metalness: 0.35, transparent: ghost, opacity, ...extra,
  });
  const [ax, ay] = DATA.arm;
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.05, 0.03), mat(0x8f96a1));
  body.position.z = 0.004;
  const canopy = new THREE.Mesh(new THREE.SphereGeometry(0.03, 20, 12),
    mat(color, { emissive: color, emissiveIntensity: 0.35 }));
  canopy.scale.set(1.5, 0.75, 0.55);
  canopy.position.set(0.012, 0, 0.022);
  group.add(body, canopy);

  const props = [];
  ROTOR_SIGN.forEach(([sx, sy], i) => {
    const x = sx * ax, y = sy * ay;
    const len = Math.hypot(x, y);
    const arm = new THREE.Mesh(new THREE.BoxGeometry(len, 0.014, 0.008), mat(0x747c88));
    arm.position.set(x / 2, y / 2, 0);
    arm.rotation.z = Math.atan2(y, x);
    const motor = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.02, 16),
      mat(sx > 0 ? 0xf2f4f7 : 0x4f5661));
    motor.rotation.x = Math.PI / 2;
    motor.position.set(x, y, 0.012);

    const prop = new THREE.Group();
    prop.position.set(x, y, 0.026);
    const bladeMat = mat(0xc9ccd1, { roughness: 0.6, metalness: 0.1 });
    for (let b = 0; b < 2; b++) {
      const blade = new THREE.Mesh(new THREE.BoxGeometry(0.126, 0.014, 0.0025), bladeMat);
      blade.rotation.z = (b * Math.PI) / 2;
      prop.add(blade);
    }
    const disc = new THREE.Mesh(
      new THREE.CircleGeometry(0.064, 40),
      new THREE.MeshBasicMaterial({ color: 0xdfe6f0, transparent: true, opacity: 0.16,
        depthWrite: false, side: THREE.DoubleSide }),
    );
    prop.add(disc);
    group.add(arm, motor, prop);
    props.push({ prop, bladeMat, disc, angle: 0 });
  });
  group.scale.setScalar(MODEL_SCALE);
  group.traverse((o) => { if (o.isMesh && !ghost) { o.castShadow = true; } });
  return { group, props };
}

function setRotorVisual(rotor, thrust, lost, dt, i) {
  const frac = Math.min(1, thrust / DATA.thrustMax);
  if (lost) {
    rotor.bladeMat.color.set(0xe5484d);
    rotor.bladeMat.emissive.set(0x7a1014);
    rotor.disc.material.opacity = 0;
  } else {
    rotor.bladeMat.color.set(0xc9ccd1);
    rotor.bladeMat.emissive.set(0x000000);
    rotor.disc.material.opacity = 0.07 + 0.22 * Math.sqrt(frac);
    rotor.angle += ROTOR_SPIN[i] * (14 + 46 * Math.sqrt(frac)) * dt;
    rotor.prop.rotation.z = rotor.angle;
  }
}

const state = {
  scenario: null, tracks: [], t: 0, duration: 1, playing: true, rate: 1,
  cameraMode: "orbit", showGhost: true, lastWall: null, home: null, manual: false,
};
const world = new THREE.Group();
scene.add(world);

const lineMaterials = [];
function makeLine(points, color, opts = {}) {
  const geometry = new LineGeometry();
  geometry.setPositions(points);
  const material = new LineMaterial({
    color, linewidth: opts.width ?? 3, transparent: true, opacity: opts.opacity ?? 1,
    dashed: Boolean(opts.dashed), dashSize: 0.35, gapSize: 0.3, depthWrite: false,
  });
  lineMaterials.push(material);
  const line = new Line2(geometry, material);
  if (opts.dashed) line.computeLineDistances();
  line.frustumCulled = false;
  return line;
}

function buildGate(x, y, z, yaw) {
  const g = new THREE.Group();
  const size = 1.5, bar = 0.07;
  const material = new THREE.MeshStandardMaterial({ color: 0xf2f0ea, emissive: 0x3a4a66,
    emissiveIntensity: 0.6, roughness: 0.5 });
  const spec = [[0, size / 2, size + bar, bar], [0, -size / 2, size + bar, bar],
    [size / 2, 0, bar, size + bar], [-size / 2, 0, bar, size + bar]];
  for (const [dy, dz, w, h] of spec) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(bar, w, h), material);
    m.position.set(0, dy, dz);
    m.castShadow = true;
    g.add(m);
  }
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, z - size / 2, 8),
    new THREE.MeshStandardMaterial({ color: 0x4a5058, roughness: 0.8 }));
  pole.rotation.x = Math.PI / 2;
  pole.position.set(0, 0, -(z + size / 2) / 2);
  g.add(pole);
  g.position.set(x, y, z);
  g.rotation.z = yaw;
  return g;
}

// The default view is tuned for a wide canvas. On narrower ones (portrait phones) back the
// camera off along the same direction until the whole flight path is in frame.
function fitOffset(box, centre, offset) {
  const aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
  if (!(aspect < 1.5)) return offset;
  camera.aspect = aspect;
  camera.fov = 50;
  camera.updateProjectionMatrix();
  const corners = [];
  for (let i = 0; i < 8; i++) corners.push(new THREE.Vector3(
    i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z));
  const v = new THREE.Vector3();
  let k = 1;
  for (let step = 0; step < 12; step++) {
    camera.position.copy(centre).addScaledVector(offset, k);
    camera.lookAt(centre);
    camera.updateMatrixWorld();
    if (corners.every((c) => { v.copy(c).project(camera); return Math.abs(v.x) < 0.94 && Math.abs(v.y) < 0.9; })) break;
    k *= 1.1;
  }
  return offset.multiplyScalar(k);
}

function loadScenario(id) {
  const sc = DATA.scenarios.find((s) => s.id === id) ?? DATA.scenarios[0];
  state.scenario = sc;
  world.clear();
  lineMaterials.length = 0;
  state.tracks = sc.tracks.map((tr, k) => {
    const ghost = k > 0;
    const quad = buildQuad(tr.color, ghost);
    const trail = makeLine(tr.p, tr.color, { opacity: ghost ? 0.55 : 1 });
    trail.geometry.instanceCount = 0;
    world.add(quad.group, trail);
    let marker = null;
    if (tr.failTime !== null) {
      const i = Math.min(tr.n - 1, Math.round(tr.failTime / tr.dt));
      marker = new THREE.Mesh(new THREE.TorusGeometry(0.62, 0.012, 8, 64),
        new THREE.MeshBasicMaterial({ color: 0xe5484d, transparent: true, opacity: ghost ? 0 : 0.9 }));
      marker.position.fromArray(tr.p, 3 * i);
      marker.visible = false;
      world.add(marker);
    }
    return { ...tr, quad, trail, marker, ghost, duration: (tr.n - 1) * tr.dt };
  });
  world.add(makeLine(sc.tracks[0].ref, 0xaab1bb, { dashed: true, opacity: 0.55, width: 1.5 }));
  for (let i = 0; i < sc.gates.length; i += 4) {
    world.add(buildGate(sc.gates[i], sc.gates[i + 1], sc.gates[i + 2], sc.gates[i + 3]));
  }
  state.duration = Math.max(...state.tracks.map((tr) => tr.duration));
  state.t = 0;

  const box = new THREE.Box3();
  const p = sc.tracks[0].p;
  for (let i = 0; i < p.length; i += 3) box.expandByPoint(new THREE.Vector3(p[i], p[i + 1], p[i + 2]));
  const centre = box.getCenter(new THREE.Vector3());
  const span = Math.max(box.getSize(new THREE.Vector3()).length(), 5);
  controls.target.copy(centre);
  const offset = new THREE.Vector3(-0.36 * span, -0.6 * span, 0.34 * span + 1.0);
  state.home = { target: centre.clone(), position: centre.clone().add(fitOffset(box, centre, offset)) };
  camera.position.copy(state.home.position);
  sun.target.position.copy(centre);
  sun.position.set(centre.x + 14, centre.y - 10, 30);
  const half = Math.max(18, 0.6 * span);
  Object.assign(sun.shadow.camera, { left: -half, right: half, top: half, bottom: -half });
  sun.shadow.camera.updateProjectionMatrix();

  document.querySelectorAll("#scenarios button").forEach((b) =>
    b.setAttribute("aria-selected", String(b.dataset.id === sc.id)));
  resize();
  $("blurb").textContent = sc.blurb;
  $("legend").innerHTML = state.tracks.map((tr) =>
    `<span><em style="background:${tr.color};opacity:${tr.ghost ? 0.6 : 1}"></em>${tr.label}` +
    `${tr.ghost ? " (ghost)" : ""}</span>`).join("") +
    '<span><em style="background:#8d939c"></em>Reference</span>';
  $("ghost").parentElement.style.display = state.tracks.length > 1 ? "" : "none";
}

const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
const pa = new THREE.Vector3(), pb = new THREE.Vector3();

function sample(tr, t) {
  const s = Math.min(Math.max(t / tr.dt, 0), tr.n - 1);
  const i = Math.min(Math.floor(s), tr.n - 2), f = s - i;
  pa.fromArray(tr.p, 3 * i);
  pb.fromArray(tr.p, 3 * i + 3);
  qa.set(tr.q[4 * i + 1], tr.q[4 * i + 2], tr.q[4 * i + 3], tr.q[4 * i]);
  qb.set(tr.q[4 * i + 5], tr.q[4 * i + 6], tr.q[4 * i + 7], tr.q[4 * i + 4]);
  const lerp = (a) => a[i] + f * (a[i + 1] - a[i]);
  return {
    i, done: t >= tr.duration,
    position: pa.clone().lerp(pb, f), quaternion: qa.clone().slerp(qb, f),
    thrust: [0, 1, 2, 3].map((k) => tr.thrust[4 * i + k] + f * (tr.thrust[4 * i + 4 + k] - tr.thrust[4 * i + k])),
    speed: lerp(tr.speed), g: lerp(tr.g), spin: lerp(tr.spin), err: lerp(tr.err),
    estErr: lerp(tr.estErr), fdi: tr.fdi[i],
  };
}

$("thrust-max").textContent = `0 to ${DATA.thrustMax} N`;
$("motors").innerHTML = ROTOR_NAMES.map((n, i) =>
  `<div class="motor" id="m${i}"><div class="tube"><div class="fill"></div></div><b>0.0</b>${n}</div>`).join("");
const motorEls = ROTOR_NAMES.map((_, i) => ({
  root: $(`m${i}`), fill: $(`m${i}`).querySelector(".fill"), value: $(`m${i}`).querySelector("b"),
}));

function updateHud(tr, s) {
  $("v-speed").textContent = s.speed.toFixed(1);
  $("v-g").textContent = s.g.toFixed(1);
  $("v-alt").textContent = Math.max(0, s.position.z).toFixed(1);
  $("v-spin").textContent = s.spin.toFixed(1);
  $("v-err").textContent = (100 * s.err).toFixed(0);
  $("v-est").textContent = (100 * s.estErr).toFixed(1);
  const fdi = $("fdi");
  fdi.className = "status" + (s.fdi === 1 ? " undetected" : s.fdi === 2 ? " declared" : "");
  $("fdi-text").textContent = s.fdi === 0 ? "All rotors nominal"
    : s.fdi === 1 ? `Rotor ${ROTOR_NAMES[tr.failRotor]} lost, not yet detected`
      : `Rotor ${ROTOR_NAMES[tr.failRotor]} failure declared, 3-rotor mode`;
  motorEls.forEach((m, k) => {
    const lost = s.fdi > 0 && k === tr.failRotor;
    const pct = `${Math.min(100, (100 * s.thrust[k]) / DATA.thrustMax)}%`;
    m.fill.style.height = pct;
    m.fill.style.setProperty("--w", pct);
    m.value.textContent = s.thrust[k].toFixed(1);
    m.root.classList.toggle("lost", lost);
  });
  $("clock").textContent = `${state.t.toFixed(2)} s`;
  if (document.activeElement !== $("scrub")) $("scrub").value = String(Math.round((1000 * state.t) / state.duration));
}

const chase = { pos: new THREE.Vector3(), look: new THREE.Vector3(), heading: new THREE.Vector3(1, 0, 0), ready: false };

function updateCamera(tr, s, dtWall) {
  const p = s.position;
  if (state.cameraMode === "orbit") {
    controls.update();
  } else if (state.cameraMode === "chase") {
    const i = Math.min(s.i + 1, tr.n - 1), j = Math.max(i - 6, 0);
    const v = new THREE.Vector3(tr.p[3 * i] - tr.p[3 * j], tr.p[3 * i + 1] - tr.p[3 * j + 1], 0);
    if (v.length() > 0.08) chase.heading.lerp(v.normalize(), Math.min(1, 4 * dtWall)).normalize();
    const want = p.clone().addScaledVector(chase.heading, -3.4).add(new THREE.Vector3(0, 0, 1.5));
    const k = chase.ready ? Math.min(1, 6 * dtWall) : 1;
    chase.pos.lerp(want, k);
    chase.look.lerp(p.clone().addScaledVector(chase.heading, 1.0), k);
    camera.position.copy(chase.pos);
    camera.up.set(0, 0, 1);
    camera.lookAt(chase.look);
  } else {
    const fwd = new THREE.Vector3(1, 0, 0).applyQuaternion(s.quaternion);
    const up = new THREE.Vector3(0, 0, 1).applyQuaternion(s.quaternion);
    camera.position.copy(p).addScaledVector(fwd, 0.12 * MODEL_SCALE).addScaledVector(up, 0.05 * MODEL_SCALE);
    camera.up.copy(up);
    camera.lookAt(camera.position.clone().add(fwd));
  }
  chase.ready = true;
}

function setCamera(mode) {
  state.cameraMode = mode;
  chase.ready = false;
  applyTouchPolicy();
  camera.fov = mode === "fpv" ? 95 : 50;
  camera.up.set(0, 0, 1);
  camera.updateProjectionMatrix();
  if (mode === "orbit" && state.home) {
    controls.target.copy(state.home.target);
    camera.position.copy(state.home.position);
  }
  document.querySelectorAll("#camera button").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
  wake();
}

// Embedded on a touch screen, a one-finger drag should scroll the host page, not spin the
// camera. Orbit stays locked until the viewer is tapped, and re-locks once scrolled away.
let touchLocked = EMBEDDED && COARSE;
function applyTouchPolicy() {
  const orbit = state.cameraMode === "orbit";
  controls.enabled = orbit && !touchLocked;
  canvas.style.touchAction = controls.enabled ? "none" : "pan-y";
  $("touch-hint").hidden = !(orbit && touchLocked);
}
canvas.addEventListener("click", () => {
  if (!touchLocked) return;
  touchLocked = false;
  applyTouchPolicy();
});

function draw(dtSim, dtWall) {
  let lead = null;
  state.tracks.forEach((tr, k) => {
    const s = sample(tr, Math.min(state.t, tr.duration));
    const visible = k === 0 || state.showGhost;
    tr.quad.group.visible = visible && !(k === 0 && state.cameraMode === "fpv");
    tr.trail.visible = visible;
    tr.quad.group.position.copy(s.position);
    tr.quad.group.quaternion.copy(s.quaternion);
    tr.trail.geometry.instanceCount = s.i + 1;
    if (tr.marker) tr.marker.visible = visible && tr.failTime !== null && state.t >= tr.failTime;
    tr.quad.props.forEach((rotor, i) =>
      setRotorVisual(rotor, s.thrust[i], s.fdi > 0 && i === tr.failRotor, dtSim, i));
    if (k === 0) lead = s;
  });
  updateHud(state.tracks[0], lead);
  updateCamera(state.tracks[0], lead, dtWall);
  renderer.render(scene, camera);
}

// Portrait phones stack the panels around the canvas, so size everything from the canvas
// box rather than the window.
const STACKED = window.matchMedia("(max-width: 640px)");
function resize() {
  const w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight;
  renderer.setSize(w, h, false);
  lineMaterials.forEach((m) => m.resolution.set(w, h));
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  $("touch-hint").style.top = STACKED.matches ? `${canvas.offsetTop + h - 26}px` : "";
  wake();
}

function setPixelRatio(pr) {
  pixelRatio = pr;
  renderer.setPixelRatio(pr);
  resize();
}

// Frame-time governor: after warm-up, average ~1.5 s of frames; below ~26 fps, drop the
// pixel ratio a notch (never below 1). Skipped under automation so captures stay fixed.
const perf = { warm: 0, sum: 0, n: 0 };
function govern(dtWall) {
  if (AUTOMATED || dtWall <= 0) return;
  if (perf.warm < 45) { perf.warm += 1; return; }
  perf.sum += dtWall;
  perf.n += 1;
  if (perf.n < 90) return;
  const avg = perf.sum / perf.n;
  perf.sum = 0;
  perf.n = 0;
  if (avg > 1 / 26 && pixelRatio > 1) setPixelRatio(Math.max(1, pixelRatio - 0.25));
}

// Render loop runs only while something moves: playback, orbit damping, or a short settle
// window after any input. It stops entirely when paused, off screen, or in a hidden tab.
let rafId = 0, settle = 0, onScreen = true;
function wake(frames = 45) {
  settle = Math.max(settle, frames);
  if (!rafId && onScreen && !state.manual && !document.hidden) {
    state.lastWall = null;
    rafId = requestAnimationFrame(tick);
  }
}

// rafId stays set for the whole tick, so a wake() fired from inside draw() (orbit damping)
// only extends the settle window instead of resetting the clock or double-scheduling.
function tick(now) {
  const dtWall = state.lastWall === null ? 0 : Math.min(0.1, (now - state.lastWall) / 1000);
  state.lastWall = now;
  if (state.manual) { rafId = 0; return; }
  const playing = state.playing;
  let dtSim = 0;
  if (playing) {
    dtSim = dtWall * state.rate;
    state.t += dtSim;
    if (state.t > state.duration + 1.0) state.t = 0;
  }
  draw(dtSim, dtWall);
  if (playing) govern(dtWall);
  if (settle > 0) settle -= 1;
  rafId = onScreen && !document.hidden && (playing || settle > 0) ? requestAnimationFrame(tick) : 0;
}

if ("IntersectionObserver" in window) {
  new IntersectionObserver(([entry]) => {
    onScreen = entry.isIntersecting;
    if (onScreen) wake();
    else if (EMBEDDED && COARSE && !touchLocked) { touchLocked = true; applyTouchPolicy(); }
  }).observe(canvas);
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) wake(); });

const SHORT_TITLES = { race: "Race lap", hover: "Hover failure", speed: "10 m/s failure" };
$("scenarios").innerHTML = DATA.scenarios.map((s) =>
  `<button role="tab" data-id="${s.id}" title="${s.title}"><span class="t-long">${s.title}</span>` +
  `<span class="t-short">${SHORT_TITLES[s.id] ?? s.title}</span></button>`).join("");
$("scenarios").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b?.dataset.id) return;
  loadScenario(b.dataset.id);
  setCamera(state.cameraMode);
  b.scrollIntoView({ block: "nearest", inline: "nearest" });
});
const RATES = [0.1, 0.25, 0.5, 1, 2];
$("rate").innerHTML = RATES.map((r) => `<button data-rate="${r}">${r}x</button>`).join("");
$("rate-select").innerHTML = RATES.map((r) => `<option value="${r}">${r}x</option>`).join("");
function setRate(r) {
  state.rate = r;
  document.querySelectorAll("#rate button").forEach((b) =>
    b.setAttribute("aria-pressed", String(Number(b.dataset.rate) === r)));
  $("rate-select").value = String(r);
}
$("rate").addEventListener("click", (e) => { if (e.target.dataset.rate) setRate(Number(e.target.dataset.rate)); });
$("rate-select").addEventListener("change", (e) => setRate(Number(e.target.value)));
$("camera").innerHTML = [["orbit", "Orbit"], ["chase", "Chase"], ["fpv", "FPV"]].map(([m, l]) =>
  `<button data-mode="${m}">${l}</button>`).join("");
$("camera").addEventListener("click", (e) => { if (e.target.dataset.mode) setCamera(e.target.dataset.mode); });
const setPlaying = (on) => { state.playing = on; $("play").textContent = on ? "Pause" : "Play"; wake(); };
$("play").addEventListener("click", () => setPlaying(!state.playing));
$("scrub").addEventListener("input", (e) => { state.t = (Number(e.target.value) / 1000) * state.duration; wake(); });
$("ghost").addEventListener("change", (e) => { state.showGhost = e.target.checked; wake(); });
$("panels").addEventListener("click", (e) => {
  const hidden = document.body.classList.toggle("panels-hidden");
  e.currentTarget.setAttribute("aria-pressed", String(hidden));
  e.currentTarget.textContent = hidden ? "Show stats" : "Hide stats";
  resize();
});
const bar = $("bar");
const syncBarHeight = () => document.documentElement.style.setProperty("--bar-h", `${bar.offsetHeight}px`);
if ("ResizeObserver" in window) new ResizeObserver(syncBarHeight).observe(bar);
syncBarHeight();
window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); setPlaying(!state.playing); }
  if (e.key === "1") setCamera("orbit");
  if (e.key === "2") setCamera("chase");
  if (e.key === "3") setCamera("fpv");
});
window.addEventListener("resize", resize);
if ("ResizeObserver" in window) new ResizeObserver(() => resize()).observe(canvas);

const opts = Object.fromEntries(new URLSearchParams(window.location.hash.slice(1)));
resize();
loadScenario(opts.scenario ?? DATA.scenarios[0].id);
setCamera(opts.camera ?? "orbit");
setRate(opts.rate ? Number(opts.rate) : 1);
if (opts.t) state.t = Number(opts.t);
if (opts.ui === "0") document.body.classList.add("clean");

window.viewer = {
  duration: () => state.duration,
  ui(mode) { document.body.className = mode === "full" ? "" : mode === "hud" ? "hud-only" : "clean"; },
  load(id, cameraMode) { loadScenario(id); setCamera(cameraMode ?? "orbit"); },
  orbit(position, target) { camera.position.fromArray(position); controls.target.fromArray(target); chase.ready = false; wake(); },
  setPixelRatio,
  frame(t, dt) {
    state.manual = true;
    state.t = t;
    draw(dt, dt);
  },
};
wake();
