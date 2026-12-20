import { elapsed, indexFlight, poseAt } from "./flight-time.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const id = params.get("id") || "";
const from = params.get("from");
if (from) $("back").href = "results.html#" + encodeURIComponent(from);

async function openFlight() {
  if (!/^[a-f0-9]{64}$/.test(id)) throw new Error("Open a recorded flight from Results.");
  const response = await fetch("/api/flights/" + id);
  if (!response.ok) throw new Error("This recording is missing. The measured scores are still available in Results.");
  const film = await response.json();
  const { events, longest, duration, halfway, late } = indexFlight(film);
  const { dt, summary } = film;
  const labels = { course: "Obstacle course", pilot: "Open room", rough_pilot: "Open room with noisy sensors" };
  const title = labels[film.life] || film.life;
  $("heading").textContent = title + " · Seed " + film.seed;
  $("spec").textContent = film.brain + " · Recorded flight";
  $("summary").textContent = `${summary.targets} targets · ${summary.crashes} crashes · ${summary.airborne_min.toFixed(2)} min airborne`;
  document.title = title + " · " + film.brain + " · Replay";
  const { QuadView } = await import("./quad3d.js");
  const view = new QuadView($("stage"));
  view.toggleButtons.ghost.hidden = true;
  $("message").hidden = true;
  document.querySelector(".transport").hidden = false;

  const seek = $("seek"), play = $("play"), jump = $("jump");
  const groups = {};
  const headings = { Target: "Targets reached", Early: "Crashes under 3 s", Crash: "Crashes at 3 s or later" };
  for (const type of Object.keys(headings)) {
    const group = document.createElement("optgroup");
    group.label = headings[type];
    groups[type] = group;
    jump.append(group);
  }
  for (const event of events) {
    const at = event.tick * dt;
    const type = event.age < 3 ? "Early" : event.type;
    const age = event.age == null ? "" : ` · ${event.age.toFixed(2)} s up`;
    groups[type].append(new Option(`${event.type} ${event.number} · ${elapsed(at)}${age}`, String(at)));
    const tick = document.createElement("i");
    tick.className = type.toLowerCase();
    tick.style.left = (100 * at / duration) + "%";
    $("markers").append(tick);
  }
  for (const group of Object.values(groups)) if (!group.childElementCount) group.remove();
  jump.disabled = events.length === 0;
  $("halfway").textContent = "Second half · " + elapsed(halfway);
  $("halfway").title = `${late.targets} targets · ${late.crashes} crashes · ${late.short} under 3 s`;
  $("halfway").onclick = () => showEvent(halfway);
  if (late.longestStreak >= 2) {
    $("streak").hidden = false;
    $("streak").textContent = late.longestStreak + " quick crashes";
    $("streak").title = "Longest run of flights under 3 seconds after " + elapsed(halfway);
    $("streak").onclick = () => showEvent(late.streakStart * dt);
  }
  $("longest").disabled = longest.duration === 0;
  $("longest").title = "Starts at " + elapsed(longest.tick * dt) + " · lasts " + elapsed(longest.duration * dt);
  seek.max = String(duration);
  seek.step = String(dt);
  let t = 0, playing = false, previous = 0, animation = 0;
  const body = { key: film.life }, brain = { spec: film.brain, seed: film.seed };

  function draw(seconds, seeking = false) {
    t = Math.min(duration, Math.max(0, seconds));
    const { current, next, fraction } = poseAt(film, t);
    view.push({ t, brain, body, view: { ...film.room, ...current } }, { next, fraction, seek: seeking });
    seek.value = String(t);
    seek.setAttribute("aria-valuetext", elapsed(t));
    $("time").textContent = elapsed(t) + " / " + elapsed(duration);
    if (t >= duration) pause();
    else if (!playing) play.textContent = "Play";
  }
  function step(now) {
    if (!playing) return;
    const delta = Math.min((now - previous) / 1000, 0.25);
    previous = now;
    draw(t + Math.max(0, delta) * Number($("speed").value));
    if (playing) animation = requestAnimationFrame(step);
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(animation);
    play.textContent = t >= duration ? "Replay" : "Play";
  }
  function resume() {
    if (playing) return;
    if (t >= duration) draw(0, true);
    playing = true;
    play.textContent = "Pause";
    previous = performance.now();
    animation = requestAnimationFrame(step);
  }
  function showEvent(at) {
    $("speed").value = "1";
    draw(at, true);
    resume();
  }
  play.onclick = () => playing ? pause() : resume();
  seek.oninput = () => draw(Number(seek.value), true);
  jump.onchange = () => {
    if (jump.value) showEvent(Number(jump.value) - 3);
    jump.value = "";
  };
  $("longest").onclick = () => showEvent(longest.tick * dt);
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  window.addEventListener("keydown", (e) => {
    if (e.target.closest("button, input, select, a") || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.code === "Space") play.click();
    else if (e.key === "ArrowRight") draw(t + 5, true);
    else if (e.key === "ArrowLeft") draw(t - 5, true);
    else return;
    e.preventDefault();
  });
  draw(0, true);
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches && !document.hidden) resume();
}

openFlight().catch((error) => {
  $("message").hidden = false;
  $("message").textContent = error.message || "Unable to load recording.";
  $("spec").textContent = "Replay unavailable";
});
