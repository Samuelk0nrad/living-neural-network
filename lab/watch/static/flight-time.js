// Map elapsed time to recorded poses. Ticks count completed physics steps.
export function indexFlight(movie) {
  const { frames, ticks, dt, summary } = movie;
  if (movie.version !== 1 || !Array.isArray(frames) || !frames.length ||
      !(dt > 0) || frames[0].tick !== 1 || frames.at(-1).tick !== ticks) {
    throw new Error("Incomplete flight recording.");
  }
  const events = [];
  let prev = { tick: 0, reached: 0, crashes: 0 };
  let start = 1;
  let longest = { tick: 1, duration: 0 };
  const close = (stop) => {
    if (start !== null && stop - start > longest.duration) longest = { tick: start, duration: stop - start };
  };
  for (const frame of frames) {
    if (!Number.isInteger(frame.tick) || frame.tick <= prev.tick || frame.tick - prev.tick > 5) {
      throw new Error("Missing or out-of-order flight samples.");
    }
    for (const key of ["crashes", "reached"]) {
      if (frame[key] === prev[key]) continue;
      if (frame[key] !== prev[key] + 1) throw new Error("Missing flight event.");
      events.push({ type: key === "crashes" ? "Crash" : "Target", number: frame[key], tick: frame.tick });
    }
    if (frame.down && !prev.down) {
      close(frame.tick);
      start = null;
    } else if (!frame.down && prev.down) {
      start = frame.tick;
    }
    prev = frame;
  }
  close(ticks + 1);
  if (prev.reached !== summary.targets || prev.crashes !== summary.crashes ||
      Math.abs(longest.duration * dt - summary.longest_flight_s) > 1e-6) {
    throw new Error("Flight frames and counters disagree.");
  }
  return { events, longest, duration: ticks * dt };
}

export function poseAt(movie, seconds) {
  const { frames, dt, ticks } = movie;
  const tick = Math.max(1, Math.min(ticks, seconds / dt + 1e-8));
  let lo = 0, hi = frames.length;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >>> 1;
    if (frames[mid].tick <= tick) lo = mid;
    else hi = mid;
  }
  const current = frames[lo], next = frames[lo + 1];
  // Never draw a path through the wall between a wreck and a relaunch.
  const blend = next && next.down === current.down && next.crashes === current.crashes;
  const fraction = blend ? (tick - current.tick) / (next.tick - current.tick) : 0;
  return { current, next: blend ? next : null, fraction };
}

export function elapsed(seconds) {
  const total = Math.floor(seconds + 1e-8);
  return Math.floor(total / 60) + ":" + String(total % 60).padStart(2, "0");
}
