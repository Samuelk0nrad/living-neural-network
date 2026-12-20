// Map elapsed time to recorded poses. Ticks count completed physics steps.
export function indexFlight(movie) {
  const { frames, ticks, dt, summary } = movie;
  if (movie.version !== 1 || !Array.isArray(frames) || !frames.length ||
      !(dt > 0) || frames[0].tick !== 1 || frames.at(-1).tick !== ticks) {
    throw new Error("Incomplete flight recording.");
  }
  const events = [];
  const halfway = Math.floor(ticks / 2);
  let launch = 0, streak = 0, streakStart = 0;
  const late = { targets: 0, crashes: 0, short: 0, longestStreak: 0, streakStart: null };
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
    if ((frame.crashes !== prev.crashes) !== (frame.down && !prev.down)) {
      throw new Error("Missing crash or relaunch.");
    }
    for (const key of ["crashes", "reached"]) {
      if (frame[key] === prev[key]) continue;
      if (frame[key] !== prev[key] + 1) throw new Error("Missing flight event.");
      const event = { type: key === "crashes" ? "Crash" : "Target", number: frame[key], tick: frame.tick };
      if (key === "crashes") {
        event.age = (frame.tick - launch) * dt;
        if (frame.tick > halfway) {
          late.crashes++;
          if (event.age < 3) late.short++;
          // A flight that straddles the midpoint did not relaunch during this window.
          if (event.age < 3 && launch > halfway) {
            if (!streak) streakStart = launch;
            if (++streak > late.longestStreak) {
              late.longestStreak = streak;
              late.streakStart = streakStart;
            }
          } else streak = 0;
        }
      } else if (frame.tick > halfway) late.targets++;
      events.push(event);
    }
    if (frame.down && !prev.down) {
      close(frame.tick);
      start = null;
    } else if (!frame.down && prev.down) {
      start = launch = frame.tick;
    }
    prev = frame;
  }
  close(ticks + 1);
  if (prev.reached !== summary.targets || prev.crashes !== summary.crashes ||
      Math.abs(longest.duration * dt - summary.longest_flight_s) > 1e-6) {
    throw new Error("Flight frames and counters disagree.");
  }
  if ((summary.last_half_targets != null && late.targets !== summary.last_half_targets) ||
      (summary.last_half_crashes != null && late.crashes !== summary.last_half_crashes)) {
    throw new Error("Second half of the flight disagrees with the counters.");
  }
  return { events, longest, duration: ticks * dt, halfway: halfway * dt, late };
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
