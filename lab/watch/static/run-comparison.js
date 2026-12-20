// Compare the values measured on each seed. The pooled memory ratio can
// differ from the mean of individual ratios, so never reconstruct a seed.
export function sameCohort(a, b) {
  const seeds = a?.seeds;
  return Boolean(Array.isArray(seeds) && seeds.length && Array.isArray(b?.seeds) &&
    Number.isFinite(a.scale) && a.scale > 0 && a.scale === b.scale &&
    (!a.world_stamp || !b.world_stamp || a.world_stamp === b.world_stamp) &&
    seeds.length === b.seeds.length && new Set(seeds).size === seeds.length &&
    seeds.every((seed, i) => Number.isInteger(seed) && seed >= 0 && seed === b.seeds[i]));
}

export function pairedChanges(current, reference, life) {
  if (!sameCohort(current, reference)) return [];
  const a = current.lives?.[life], b = reference.lives?.[life];
  if (!a || !b || [a, b].some(row => row.errors?.length || row.faults || !row.metrics)) return [];
  const rows = [];
  function compare(source, key, label) {
    const first = a[source], second = b[source];
    if (![first, second].every(series => Array.isArray(series) && series.length === current.seeds.length &&
      series.every(item => Number.isFinite(item?.[key])))) return;
    rows.push({ label, changes: first.map((item, i) => item[key] - second[i][key]) });
  }
  for (const key of Object.keys(a.metrics)) {
    if (!Object.hasOwn(b.metrics, key)) continue;
    if (key.endsWith("kept")) {
      const later = key.slice(0, -4) + "held";
      if (Object.hasOwn(a.metrics, later) !== Object.hasOwn(b.metrics, later)) continue;
    }
    compare("per_seed", key, key.replaceAll("_", " "));
  }
  compare("flight_per_seed", "last_half_targets", "Targets in second half");
  compare("flight_per_seed", "last_half_crashes", "Crashes in second half");
  compare("flight_per_seed", "last_half_air_pct", "Airborne in second half (percentage points)");
  return rows;
}
