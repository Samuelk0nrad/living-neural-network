// Schematic illustrations are intentionally separate from measured trial data.
const scene = {
  arm: `
    <path d="M37 121h102M61 114l8-21h41l8 21" fill="var(--green-soft)"/>
    <path d="M75 91 103 36Q109 24 122 30l55 23-5 14-50-13-20 45Z" fill="var(--paper)"/>
    <path d="M87 90l24-44m18-4 35 15" stroke="var(--green)" stroke-width="4"/>
    <circle cx="89" cy="94" r="13" fill="var(--green)"/><circle cx="89" cy="94" r="4" fill="var(--paper)"/>
    <circle cx="116" cy="41" r="10" fill="var(--mint)"/><circle cx="116" cy="41" r="3" fill="currentColor"/>
    <path d="m177 59 11 5m-6 10-1-12 9-9 12 4m-20 17 10 5"/>
    <circle cx="175" cy="60" r="7" fill="var(--green-soft)"/>
    <path d="M46 114h84v7H46z" fill="var(--green)"/>
    <circle cx="209" cy="80" r="6" fill="var(--orange)" stroke="none"/>
    <circle class="target" cx="209" cy="80" r="14"/> `,
  tracker: `
    <rect x="41" y="25" width="172" height="96" rx="8" fill="var(--paper)"/>
    <path d="M127 32v83M48 73h158" class="guide"/>
    <path d="M61 98q13-34 34-28c19 6 22 42 46 27l33-47" class="guide"/>
    <circle cx="141" cy="97" r="15" fill="var(--mint)"/><path d="m141 97 14-14m-8 0h8v8"/>
    <circle cx="174" cy="50" r="7" fill="var(--orange)" stroke="none"/><circle class="target" cx="174" cy="50" r="15"/>`,
  raw_drone: `
    <path d="M40 118h176M58 93l4 15m10-15 5 15m114-15-6 15m18-15-5 15" class="guide"/>
    <g transform="rotate(-8 126 73)"><path d="M66 54v22h124V54"/>
    <path d="m96 67h64l-12 22h-40z" fill="var(--green)"/><path d="M112 89l-8 11m40-11 8 11"/>
    <ellipse cx="66" cy="49" rx="26" ry="5" fill="var(--mint)"/><ellipse cx="190" cy="49" rx="26" ry="5" fill="var(--mint)"/></g>`,
  cartpole: `
    <path d="M34 121h194"/><rect x="70" y="85" width="98" height="20" rx="3" fill="var(--green-soft)"/>
    <circle cx="88" cy="113" r="8" fill="var(--green)"/><circle cx="149" cy="113" r="8" fill="var(--green)"/>
    <path d="M119 95V15m-38 0q38-19 79 4" class="guide"/>
    <path d="m119 95 35-68" stroke-width="6"/><circle cx="119" cy="95" r="6" fill="var(--paper)"/>
    <circle cx="154" cy="27" r="10" fill="var(--orange)"/>`,
  quad: `
    <path d="m72 43 112 62m0-62L72 105" stroke-width="8"/><rect x="112" y="58" width="32" height="32" rx="7" fill="var(--green)"/>
    ${[
      [72, 43],
      [184, 105],
      [184, 43],
      [72, 105],
    ]
      .map(
        ([x, y]) =>
          `<g transform="translate(${x},${y})"><ellipse rx="36" ry="20" fill="var(--paper)"/><ellipse rx="28" ry="14" class="guide"/><path d="m-20 5 40-10" stroke="var(--green)" stroke-width="5"/><circle r="5" fill="var(--mint)"/></g>`,
      )
      .join("")}`,
  slide: `
    <path d="M25 108h206"/><path d="M31 117h192" class="guide"/>
    <rect x="48" y="71" width="60" height="37" rx="3" fill="var(--green-soft)"/>
    <path d="M74 46h79l-9-9m9 9-9 9" stroke="var(--green)" stroke-width="3"/>
    <circle cx="197" cy="88" r="8" fill="var(--orange)" stroke="none"/><circle class="target" cx="197" cy="88" r="17"/>`,
  contact: `
    <path d="M30 118h196M50 86h26m-8-7 8 7-8 7m143-44h-24m8-7-8 7 8 7"/>
    <circle cx="109" cy="91" r="27" fill="var(--green-soft)"/><circle cx="158" cy="59" r="31" fill="var(--mint)"/>
    <path d="m128 51-6-12m-5 23-13-6m41 43 6 12" stroke="var(--orange)"/>`,
  lattice: `
    <path d="m54 101 8-14 8 8 1-19 13 6 1-17 13 5 1-15 12 4 9-17 19 13 12-4 2 17 10-3 4 14 11-2 2 15 13-1 7 12M54 101h19l9-10 10 20 11-20 11 20 10-20 11 20 9-20 10 20 11-20 10 10h25"/>
    <circle cx="54" cy="101" r="13" fill="var(--green)"/><circle cx="200" cy="103" r="13" fill="var(--mint)"/>
    <circle cx="120" cy="42" r="13" fill="var(--paper)"/>`,
  rotors: `
    ${[85, 171].map((x, i) => `<g transform="translate(${x},75) rotate(${i ? -30 : 30})"><circle r="43" fill="var(--paper)"/><circle r="33" class="guide"/><path d="M-31 0H31M0-31V31" stroke="var(--green)" stroke-width="7"/><circle r="8" fill="var(--mint)"/></g>`).join("")}`,
};
export function illustration(name) {
  return `<svg class="illustration" viewBox="0 0 256 146" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round">${scene[name] || ""}</svg>`;
}
