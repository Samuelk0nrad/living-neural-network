// Schematic illustrations are intentionally separate from measured trial data.
const scene = {
  polar: `
    <path d="M30 122h184M49 121l9-21h40l9 21" fill="var(--green-soft)"/>
    <path d="m63 94 35-60 65 15-3 15-54-12-25 55Z" fill="var(--paper)"/>
    <path d="m77 96 26-51 49 12" stroke="var(--green)" stroke-width="5"/>
    <path d="m163 53 31 8-2 8-31-9" fill="var(--mint)"/>
    <circle cx="77" cy="97" r="12" fill="var(--green)"/><circle cx="77" cy="97" r="4" fill="var(--paper)"/>
    <circle cx="104" cy="44" r="9" fill="var(--mint)"/><circle cx="104" cy="44" r="3" fill="currentColor"/>
    <path d="m161 33 32 8m-7-8 7 8-10 4" stroke="var(--green)"/>
    <circle cx="211" cy="85" r="6" fill="var(--orange)" stroke="none"/><circle class="target" cx="211" cy="85" r="14"/>`,
  tray: `
    <path d="M61 124h143M97 121l23-53h17l23 53" fill="var(--green-soft)"/>
    <path d="M28 52l114 34 85-31v12l-85 32L28 63Z" fill="var(--mint)"/>
    <path d="M28 52l86-30 113 33-85 31Z" fill="var(--paper)"/>
    <path d="M86 46q53-15 80 10" class="guide"/>
    <ellipse cx="169" cy="56" rx="18" ry="7" class="target"/>
    <ellipse cx="169" cy="56" rx="9" ry="3" stroke="none" fill="var(--orange)"/>
    <circle cx="86" cy="40" r="13" fill="var(--green)"/><circle cx="82" cy="36" r="4" fill="var(--mint)" stroke="none"/>
    <path d="M86 117h85v7H86z" fill="var(--green)"/>`,
  crane: `
    <path d="M20 124h216M33 122V32l21 21M223 122V32l-21 21"/>
    <path d="M23 124v-6h20v6m170 0v-6h20v6" fill="var(--mint)"/>
    <rect x="26" y="24" width="204" height="10" rx="2" fill="var(--green-soft)"/>
    <path d="M53 24v4m13-4v4m13-4v4m40-4v4m13-4v4m13-4v4m13-4v4m13-4v4m13-4v4m13-4v4"/>
    <path d="M118 15h49m-6-5 6 5-6 5" stroke="var(--green)"/>
    <path class="guide" d="M58 90a60 60 0 0 0 81-3"/>
    <path d="m96 44 31 51" stroke="var(--green)" stroke-width="4"/>
    <rect x="75" y="19" width="42" height="21" rx="4" fill="var(--green)"/>
    <circle cx="85" cy="29" r="4" fill="var(--paper)"/><circle cx="107" cy="29" r="4" fill="var(--paper)"/>
    <circle cx="96" cy="44" r="6" fill="var(--mint)"/>
    <circle cx="127" cy="95" r="12" fill="var(--green)"/><circle cx="127" cy="95" r="5" fill="var(--mint)"/>
    <circle class="target" cx="184" cy="104" r="14"/><circle cx="184" cy="104" r="6" fill="var(--orange)" stroke="none"/>`,
  wheel: `
    <path d="M56 126h139M88 119h55l-21-26h-13Z" fill="var(--green-soft)"/>
    <rect x="110" y="71" width="11" height="48" rx="4" fill="var(--paper)"/>
    <rect x="79" y="119" width="73" height="7" rx="2" fill="var(--mint)"/>
    <path d="M115 73V28a45 45 0 0 1 43 33" class="guide"/>
    <circle cx="115" cy="28" r="16" class="target"/>
    <circle cx="115" cy="28" r="4" fill="var(--orange)" stroke="none"/>
    <path d="m115 73 43-12" stroke-width="11"/><path d="m115 73 43-12" stroke="var(--mint)" stroke-width="6"/>
    <circle cx="115" cy="73" r="8" fill="var(--green)"/><circle cx="115" cy="73" r="3" fill="var(--paper)"/>
    <g transform="translate(158,61) rotate(34)">
      <circle r="19" fill="var(--green-soft)"/><circle r="16" fill="var(--green)"/>
      ${[1, 2, 3, 4, 5].map((j) => `<circle transform="rotate(${j * 60})" cy="-11" r="2.4" stroke="none" fill="currentColor"/>`).join("")}
      <path d="M0 -6V-12" stroke="var(--paper)" stroke-width="3"/>
      <circle cy="-11" r="2.8" fill="var(--paper)" stroke="none"/><circle r="5" fill="var(--mint)"/>
    </g>
    <path d="M171 36a28 28 0 0 1 15 26l-5-5m5 5 5-6" stroke="var(--green)"/>`,
  tanks: `
    <path d="M37 118h182v8H37z" fill="var(--green-soft)"/>
    <path d="M98 101h60v9H98z" fill="var(--mint)"/>
    <path d="m122 103 3 2.5-3 2.5m8-5 3 2.5-3 2.5" stroke="var(--green)"/>
    ${[76, 180]
      .map(
        (x, i) => `<g transform="translate(${x},0)">
      <path d="M-25 24v86a25 6 0 0 0 50 0V24" fill="var(--paper)"/>
      <path d="M-25 ${i ? 78 : 45}V110a25 6 0 0 0 50 0V${i ? 78 : 45}" fill="var(--mint)"/>
      <ellipse cy="${i ? 78 : 45}" rx="25" ry="6" fill="var(--green-soft)" stroke="var(--green)"/>
      <ellipse cy="24" rx="25" ry="6" fill="var(--paper)"/>
      <path d="M-19 35v65" stroke="var(--green-soft)" stroke-width="3"/>
      <path d="M24 36h-6m6 11h-6m6 11h-6m6 11H14m10 11h-6m6 11h-6" stroke-width="1.5"/>
      <path d="M-29 113h58v5h-58Z" fill="var(--green)"/>
      <g transform="translate(0,${i ? 47 : 85})">
        <path class="target" d="M-28 0H28"/>
        <path d="M-38 -5l8 5-8 5Z" fill="var(--orange)" stroke="none"/>
      </g>
    </g>`,
      )
      .join("")}`,
  rover: `
    <path d="M28 113h192M46 75q9-36 59-18 25 8 86-25" class="guide"/>
    <g transform="translate(113 79) rotate(-23)">
    <rect x="-45" y="-25" width="90" height="50" rx="12" fill="var(--green-soft)"/>
    <rect x="-18" y="-31" width="39" height="13" rx="5" fill="var(--green)"/>
    <rect x="-18" y="18" width="39" height="13" rx="5" fill="var(--green)"/>
    <path d="M-23 0h46m-9-9 9 9-9 9" stroke="var(--green)" stroke-width="4"/>
    </g><circle cx="198" cy="33" r="7" fill="var(--orange)" stroke="none"/><circle class="target" cx="198" cy="33" r="16"/>`,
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
