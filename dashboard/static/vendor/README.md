`three.bundle.min.js` is three.js r187 (MIT, see `three.LICENSE`) together with
the OrbitControls, EffectComposer, RenderPass, UnrealBloomPass and OutputPass
addons, as one ES module, so the dashboard needs no build step and no network.

To update it, write an entry file that does `export * from "three"` and
re-exports those addons from `three/addons/...`, then run
`bun build entry.js --minify --format=esm --target=browser --outfile=three.bundle.min.js`.
