# CyNAFR 0.1.0

This source version provides real-time neural audio-to-face animation on CyNNL 0.4.0.
No Alpha, Beta or Stable designation has been established for this project.

## Changes since the first snapshot

Fixes from the audit of 2026-12-22, with the numbers of the audit. `.cynafr` files do not change:
no model has to be exported or trained again.

- **B1 — A corrupted sample no longer reaches the output.** `pushAudioAndEval` hears a NaN or
  infinite sample as 0. Before, `rmsDb` was infinite for two frames after an infinite sample.
  Finite samples are limited to ±1e6 (120 dB above full scale), because larger ones overflowed in
  the resampler with the same effect. Results do not change for any other signal.
- **B2 — A corrupted weight no longer destroys the mesh.** `applyMorphCpu`, `VkFacialMorph` and
  the public Slang functions `cynafrMorphPosition` / `cynafrMorphNormal` count a NaN or infinite
  weight as 0. Before, one such weight made every vertex NaN. The module gains
  `cynafrCleanWeight`, for host shaders that read the weights themselves. Shaders compiled in a
  host with `import cynafr;` have to be compiled again to get the fix.
- **O1 — `applyMorphCpu` is 3 to 5 times faster**, with exactly the same positions and normals.
  On a Ryzen 9 7900X, one thread, 12 / 52 active channels: 0.05 / 0.16 ms instead of 0.13 / 0.40
  for 5,041 vertices, 0.16 / 2.6 ms instead of 0.8 / 9.7 for 20,164. The GPU path does not change.
- **A1 — The mouth closes at the end of a line.** New `CpuAfrSession::flush(out)`: it streams
  silence until the last sounds are out and the silence gate is closed (16 frames with the default
  settings and a trained model). `maxFlushFrames()` gives the size of `out`. Before, a host that
  stopped sending audio kept the last pose, mouth open. **Call `flush` at the end of a line, and
  keep sending silence while the voice may come back.**
- **B3 — Settings are checked wherever they enter.** `AfrModel::fromNetwork` and
  `CpuAfrSession::create` refuse (`InvalidArgument`) the post-processing settings that a `.cynafr`
  file cannot hold: non-finite numbers, cut-offs ≤ 0, negative beta, more than 600 frames of hold,
  attack or release. `fromNetwork` also refuses a normalization that is not finite or whose
  `invStd` is not positive, and `serialize` / `save` refuse a model that `load` would reject. New
  function `validatePostProcessConfig`. **A host that used more than 600 frames in
  `AfrSessionConfig::post` now gets an error.**

## Available features

- C++20 audio front end, 16 kHz internal analysis and 52 ARKit weights at 60 Hz.
- Tiny and Balanced networks, five emotion controls, One-Euro filtering, silence gating
  and optional procedural blinks.
- CPU streaming, synthetic training, WAV input and CSV animation export.
- Optional Vulkan facial morphing and GPU training through CyNNL and Slang.
- Version 1 `.cynafr` models with normalization, metadata, post-processing and CRC32 checks.
- English and French offline manuals generated with CyDoc 0.2.0.

## Known limitations

Training and reported quality measurements use synthetic speech. Quality on recorded real
voices has not been measured. The synthesizer uses twelve phoneme classes, so fine tongue
and lip motion is limited by those targets. GPU training uses the CPU-initialized network
upload path described in the manual.

There is no maintained bug-by-bug list in this version. Consult the
[issue tracker](https://github.com/MrMybal/CyNAFR/issues) and the
[manual](Documentation/Documentation.html#/en/troubleshooting) for current reports and remedies.
The repository is distributed as source; this change does not publish prebuilt application packages.
