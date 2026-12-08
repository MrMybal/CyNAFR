# CyNAFR 0.1.0

This source version provides real-time neural audio-to-face animation on CyNNL 0.4.0.
No Alpha, Beta or Stable designation has been established for this project.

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
