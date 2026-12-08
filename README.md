# CyNAFR — Cy Neural Audio to Facial Rig

Real-time neural lip-sync for game engines: mono PCM in, **52 ARKit blendshape weights at 60 Hz**
out, plus emotion control, automatic blinks, a silence gate and optional jaw / eye rotations.
Standalone and engine-agnostic, C++20 + Slang + Vulkan, built on **CyNNL 0.4.0** (tiny MLPs on CPU
and GPU). MIT, clean-room: own radix-2 FFT, Mel filterbank, resampler, formant synthesiser.

```
PCM (8..192 kHz) ─► resample 16 kHz ─► 25 ms Hann / 16.67 ms hop ─► FFT 512 ─► 26 log-Mel ─► 13 MFCC
                    + RMS dB + ZCR ─► context t-5..t+L (+ slopes) + emotion(5) ─► 64 inputs
   ─► CyNNL MLP (Tiny 2x32 / Balanced 3x64, ReLU, Sigmoid) ─► 52 ARKit + voice activity
   ─► One-Euro filter ─► silence gate (mouth exactly 0) ─► auto-blink ─► AfrFrame (208-byte weights)
   ─► VkFacialMorph (Slang compute, 52 morph targets, positions + normals) ─► vertex buffers
```

## Layout

```
include/cynafr/core   types, arkit, dsp (FFT, Mel, resampler), frontend, postprocess, synth, wav,
                      model (.cynafr), session (CpuAfrSession), morph (CPU reference), offline (CSV)
include/cynafr/train  dataset (synthetic, multi-emotion), loss (L1 + velocity), trainer (CPU)
include/cynafr/vk     facial_morph (VkFacialMorph), gpu_trainer (VkAfrTrainer), shader_source
shaders/public        cynafr.slang, cynafr_common.slang  (import cynafr; for host shaders)
shaders/kernels       morph_apply, morph_face_normals, morph_vertex_normals, gather_windows,
                      velocity_loss_grad
src/{core,train,vk}   implementation          tools/cynafr_train.cpp   CLI
tests/cpu             cynafr-tests-cpu        tests/vulkan             cynafr-tests-vulkan
bench/main.cpp        cynafr-bench            docs/cynafr-format.md    file format spec
```

| CMake target | alias | contents | depends on |
|---|---|---|---|
| `cynafr_core` | `cynafr::core` | DSP, model, session, post-processing, synthesiser, morph reference | `cynnl::core` |
| `cynafr_train` | `cynafr::train` | dataset, L1 + velocity loss, CPU trainer | `cynafr::core` |
| `cynafr_vk` | `cynafr::vk` | `VkFacialMorph`, `VkAfrTrainer`, SPIR-V programs | `cynafr::train`, `cynnl::vk` |
| `cynafr-train` | | training / export CLI | |
| `cynafr-tests-cpu`, `cynafr-tests-vulkan`, `cynafr-bench` | | tests and benchmarks | |

## Build

CyNNL 0.4.0 is the only dependency. It is consumed, never modified: `add_subdirectory(${CYNNL_DIR})`
(default `../CyNNL`) or `find_package(CyNNL 0.4 CONFIG)` with `-DCYNAFR_USE_INSTALLED_CYNNL=ON`.

```sh
# CPU only, headless (CI): no Vulkan SDK, no slangc
cmake -S . -B build/cpu -DCYNAFR_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/cpu --config Release
ctest --test-dir build/cpu -C Release --output-on-failure

# Vulkan 1.3/1.4 + Slang (slangc found by CyNNL, or -DCYNNL_SLANGC_PATH=.../slangc)
cmake -S . -B build/vk -DCYNAFR_ENABLE_VULKAN=ON
cmake --build build/vk --config Release
```

Options: `CYNAFR_ENABLE_VULKAN` (ON), `CYNAFR_EMBED_SPIRV` (ON; OFF ships the `.spv` files and
loads them through `cynafr::vk::SpirvLibrary` / `IShaderBinarySource`), `CYNAFR_BUILD_TESTS`,
`CYNAFR_BUILD_BENCHMARKS`, `CYNAFR_BUILD_TOOLS`, `CYNAFR_WARNINGS_AS_ERRORS`. Presets:
`cpu-release`, `cpu-debug`, `vk-release`, `vk-external-spirv`. Shaders are compiled with
`cynnl_add_slang_shader` and the Cyngine flags `-profile spirv_1_6 -fvk-use-scalar-layout
-fvk-use-entrypoint-name`.

## Using it

### Streaming (CPU, any engine)

```cpp
#include <cynafr/core/session.hpp>

auto model = std::make_shared<const cynafr::AfrModel>(cynafr::AfrModel::load("face.cynafr").value());
auto session = cynafr::CpuAfrSession::create(model, {.inputSampleRate = 48000}).value();
session.setEmotion(cynafr::emotionOneHot(cynafr::Emotion::Happy, 0.7f));

std::array<cynafr::AfrFrame, 8> frames;
auto r = session.pushAudioAndEval(micBlock /* std::span<const float> */, frames);  // zero allocation
for (uint32_t i = 0; i < r.framesWritten; ++i) {
    rig.setWeights(frames[i].weights);          // 52 floats, ARKit order (cynafr::arkitChannelNames())
    rig.setJaw(frames[i].jawPitch, frames[i].jawYaw);
}
```

`pushAudioAndEval` never allocates (checked by the tests with a global allocation counter), so it
can run on an audio thread. One `AfrModel` may be shared by any number of sessions and threads.
Latency: half window + lookahead (0..2 frames) + resampler = **46 ms** at 48 kHz with lookahead 2.

### GPU blendshapes

```cpp
#include <cynafr/vk/facial_morph.hpp>

// ctx: cynnl::vk::VkContext created from the engine's device (ExternalVkContext). CyNAFR never
// creates a Vulkan instance or device.
auto morph = cynafr::vk::VkFacialMorph::create(ctx, queue, pool, mesh /* cynafr::MorphMesh */,
                                               {.normalMode = cynafr::MorphNormalMode::BlendDeltas,
                                                .weightSlots = 3}).value();
morph.setWeights(frameSlot, frame.weights);   // 208 bytes, host-visible
morph.recordApply(cmd, frameSlot);            // then bind morph.outputPositions() / outputNormals()
```

Normals: `BlendDeltas` blends the rig's normal deltas, `Recompute` rebuilds smooth normals from the
deformed triangles (gather over a vertex → triangle adjacency: deterministic, no atomics). Weights
can also come from a GPU buffer (`recordApply(cmd, BufferSlice)`). Host shaders can evaluate the
same layout themselves with `import cynafr;` (`cynafrMorphPosition`, `cynafrMorphNormal`).

### Training

```sh
cynafr-train --backend auto --preset tiny --sequences 200 --steps 6000 --out face.cynafr
cynafr-train --model face.cynafr --wav line.wav --export-csv line.csv     # animate a recording
```

Training data comes from the built-in **formant synthesiser** (Rosenberg glottal source, Klatt
cascade, fricative noise, plosive phases, nasal murmur, 5 emotions changing pitch, loudness and
expression), which emits the exact ARKit ground truth of every frame (visemes with anticipation and
co-articulation, emotion expressions, voice activity). The loss is
`L1 + 4 · ((p_t − p_{t−1}) − (g_t − g_{t−1}))²` on windows of 8 consecutive frames, split into
CyNNL forward → host loss → backward (`trainStepFromOutputGrad` on the CPU,
`recordTrainForward` / `velocity_loss_grad.slang` / `recordTrainBackward` on the GPU). Sigmoid
targets are encoded to [0.01, 0.99] so that rare channels (mouthClose, smile) never die.

## Tests

`cynafr-tests-cpu` (28 cases, 37 366 assertions, 13 s Release): CRC32 / corruption / round trip of
`.cynafr`; FFT (Parseval, peaks, inverse), Mel, MFCC, resampler; zero-allocation streaming at
16 / 44.1 / 48 kHz; streaming == offline inputs; finite-difference check of the L1 + velocity
gradient, alone and through the CyNNL MLP; One-Euro, gate (mouth exactly 0 in silence), blinks;
morph reference; and behaviour of a model trained in the test (Release only): convergence, silence
< 0.02, A → jawOpen, O/U → funnel/pucker, M/B/P → mouthClose, Happy → smile, Sad / Angry → brows.

`cynafr-tests-vulkan` (exit 77 = skipped without a device): `VkFacialMorph` == CPU reference on a
20k-vertex face (both normal modes), slots and GPU-written weights; GPU batch (gather, forward,
loss gradient) == CPU; CPU/GPU training parity from the same initial network; GPU training on 200
multi-emotion sequences → validation MAE < 0.04, then the model runs in `CpuAfrSession`.

## Results

Measured on a Ryzen 9 7900X, an RTX 3090 and the 7900X's integrated Radeon (2 CUs), Windows,
MSVC 19.40 Release (`cynafr-bench`, `cynafr-tests-*`). The CPU suite also passes on Ubuntu 24.04
with gcc 13 and clang 18 (`-Werror`).

**Quality** (validation set of 24 unseen synthetic utterances, raw network, 6000 steps):

| trainer | MAE (52 ARKit) | voice activity MAE | worst channel MAE | time |
|---|---|---|---|---|
| CPU (Ryzen 9 7900X), Tiny, W = 32, 160 sequences | 0.0044 | 0.016 | 0.028 | 11.3 s (incl. data) |
| RTX 3090, Tiny, W = 64, 200 sequences | 0.0042 | 0.014 | 0.029 | 2.9 s |
| Radeon iGPU, Tiny, W = 64, 200 sequences | 0.0067 | 0.016 | 0.034 | 4.1 s |

CPU/GPU parity: same loss at step 0 (relative difference 1e-5), loss gradient
equal to 6e-11 (max 5.6e-4), loss curves within 0.2 % over the first 50 steps; after 400 steps the
two models differ by 0.001 (RTX 3090) / 0.012 (Radeon) mean absolute weight.

**CPU streaming** (`CpuAfrSession`, 48 kHz input in 10 ms blocks, one thread):

| preset | speakers | µs / frame | µs / 10 ms block, all speakers (p50 / p99) | one-core load |
|---|---|---|---|---|
| Tiny | 1 | 15.1 | 10.5 / 15.9 | 0.09 % |
| Tiny | 4 | 15.4 | 43 / 63 | 0.37 % |
| Tiny | 16 | 15.4 | 176 / 267 | 1.47 % |
| Balanced | 1 | 19.0 | 14.8 / 17.2 | 0.11 % |
| Balanced | 4 | 19.0 | 60 / 65 | 0.46 % |
| Balanced | 16 | 19.1 | 243 / 264 | 1.83 % |

**VkFacialMorph** (52 targets, ~20 active channels, GPU timestamps, p50 / p99 ms):

| vertices | normals | RTX 3090 | Radeon iGPU | CPU reference, 1 thread |
|---|---|---|---|---|
| 20 164 | blended deltas | 0.019 / 0.019 | 0.23 / 0.44 | 1.1 |
| 20 164 | recomputed | 0.020 / 0.022 | 0.19 / 0.23 | 0.7 |
| 50 176 | blended deltas | 0.035 / 0.040 | 0.54 / 1.07 | 5.4 |
| 50 176 | recomputed | 0.031 / 0.033 | 0.47 / 1.02 | 3.6 |

**GPU training throughput** (W = 64 windows × 8 frames per step): Tiny 1550 steps/s (RTX 3090),
1500 (Radeon), 276 on the CPU; Balanced 1615 / 1056 / 81.

Note: the first run on a machine compiles the CyNNL training pipelines in the driver (about 45 s
on the RTX 3090); the driver caches them, later runs create the trainer instantly.

## Limits

- Models are trained and validated on synthetic speech only. The front end (MFCC, energy, ZCR,
  context) is speaker-independent by construction, but quality on real voices has not been
  measured; fine-tuning on recorded speech with captured ARKit curves uses the same
  `appendSequence` / trainer API.
- Mouth shapes follow 12 phoneme classes (A E I O U M B P F V S SH); tongue and subtle lip details
  come only from what those classes imply.
- `VkAfrTrainer` starts from a `CpuNetwork` created with the same seed and uploaded with
  `VkNetwork::uploadFromCpu`: the network `VkNetwork::create` initialises by itself trained much
  slower here (validation MAE 0.055 instead of 0.004 after 6000 steps).

## License

MIT — see `LICENSE`. Every algorithm is implemented from public descriptions (no third-party code).
