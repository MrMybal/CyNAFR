<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual</a><br>
      <a href="https://github.com/MrMybal/CyNAFR">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNAFR</strong><br><sub>Cy Neural Audio to Facial Rig</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br>Source distribution</p>
      <p><sub>CPU: C++20 · GPU: optional Vulkan</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNAFR — Cy Neural Audio to Facial Rig</h1>

Real-time neural lip-sync for game engines and animation tools: mono PCM audio in,
**52 ARKit blendshape weights at 60 Hz** out. C++20, engine-agnostic, built on **CyNNL 0.4.0**,
with optional Slang and Vulkan GPU processing.

> **Source version 0.1.0** — No Alpha, Beta or Stable designation has been established.
> Models are trained on synthetic speech; quality on real recorded voices has not been measured.
> Read the [version notes and known limitations](VERSION.md).

## About CyNAFR

Use one CPU session per speaker to convert microphone blocks into facial poses, or animate
a WAV recording and export its curves to CSV. Train Tiny or Balanced models with the built-in
formant synthesizer. A host engine can apply the 52 morph targets on the GPU using its own
Vulkan device, command buffers and frame scheduling.

```text
Mono PCM → resample 16 kHz → FFT / Mel / MFCC + energy + ZCR
         → temporal context + emotion → CyNNL MLP → 52 ARKit + voice activity
         → One-Euro filter → silence gate → optional blinks → facial rig
```

## Features

- **Streaming:** no heap allocations in `pushAudioAndEval` after session creation; shared,
  immutable models across independent speaker sessions.
- **Expression:** five emotion controls; optional jaw and eye rotations.
- **Training:** CPU and optional GPU training, synthetic targets and L1 plus velocity loss.
- **Morphing:** CPU reference and Vulkan compute, blended or recomputed normals.
- **Models:** versioned `.cynafr` files with CRC32, normalization and post-processing defaults.

The [manual](Documentation/Documentation.html#/en/overview) includes integration, training,
API contracts, the file format and the original performance measurements. Clone or download
the repository and open `Documentation/Documentation.html` locally. GitHub's file viewer
does not execute the HTML reader; keep the entire `Documentation/` folder.

---

## Installation

Build from source with **CMake 3.23+**, a **C++20 compiler** and **CyNNL 0.4.0 or a later version
compatible with the 0.4 API**. The CPU workflow covers Windows/MSVC and Linux/GCC/Clang.
The CPU path requires neither Vulkan nor Slang. GPU features require Vulkan 1.3/1.4 and `slangc`.

## Sources, build and required libraries

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNAFR.git
cd CyNAFR
cmake -S . -B build/cpu -DCYNAFR_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/cpu --config Release
ctest --test-dir build/cpu -C Release --output-on-failure
```

With a single-configuration generator such as Ninja, also pass `-DCMAKE_BUILD_TYPE=Release`.
Check that the CyNNL checkout provides the 0.4 API. An installed CyNNL package can be selected
with `-DCYNAFR_USE_INSTALLED_CYNNL=ON` and its `CMAKE_PREFIX_PATH`.

### Train a model and export animation

Run the built executable (`build/cpu/Release/cynafr-train.exe` with Visual Studio on Windows,
or `build/cpu/cynafr-train` with a single-configuration generator):

```sh
cynafr-train --backend cpu --preset tiny --sequences 200 --steps 6000 --out face.cynafr
cynafr-train --model face.cynafr --wav line.wav --export-csv line.csv
```

### Integrate the library

Use `add_subdirectory` and link `cynafr::core` for streaming, `cynafr::train` for CPU training,
or `cynafr::vk` for GPU morphing/training. Load a model, check the result, then create a session:

```cpp
#include <cynafr/core/session.hpp>

auto loaded = cynafr::AfrModel::load("face.cynafr");
// Handle a failed result before accessing value().
auto model = std::make_shared<const cynafr::AfrModel>(std::move(loaded).value());
auto session = cynafr::CpuAfrSession::create(model, {.inputSampleRate = 48000}).value();
session.setEmotion(cynafr::emotionOneHot(cynafr::Emotion::Happy, 0.7f));
std::array<cynafr::AfrFrame, 8> frames;
auto result = session.pushAudioAndEval(micBlock, frames); // micBlock: span<const float>
for (uint32_t i = 0; i < result.framesWritten; ++i) {
    rig.setWeights(frames[i].weights); // Host rig API; canonical ARKit order
}
// End of the line: session.flush(tail) closes the mouth. During a pause, keep pushing silence.
```

Check `CpuAfrSession::create` for errors too. The [streaming guide](Documentation/Documentation.html#/en/streaming)
covers error handling, buffers and timing. See [GPU morphing](Documentation/Documentation.html#/en/morphing)
for synchronization and the [build guide](Documentation/Documentation.html#/en/build) for options and presets.

---

## License

CyNAFR uses the [MIT License](LICENSE). Its DSP and synthesis algorithms are implemented
from public descriptions; dependency notices remain applicable.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Required neural-network runtime and optional Vulkan backend |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Tests only; bundled by CyNNL or fetched by CMake |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT, per file](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | Optional GPU build through CyNNL |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Optional Vulkan loading through CyNNL |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 with LLVM exception and component notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | External shader compiler for GPU builds |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc), [PrismJS](https://github.com/PrismJS/prism) | [MIT notices](.CyDocBuild/assets/notices/) | Offline manual reader and highlighting, separate from the C++ runtime |
| [Marked](https://github.com/markedjs/marked), [esbuild](https://github.com/evanw/esbuild) | [MIT notices](.CyDocBuild/assets/notices/) | Documentation generation only |

Keep the complete notices supplied by dependencies when distributing their components.
This table indexes their terms without replacing their full texts.

## References and links

- [Offline manual](Documentation/Documentation.html#/en/overview)
- [Model format, Markdown reference](docs/cynafr-format.md)
- [Sources](https://github.com/MrMybal/CyNAFR)
- [Issue tracker](https://github.com/MrMybal/CyNAFR/issues)
- [Version notes](VERSION.md)
