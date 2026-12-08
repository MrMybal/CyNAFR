---
id: licenses
title: Licenses and components
description: CyNAFR's license and the scope of runtime, GPU, test and documentation dependencies.
section: Reference
parent: overview
order: 90
revision: 1
---

## CyNAFR {#cynafr}

CyNAFR is licensed under MIT. The complete text is included with this manual as
[CyNAFR.txt](assets/notices/CyNAFR.txt). Its FFT, Mel filterbank, resampler and formant synthesis
are implemented from public algorithm descriptions.

## Components {#components}

| Component | Terms | Scope |
| --- | --- | --- |
| CyNNL 0.4.0 | [MIT](assets/notices/CyNNL.txt) | Required neural runtime; optional GPU backend |
| doctest 2.4.11 | [MIT](assets/notices/doctest.txt) | Tests only |
| Vulkan-Headers | [Apache-2.0 / MIT, per file](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | Optional GPU build |
| volk | [MIT](assets/notices/volk.txt) | Optional Vulkan loading via CyNNL |
| Slang | [Apache-2.0 with LLVM exception and component notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | External shader compiler |
| CyDoc 0.2.0 | [MIT](assets/notices/CyDoc.txt) | Offline documentation reader |
| PrismJS | [MIT](assets/notices/PrismJS.txt) | Documentation syntax highlighting |
| Marked | [MIT](assets/notices/Marked.txt) | Documentation compilation only |
| esbuild | [MIT](assets/notices/esbuild.txt) | Documentation bundling only |

The table indexes the applicable texts. Preserve the full notices distributed with each
dependency when shipping its components. GPU tools and documentation-generation tools are
separate from the core CPU runtime. The manual's MIT tooling does not change CyNAFR's own license.
