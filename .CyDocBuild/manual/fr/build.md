---
id: build
title: Compiler et intégrer
description: Configurer les cibles CPU ou Vulkan et lier CyNAFR à un hôte C++.
section: Manuel
parent: overview
order: 10
sourceRevision: 1
---

## Prérequis {#requirements}

Utilisez CMake 3.23+, un compilateur C++20 et CyNNL ≥ 0.4.0 compatible avec son API 0.4.
Les sources utilisent par défaut les dossiers voisins `CyNAFR/` et `CyNNL/`. Les tests emploient
doctest 2.4.11, en priorité fourni par CyNNL, sinon téléchargé par CMake FetchContent.
Les préréglages CMake demandent CMake 3.25+ (schéma 6) et Ninja.

## Compilation CPU {#cpu}

```sh
cmake -S . -B build/cpu -DCYNAFR_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/cpu --config Release
ctest --test-dir build/cpu -C Release --output-on-failure
```

Avec Ninja ou Makefiles, précisez `-DCMAKE_BUILD_TYPE=Release` à la configuration. Visual Studio
place les exécutables dans `build/cpu/Release/` ; un générateur à configuration unique les place
directement dans `build/cpu/`. Le fonctionnement CPU ne demande ni SDK Vulkan, ni GPU, ni compilateur Slang.

## Compilation Vulkan {#vulkan}

Installez les en-têtes et le chargement Vulkan 1.3/1.4 ainsi que `slangc`, puis configurez :

```sh
cmake -S . -B build/vk -DCYNAFR_ENABLE_VULKAN=ON -DCYNNL_DIR=../CyNNL
cmake --build build/vk --config Release
```

CyNNL recherche `slangc` ; renseignez `CYNNL_SLANGC_PATH` si nécessaire. Les shaders utilisent
`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`. L’exécution GPU demande
un périphérique Vulkan et un pilote adaptés. Pour l’intégration de la bibliothèque, CyNAFR
emprunte le contexte de l’hôte au lieu de créer un périphérique.

## Options et cibles {#options}

| Option | Valeur par défaut / rôle |
| --- | --- |
| `CYNAFR_ENABLE_VULKAN` | ON ; déformation et entraînement GPU |
| `CYNAFR_EMBED_SPIRV` | ON ; OFF demande de distribuer les fichiers `.spv` externes |
| `CYNAFR_BUILD_TESTS` | ON si le projet est à la racine |
| `CYNAFR_BUILD_BENCHMARKS` | ON si le projet est à la racine |
| `CYNAFR_BUILD_TOOLS` | ON si le projet est à la racine |
| `CYNAFR_WARNINGS_AS_ERRORS` | OFF ; activer les diagnostics stricts du compilateur |
| `CYNAFR_USE_INSTALLED_CYNNL` | OFF ; ON sélectionne `find_package(CyNNL 0.4 CONFIG)` |

Préréglages : `cpu-release`, `cpu-debug`, `vk-release`, `vk-external-spirv`.
Lancez `cmake --preset cpu-release`, `cmake --build --preset cpu-release`, puis
`ctest --preset cpu-release` dans un environnement de compilation compatible avec Ninja.

| Cible | Alias | Contenu |
| --- | --- | --- |
| `cynafr_core` | `cynafr::core` | DSP, modèle, session, post-traitement, WAV, déformation CPU et export |
| `cynafr_train` | `cynafr::train` | Jeu de données, perte et entraînement CPU |
| `cynafr_vk` | `cynafr::vk` | Déformation/entraînement Vulkan et programmes SPIR-V |
| `cynafr-train` | — | Outil d’entraînement et d’export |
| `cynafr-tests-cpu`, `cynafr-tests-vulkan`, `cynafr-bench` | — | Tests et mesures |

## Lier un hôte {#host}

Définissez `CYNNL_DIR` avant d’ajouter CyNAFR, ou sélectionnez un paquet CyNNL installé et
son `CMAKE_PREFIX_PATH`. CyNAFR consomme CyNNL sans le modifier.

```cmake
set(CYNAFR_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNAFR)
target_link_libraries(my_host PRIVATE cynafr::core)
```

Utilisez `<cynafr/core/session.hpp>` pour le flux audio, `<cynafr/train/trainer.hpp>` pour
l’entraînement et `<cynafr/vk/facial_morph.hpp>` pour le GPU. Distribuez le modèle et tout le
dossier `Documentation/` avec votre application, ainsi que les SPIR-V externes si leur intégration est désactivée.
