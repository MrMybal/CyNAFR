<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel</a><br>
      <a href="https://github.com/MrMybal/CyNAFR">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNAFR</strong><br><sub>Cy Neural Audio to Facial Rig</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br>Distribution source</p>
      <p><sub>CPU : C++20 · GPU : Vulkan facultatif</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNAFR — Cy Neural Audio to Facial Rig</h1>

Synchronisation labiale neuronale en temps réel pour les moteurs de jeu et outils d’animation :
audio PCM mono en entrée, **52 poids de blendshapes ARKit à 60 Hz** en sortie. C++20,
indépendant du moteur, fondé sur **CyNNL 0.4.0**, avec traitement GPU Slang et Vulkan facultatif.

> **Version source 0.1.0** — Aucun statut Alpha, Beta ou Stable n’a été établi.
> Les modèles sont entraînés sur de la parole synthétique ; la qualité sur des voix réelles
> enregistrées n’a pas été mesurée. Consultez les [notes de version et limites connues](VERSION.fr.md).

## À propos de CyNAFR

Utilisez une session CPU par locuteur pour convertir les blocs du microphone en poses faciales,
ou animez un enregistrement WAV et exportez ses courbes en CSV. Entraînez des modèles Tiny ou
Balanced avec le synthétiseur à formants intégré. Le moteur hôte peut appliquer les 52 cibles
de morphing sur GPU avec son propre périphérique Vulkan, ses commandes et son ordonnancement.

```text
PCM mono → rééchantillonnage 16 kHz → FFT / Mel / MFCC + énergie + ZCR
         → contexte temporel + émotion → MLP CyNNL → 52 ARKit + activité vocale
         → filtre One-Euro → porte de silence → clignements facultatifs → rig facial
```

## Fonctionnalités

- **Flux audio :** aucune allocation sur le tas dans `pushAudioAndEval` après création
  de la session ; modèles immuables partagés entre sessions indépendantes.
- **Expression :** cinq commandes d’émotion ; rotations de mâchoire et d’yeux facultatives.
- **Entraînement :** CPU et GPU facultatif, cibles synthétiques et perte L1 avec vitesse.
- **Déformation :** référence CPU et calcul Vulkan, normales mélangées ou recalculées.
- **Modèles :** fichiers `.cynafr` versionnés avec CRC32, normalisation et post-traitement par défaut.

Le [manuel](Documentation/Documentation.html#/fr/overview) détaille l’intégration, l’entraînement,
les contrats d’API, le format et les mesures de performances d’origine. Clonez ou téléchargez
le dépôt puis ouvrez `Documentation/Documentation.html` localement. L’afficheur de fichiers
de GitHub n’exécute pas le lecteur HTML ; conservez tout le dossier `Documentation/`.

---

## Installation

Compilez les sources avec **CMake 3.23+**, un **compilateur C++20** et **CyNNL 0.4.0 ou une
version ultérieure compatible avec l’API 0.4**. Le workflow CPU couvre Windows/MSVC et
Linux/GCC/Clang. Le traitement CPU ne nécessite ni Vulkan ni Slang. Les fonctions GPU
demandent Vulkan 1.3/1.4 et `slangc`.

## Sources, compilation et bibliothèques nécessaires

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNAFR.git
cd CyNAFR
cmake -S . -B build/cpu -DCYNAFR_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/cpu --config Release
ctest --test-dir build/cpu -C Release --output-on-failure
```

Avec un générateur à configuration unique comme Ninja, ajoutez `-DCMAKE_BUILD_TYPE=Release`.
Vérifiez que la copie de CyNNL fournit l’API 0.4. Un paquet CyNNL installé peut être sélectionné
avec `-DCYNAFR_USE_INSTALLED_CYNNL=ON` et son `CMAKE_PREFIX_PATH`.

### Entraîner un modèle et exporter une animation

Lancez l’exécutable compilé (`build/cpu/Release/cynafr-train.exe` sous Windows avec Visual Studio,
ou `build/cpu/cynafr-train` avec un générateur à configuration unique) :

```sh
cynafr-train --backend cpu --preset tiny --sequences 200 --steps 6000 --out face.cynafr
cynafr-train --model face.cynafr --wav line.wav --export-csv line.csv
```

### Intégrer la bibliothèque

Utilisez `add_subdirectory`, puis liez `cynafr::core` pour le flux audio, `cynafr::train` pour
l’entraînement CPU, ou `cynafr::vk` pour le GPU. Chargez un modèle, vérifiez le résultat puis créez une session :

```cpp
#include <cynafr/core/session.hpp>

auto loaded = cynafr::AfrModel::load("face.cynafr");
// Traiter un résultat en échec avant d’accéder à value().
auto model = std::make_shared<const cynafr::AfrModel>(std::move(loaded).value());
auto session = cynafr::CpuAfrSession::create(model, {.inputSampleRate = 48000}).value();
session.setEmotion(cynafr::emotionOneHot(cynafr::Emotion::Happy, 0.7f));
std::array<cynafr::AfrFrame, 8> frames;
auto result = session.pushAudioAndEval(micBlock, frames); // micBlock : span<const float>
for (uint32_t i = 0; i < result.framesWritten; ++i) {
    rig.setWeights(frames[i].weights); // API du rig hôte ; ordre ARKit canonique
}
// Fin de réplique : session.flush(tail) ferme la bouche. Pendant une pause, continuez à envoyer du silence.
```

Vérifiez aussi les erreurs de `CpuAfrSession::create`. Le [guide du flux audio](Documentation/Documentation.html#/fr/streaming)
explique les erreurs, les tampons et la synchronisation. Consultez la [déformation GPU](Documentation/Documentation.html#/fr/morphing)
pour les contraintes Vulkan et le [guide de compilation](Documentation/Documentation.html#/fr/build) pour les options et préréglages.

---

## Licence

CyNAFR utilise la [licence MIT](LICENSE). Ses algorithmes DSP et de synthèse sont implémentés
à partir de descriptions publiques ; les notices des dépendances restent applicables.

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Exécution neuronale nécessaire et moteur Vulkan facultatif |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Tests uniquement ; fourni par CyNNL ou téléchargé par CMake |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT selon le fichier](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | Compilation GPU facultative via CyNNL |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Chargement Vulkan facultatif via CyNNL |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 avec exception LLVM et notices des composants](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilateur de shaders externe pour le GPU |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc), [PrismJS](https://github.com/PrismJS/prism) | [Notices MIT](.CyDocBuild/assets/notices/) | Lecteur du manuel et coloration, distincts de l’exécution C++ |
| [Marked](https://github.com/markedjs/marked), [esbuild](https://github.com/evanw/esbuild) | [Notices MIT](.CyDocBuild/assets/notices/) | Génération documentaire uniquement |

Conservez les notices complètes fournies par les dépendances lors de leur distribution.
Ce tableau répertorie les conditions sans remplacer leurs textes.

## Références et liens

- [Manuel hors ligne](Documentation/Documentation.html#/fr/overview)
- [Format du modèle, référence Markdown](docs/cynafr-format.md)
- [Sources](https://github.com/MrMybal/CyNAFR)
- [Suivi des problèmes](https://github.com/MrMybal/CyNAFR/issues)
- [Notes de version](VERSION.fr.md)
