---
id: morphing
title: Appliquer les cibles de morphing
description: Déformer positions et normales sur CPU ou avec le périphérique Vulkan de l’hôte.
section: Manuel
parent: overview
order: 40
sourceRevision: 2
---

## Préparer le rig {#rig}

Fournissez un `MorphMesh` avec positions/normales de base et 52 deltas de cibles dans l’ordre
ARKit canonique. `arkitChannelNames()` permet de faire la correspondance par nom sans dépendre
de l’ordre d’un exporteur. Les poids sont 52 flottants entre 0 et 1 ;
un poids NaN ou infini compte comme 0, sur CPU comme sur GPU. `applyMorphCpu` fournit
la référence CPU de déformation.

## Intégration Vulkan {#gpu}

Liez `cynafr::vk`. L’hôte fournit un `cynnl::vk::VkContext` construit depuis son périphérique
existant, une file et un pool de commandes compatibles ainsi qu’un maillage.
Vérifiez chaque `Result` ou `Status` renvoyé.

```cpp
#include <cynafr/vk/facial_morph.hpp>

auto created = cynafr::vk::VkFacialMorph::create(ctx, queue, pool, mesh,
    {.normalMode = cynafr::MorphNormalMode::BlendDeltas, .weightSlots = 3});
// Après vérification de created :
auto morph = std::move(created).value();
// Réutiliser un emplacement après la fin de son utilisation GPU précédente.
auto written = morph.setWeights(frameSlot, frame.weights);
auto recorded = morph.recordApply(cmd, frameSlot);
// Lier morph.outputPositions() / morph.outputNormals() au rendu de l’hôte.
```

`create` transfère le maillage de façon synchrone. Chaque emplacement de poids visible par
l’hôte contient 208 octets. CyNAFR ne crée ni instance ni périphérique Vulkan. Pour des poids
écrits par une passe GPU, utilisez `recordApply(cmd, BufferSlice)` avec un tampon de 52 flottants.

## Normales et synchronisation {#normals}

`BlendDeltas` mélange les deltas de normales fournis en une passe. `Recompute` utilise trois
passes : déformation des positions, normales de faces puis rassemblement des normales lissées
par adjacency sommet-triangles. Le rassemblement est déterministe et sans opérations atomiques.

Attendez la fin des lectures GPU d’un emplacement avant de le réécrire sur CPU. `recordApply`
enregistre les barrières avant écrasement des sorties et après les écritures de calcul pour
les lectures suivantes. L’hôte gère toujours soumissions, fences, durée de vie des commandes
et synchronisation entre files. Les tampons de sortie appartiennent à l’objet de morphing ;
ne le détruisez pas pendant son utilisation par des commandes.

## Distribution des shaders {#shaders}

Avec `CYNAFR_EMBED_SPIRV=ON`, les shaders sont intégrés. Avec OFF, distribuez les `.spv`
compilés et fournissez une `SpirvLibrary` / `IShaderBinarySource`. Les shaders Slang publics
peuvent utiliser `import cynafr;` depuis `shaders/public`, puis `cynafrMorphPosition` et
`cynafrMorphNormal`. Consultez les [options](doc:build#options) et [performances](doc:performance#morphing).
