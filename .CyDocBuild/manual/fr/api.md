---
id: api
title: Contrats de l’API publique
description: En-têtes publics, signatures principales, entrées, sorties et propriété des ressources.
section: Référence
parent: overview
kind: api
order: 50
sourceRevision: 2
---

## Modèles {#model}

Incluez `<cynafr/core/model.hpp>` et liez `cynafr::core`.

```cpp
static Result<AfrModel> AfrModel::load(const std::filesystem::path& path);
static Result<AfrModel> AfrModel::deserialize(std::span<const uint8_t> bytes);
Status AfrModel::save(const std::filesystem::path& path) const;
Result<std::vector<uint8_t>> AfrModel::serialize() const;
Status AfrModel::inferRaw(std::span<const float> inputs,
                         std::span<float> outputs, uint32_t count) const;
```

`load` et `deserialize` ne renvoient un modèle qu’après validation complète. `save` écrit un
fichier temporaire puis le renomme. `inferRaw` consomme `count × 64` entrées normalisées et
produit `count × 53` sorties décodées avant post-traitement. Cette méthode alloue un espace de
travail à chaque appel ; utilisez une session sur le thread audio. `create(info, seed)` crée
un modèle non entraîné. `fromNetwork` et `serialize` appliquent à la normalisation et aux réglages
les contrôles d’un fichier : `load` ne refuse aucun modèle enregistré. Consultez le [format de fichier](doc:format).

## Flux audio et sortie hors ligne {#session}

Incluez `<cynafr/core/session.hpp>` ou `<cynafr/core/offline.hpp>`.

```cpp
static Result<CpuAfrSession> CpuAfrSession::create(
    std::shared_ptr<const AfrModel> model, const AfrSessionConfig& cfg = {});
AfrPushResult CpuAfrSession::pushAudioAndEval(
    std::span<const float> pcm, std::span<AfrFrame> out) noexcept;
AfrPushResult CpuAfrSession::flush(std::span<AfrFrame> out) noexcept;
uint32_t CpuAfrSession::maxFlushFrames() const noexcept;
Result<std::vector<AfrFrame>> evaluateClip(
    std::shared_ptr<const AfrModel> model, std::span<const float> pcm,
    const AfrSessionConfig& cfg = {});
Status writeFramesCsv(const std::filesystem::path& path, std::span<const AfrFrame> frames);
```

La session possède l’état DSP mutable préalloué et partage un modèle constant. Si `out` est trop
petit, il reçoit les images les plus récentes ; vérifiez les deux compteurs de `AfrPushResult`.
`flush` termine une réplique : il ajoute du silence jusqu’à fermer la bouche, en `maxFlushFrames()`
images au plus.
`evaluateClip` alloue un vecteur et vide l’anticipation. Les deux utilisent `cfg.inputSampleRate`.
`AfrFrame` fournit 52 poids, temps/indice, activité vocale, RMS, porte et rotations dérivées.
Consultez le [flux audio](doc:streaming#buffers) et la [fin de parole](doc:streaming#end).

## Données et entraînement {#training}

Incluez `<cynafr/train/dataset.hpp>` et `<cynafr/train/trainer.hpp>`, liez `cynafr::train`.

```cpp
Status appendSequence(AfrDataset& dataset, std::span<const float> pcm16k,
                      std::span<const float> targets, const EmotionVector& emotion);
Result<AfrTrainingSet> makeTrainingSet(const AfrDataset& dataset,
    uint32_t lookahead, uint32_t windowLength, const FeatureNormalization* norm = nullptr);
static Result<CpuAfrTrainer> CpuAfrTrainer::create(
    const AfrTrainConfig& cfg, std::shared_ptr<const AfrTrainingSet> set);
Result<float> CpuAfrTrainer::step();
Result<AfrModel> CpuAfrTrainer::exportModel(
    const PostProcessConfig& post = {}, float validationMae = 0.0f) const;
```

`appendSequence` attend du mono 16 kHz et au moins `analysisFrameCount(pcm16k.size()) × 53`
flottants cibles ; une image cible manquante produit une erreur. `makeTrainingSet` calcule
la normalisation si `norm` est nul, sinon la réutilise. Les fenêtres restent dans leur séquence.
`step` renvoie la perte avant mise à jour. `exportModel` capture le réseau entraîné avec sa
normalisation et ses métadonnées.

## Interfaces Vulkan {#vulkan}

Incluez `<cynafr/vk/facial_morph.hpp>` ou `<cynafr/vk/gpu_trainer.hpp>` et liez `cynafr::vk`.
`VkFacialMorph::create` renvoie un propriétaire déplaçable des tampons de maillage et de sortie ;
`setWeights` et les deux surcharges de `recordApply` renvoient un `Status`. Les tranches de
sortie restent la propriété de l’objet. `VkAfrTrainer` entraîne les lots GPU avec le contexte
hôte et les passes séparées de CyNNL. Aucune interface ne prend possession du périphérique.
Consultez la [déformation](doc:morphing#gpu).

## Vocabulaire partagé {#types}

`Result<T>`, `Status` et `StatusCode` sont des alias CyNNL. Vérifiez les résultats avant l’accès
aux valeurs. `ArkitWeights` contient 52 flottants ; `EmotionVector` en contient 5.
`emotionOneHot` construit un vecteur de commande et `arkitChannelNames()` fournit l’ordre des
sorties. Le module Slang public `cynafr` définit les fonctions de déformation GPU.
Cette référence présente les contrats plutôt que des copies d’implémentation.
