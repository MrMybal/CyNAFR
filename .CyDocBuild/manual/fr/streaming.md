---
id: streaming
title: Animer un rig depuis un flux audio
description: Créer une session par locuteur, fournir du PCM et récupérer des poses ARKit horodatées.
section: Manuel
parent: overview
order: 20
sourceRevision: 2
---

## Créer une session par locuteur {#session}

Liez `cynafr::core`. Fournissez un modèle `.cynafr` entraîné et du PCM mono flottant à la
fréquence déclarée dans `AfrSessionConfig` (8–192 kHz). Convertissez les entrées multicanaux en mono dans l’hôte.

```cpp
#include <cynafr/core/session.hpp>
#include <utility>

int animate(std::span<const float> pcm) {
    auto loaded = cynafr::AfrModel::load("face.cynafr");
    if (!loaded) return 1;
    auto model = std::make_shared<const cynafr::AfrModel>(std::move(loaded).value());
    auto created = cynafr::CpuAfrSession::create(model, {.inputSampleRate = 48000});
    if (!created) return 2;
    auto session = std::move(created).value();
    std::array<cynafr::AfrFrame, 8> frames;
    auto result = session.pushAudioAndEval(pcm, frames);
    for (uint32_t i = 0; i < result.framesWritten; ++i) {
        // Transmettre frames[i].weights au rig, dans l’ordre arkitChannelNames().
    }
    return 0;
}
```

Cet exemple évalue un seul bloc. Pour un flux continu, conservez la session et le tampon entre
les rappels audio. Chargez et créez les objets hors du rappel temps réel. Traitez les `Result`
en échec avant `value()` et journalisez leur statut hors du thread audio.

## Tampons et ordonnancement {#buffers}

`pushAudioAndEval` n’alloue aucune mémoire sur le tas après création. Toutes les images d’analyse
complètes sont évaluées même si le tampon de sortie est trop petit. `framesProduced` compte les
images évaluées ; `framesWritten` compte les images copiées. Si la capacité manque, seules les
plus récentes sont copiées. Dimensionnez la sortie pour le plus grand bloc d’entrée et les
éventuelles images déjà en attente.

Un échantillon NaN ou infini est traité comme 0 et les valeurs finies sont bornées à ±1e6 : un bloc
corrompu ne produit jamais de niveau ni de poids non fini.

Une session conserve un historique et un état de post-traitement mutables : prévoyez une session
par locuteur et synchronisez les accès de l’hôte. Un même `const AfrModel` peut servir à plusieurs
sessions indépendantes sur plusieurs threads. Transférez les poses vers le thread de rendu avec
les mécanismes de l’hôte ; la bibliothèque ne gère pas cette file.

## Pauses et fin de parole {#end}

Les poses suivent le son avec un retard de `latencySeconds()`, et la porte a besoin de silence
pour se fermer. Si les blocs s’arrêtent simplement, les dernières images ne sortent jamais et le
visage **garde sa dernière pose, bouche ouverte**.

- **Tant que la voix peut reprendre** (micro ouvert, pause, détection de voix, paquets perdus),
  continuez à envoyer des blocs de zéros au rythme habituel. Les clignements automatiques en ont
  aussi besoin : ils avancent avec le flux.
- **À la fin d’une réplique**, appelez `flush`. Il ajoute lui-même le silence et s’arrête quand
  les derniers sons sont sortis et que la bouche est fermée.

```cpp
std::vector<cynafr::AfrFrame> tail(session.maxFlushFrames()); // à allouer avec la session
auto end = session.flush(tail);
// Jouer tail[0 .. end.framesWritten) selon timeSeconds puis, avant la réplique suivante :
session.reset();
```

`flush` n’alloue rien et rend toutes ses images d’un coup : 15 à 20, soit un tiers de seconde,
avec la porte par défaut. Jouez-les selon `timeSeconds` ; n’appliquer que la dernière ferme la
bouche brutalement. Un deuxième `flush` ne fait rien tant qu’aucun son n’arrive. Sans `reset`, le
flux reprend après le silence ajouté et `timeSeconds` en tient compte. Si la porte est désactivée,
`flush` s’arrête quand le réseau n’entend plus que du silence : la bouche prend alors la pose que
le modèle donne au silence.

## Temps et émotion {#timing}

`AfrFrame::timeSeconds` désigne le centre de la fenêtre d’analyse dans le temps d’entrée ; `index`
est l’indice d’analyse. La latence algorithmique comprend une demi-fenêtre, l’anticipation et le
rééchantillonnage : environ 46 ms à 48 kHz avec une anticipation de 2 images. `latencySeconds()`
donne la valeur de la session ; blocs audio, files et rendu ajoutent leur propre latence.

```cpp
session.setEmotion(cynafr::emotionOneHot(cynafr::Emotion::Happy, 0.7f));
```

Appelez `reset()` pour commencer un flux sans rapport avec le précédent. Gardez les paramètres
du modèle immuables pendant son utilisation. La sortie contient aussi `jawPitch`, `jawYaw`,
`eyeLeft` et `eyeRight` en radians, dérivés des poids ; adaptez axes et signes à votre rig.

## Stabilisation {#postprocess}

Le filtre One-Euro et la porte de silence sont activés par défaut ; les clignements automatiques
sont **désactivés par défaut**. Le filtre utilise une coupure minimale de 1,2 Hz, un bêta de 6
et une coupure de dérivée de 1 Hz. La porte utilise −48 dBFS, un seuil vocal de 0,3, un maintien
de 10 images, une attaque de 1 et une fermeture de 4. Elle ramène l’articulation à exactement
zéro après maintien et fermeture ; expression et clignements facultatifs peuvent rester actifs.

Renseignez `AfrSessionConfig::post` pour personnaliser `PostProcessConfig`, dont `enableAutoBlink`.
`create` renvoie `InvalidArgument` si un réglage sort des plages de `validatePostProcessConfig` :
nombres finis, coupures > 0, bêta ≥ 0, 600 images au plus pour maintien, attaque et fermeture.
`lastRawOutput()` expose la dernière sortie décodée avant stabilisation. Consultez le
[dépannage](doc:troubleshooting#silence) si la bouche reste fermée pendant la parole.
