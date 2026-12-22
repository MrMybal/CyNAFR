---
id: format
title: Format du modèle .cynafr
description: Structure binaire de version 1, normalisation des entrées et règles de validation.
section: Référence
parent: api
order: 60
sourceRevision: 2
---

Un fichier `.cynafr` contient tout ce qu’un `CpuAfrSession` utilise pour animer un visage :
réseau CyNNL, normalisation audio, post-traitement par défaut et métadonnées fixant le frontal
utilisé à l’entraînement. `cynafr::AfrModel` assure lecture et écriture
(`include/cynafr/core/model.hpp`, `src/core/model.cpp`).

Entiers et flottants sont **little-endian** ; les flottants sont IEEE-754 binary32. Les CRC
utilisent CRC-32 ISO-HDLC, polynôme 0xEDB88320, XOR initial et final 0xFFFFFFFF (`cynnl::crc32`).

## Organisation {#layout}

```text
offset 0     CynafrFileHeader               64 octets
offset 64    CynafrSectionEntry[5]          5 × 32 octets
             remplissage nul jusqu’au prochain multiple de 64
             charges de sections alignées sur 64 octets et complétées de zéros
             totalFileSize = fin de la dernière charge complétée
```

### En-tête, 64 octets {#header}

| Offset | Type | Champ | Valeur |
| --- | --- | --- | --- |
| 0 | char[8] | magic | `"CYNAFR\0\n"` |
| 8 | u32 | formatVersion | 1, égalité stricte requise |
| 12 | u32 | flags | 0 |
| 16 | u32 | headerSize | 64 |
| 20 | u32 | sectionCount | 5 |
| 24 | u64 | totalFileSize | Taille en octets, au plus 256 MiB |
| 32 | u32 | payloadCrc32 | CRC des octets `[64, totalFileSize)`, table et remplissage compris |
| 36 | u32 | headerCrc32 | CRC des octets `[0, 36)` |
| 40 | u8[24] | reserved | 0 |

### Entrée de section, 32 octets {#entry}

| Offset | Type | Champ |
| --- | --- | --- |
| 0 | char[4] | tag : `META`, `NORM`, `POST`, `CHAN`, `NNET` |
| 4 | u32 | flags, 0 |
| 8 | u64 | offset, multiple de 64, dans le fichier après la table |
| 16 | u64 | byteSize |
| 24 | u32 | CRC32 de la charge |
| 28 | u32 | reserved, 0 |

Chaque tag apparaît une seule fois. Les sections ne peuvent pas se chevaucher.

## Sections {#sections}

### META, 64 octets {#meta}

| Offset | Type | Champ | Valeur de version 1 |
| --- | --- | --- | --- |
| 0 | u32 | preset | 0 = Tiny (2 × 32), 1 = Balanced (3 × 64) |
| 4 | u32 | lookahead | Images futures vues par le réseau, 0–2 |
| 8 | u32 | sampleRate | 16000 |
| 12 | u32 | frameRate | 60 |
| 16 | u32 | inputDim | 64 |
| 20 | u32 | outputDim | 53, dont 52 ARKit et activité vocale |
| 24 | u32 | channelCount | 52 |
| 28 | u32 | emotionCount | 5 |
| 32 | u32 | baseFeatureDim | 15 |
| 36 | u32 | melBands | 26 |
| 40 | u32 | mfccCount | 13 |
| 44 | u32 | fftSize | 512 |
| 48 | u32 | windowSamples | 400 |
| 52 | u32 | trainedSteps | Informatif |
| 56 | f32 | trainLoss | Informatif |
| 60 | f32 | validationMae | Informatif |

Le lecteur rejette avec `Unsupported` les constantes de frontal différentes des siennes :
le réseau recevrait des caractéristiques différentes de celles de son entraînement.

### NORM, 432 octets {#norm}

`mean[54]` puis `invStd[54]` en f32 : l’entrée `i < 54` devient `(x_i - mean_i) * invStd_i`.
Toutes les valeurs sont finies et les `invStd` positifs. Les entrées 54–63 ne sont pas normalisées.

| Plage | Contenu des 64 entrées réseau |
| --- | --- |
| 0–14 | Image courante : MFCC c0–c12, RMS dBFS, ZCR |
| 15–29 | Pente par moindres carrés des 15 caractéristiques de t−2 à t+lookahead |
| 30–37 | Moyenne des caractéristiques clés c0–c5, RMS, ZCR de t−5 à t−3 |
| 38–45 | Moyenne des caractéristiques clés de t−2 à t−1 |
| 46–53 | Moyenne des caractéristiques clés de t+1 à t+lookahead ; image t si lookahead = 0 |
| 54–58 | Émotion : neutral, happy, angry, sad, surprised, chacune entre 0 et 1 |
| 59–63 | 0 |

### POST, 64 octets {#post}

| Offset | Type | Champ |
| --- | --- | --- |
| 0 | u32 | flags : bit 0 filtre One-Euro, bit 1 porte de silence, bit 2 clignement ; autres bits à 0 |
| 4 | f32 | One-Euro minCutoffHz |
| 8 | f32 | One-Euro beta |
| 12 | f32 | One-Euro derivativeCutoffHz |
| 16 | f32 | Seuil de porte en dBFS |
| 20 | f32 | Seuil d’activité vocale de la porte |
| 24 | u32 | Images de maintien |
| 28 | u32 | Images d’attaque |
| 32 | u32 | Images de fermeture |
| 36 | f32 | Intervalle minimal des clignements en s |
| 40 | f32 | Intervalle maximal des clignements en s |
| 44 | f32 | Durée de fermeture du clignement en s |
| 48 | f32 | Durée de maintien du clignement en s |
| 52 | f32 | Durée d’ouverture du clignement en s |
| 56 | u64 | Graine aléatoire des clignements |

Tous les flottants sont finis, les deux coupures sont > 0, le bêta est >= 0 et les trois nombres
d’images de la porte valent au plus 600 (`cynafr::validatePostProcessConfig`).

### CHAN {#chan}

Les 52 noms de canaux ARKit dans l’ordre de sortie, chacun terminé par `'\n'`
(`eyeBlinkLeft\n...tongueOut\n`). La version 1 exige l’ordre canonique de `cynafr::ArkitChannel`.
La table permet aux outils d’associer les sorties au rig par nom sans lier CyNAFR.

### NNET {#nnet}

Image réseau `.cynnl` de CyNNL 0.4 (`cynnl::serializeNetwork`, poids principaux et EMA),
avec `LossType::External`, encodage Identity(64), couches cachées ReLU et 53 sorties sigmoïdes.
Les sorties `y` sont décodées avec la marge `m = 0.01` :
`w = clamp((y - m) / (1 - 2m), 0, 1)`.

## Ordre de validation à la lecture {#validation}

1. Taille de 64 octets à 256 MiB ; signature ; `formatVersion == 1` ; `headerSize == 64` ;
   `sectionCount == 5` ; taille exacte ; CRC d’en-tête et de charge.
2. Table : tags connus et uniques, offsets alignés dans le fichier, absence de chevauchement,
   CRC de chaque section.
3. Tailles `META`, `NORM`, `POST` ; constantes du frontal ; table `CHAN` ; valeurs `NORM` finies ; plages `POST`.
4. `NNET` via `cynnl::deserializeNetwork`, avec ses CRC et contrôles, dimensions 64 → 53.

Tout échec renvoie `InvalidFormat`, ou `Unsupported` pour un frontal incompatible ; aucun
chargement partiel n’est renvoyé. `AfrModel::save` écrit dans `<path>.tmp` puis renomme le fichier
pour éviter qu’une interruption ne laisse un modèle tronqué à sa destination.
