---
id: training
title: Entraîner et exporter une animation
description: Entraîner un modèle synthétique, animer un WAV ou fournir des cibles capturées.
section: Manuel
parent: overview
order: 30
sourceRevision: 1
---

## Entraîner un premier modèle {#quickstart}

Compilez `cynafr-train`, puis lancez-le depuis son dossier ou indiquez son chemin complet :

```sh
cynafr-train --backend cpu --preset tiny --sequences 200 --steps 6000 --out face.cynafr
```

Le fichier `.cynafr` obtenu contient le réseau, la normalisation audio et les valeurs de
post-traitement. Pour produire une démonstration audio avec ses courbes, ajoutez
`--export-wav demo.wav --export-csv demo.csv`. Le WAV de sortie est en PCM 16 bits.
Le synthétiseur à formants génère localement les données d’entraînement.

## Options de ligne de commande {#options}

| Option | Valeur par défaut / sens |
| --- | --- |
| `--backend auto\|gpu\|cpu` | auto ; GPU si disponible dans une compilation Vulkan |
| `--preset tiny\|balanced` | tiny ; 2 × 32 ou 3 × 64 unités cachées |
| `--sequences N`, `--validation N` | 200 énoncés d’entraînement / 24 de validation |
| `--steps N` | 6000 étapes d’optimisation |
| `--batch W` | 32 fenêtres CPU / 64 GPU par étape |
| `--window T` | 8 images consécutives par fenêtre ; au moins 2 |
| `--lr X` | Taux d’apprentissage Adam 0,004 |
| `--lookahead L` | 2 images futures ; plage 0–2 |
| `--seed S` | 1 ; graine des données et de l’initialisation |
| `--device NAME` | Filtre du nom de périphérique Vulkan |
| `--out FILE` | `cynafr_model.cynafr` |
| `--emotion NAME` | neutral ; aussi happy, angry, sad, surprised |
| `--log-every N` | 500 étapes |

Utilisez `--backend auto` ou `--backend gpu` avec l’exécutable Vulkan pour entraîner sur GPU.
La première compilation des pipelines par le pilote peut être beaucoup plus longue que les
exécutions suivantes utilisant le cache.

## Animer un enregistrement {#export}

```sh
cynafr-train --model face.cynafr --wav line.wav --export-csv line.csv --emotion happy
```

`--model` évite l’entraînement. L’entrée WAV accepte le PCM entier 8/16/24/32 bits et flottant
32/64 bits ; les canaux sont moyennés en mono. Le MP3 et les WAV compressés ne sont pas décodés.
Le CSV contient `frame,time_s,voice_activity,rms_db,gate`, puis les 52 noms de canaux canoniques.
Importez les courbes par nom dans votre outil d’animation ou moteur ; CyNAFR ne fournit pas d’importeur DCC.

En C++, appelez `evaluateClip(model, pcm, config)`, puis `writeFramesCsv`. L’évaluation vide
l’anticipation avec du silence et renvoie les images dont le centre appartient au clip.

## Cibles synthétiques et perte {#loss}

Le synthétiseur combine une source glottale de Rosenberg, une cascade de formants Klatt,
du bruit fricatif, des phases plosives et un murmure nasal. Cinq émotions font varier hauteur,
intensité et expressions. Les cibles sont alignées, avec anticipation et coarticulation.
La perte est `L1 + 4 × ((p_t − p_(t−1)) − (g_t − g_(t−1)))²` sur des images consécutives.
Les cibles sigmoïdes utilisent la marge [0,01 ; 0,99], décodée vers [0 ; 1] à l’inférence.

Le CPU utilise une passe avant, la perte sur l’hôte puis `trainStepFromOutputGrad`. Le GPU utilise
`recordTrainForward`, `velocity_loss_grad` et `recordTrainBackward`. `VkAfrTrainer` initialise
un `CpuNetwork` avec la graine choisie puis le transfère avec `VkNetwork::uploadFromCpu` ; un
réseau initialisé séparément sur GPU convergeait plus lentement dans les mesures d’origine.

## Fournir des cibles enregistrées {#recorded}

La CLI entraîne sur la parole synthétique. Pour exploiter des captures réelles, utilisez l’API C++ :
rééchantillonnez l’audio à 16 kHz, puis appelez `appendSequence` avec 53 valeurs par image
d’analyse (52 ARKit et activité vocale). Fournissez au moins `analysisFrameCount(pcm16k.size())`
images. Alignez les horodatages de capture sur les centres d’analyse et séparez les séquences
d’entraînement de celles de validation.

`makeTrainingSet` crée les fenêtres normalisées. Réutilisez la normalisation d’entraînement
pour la validation, puis créez `CpuAfrTrainer` ou `VkAfrTrainer` et exportez un modèle.
Consultez les [contrats d’API](doc:api#training).
