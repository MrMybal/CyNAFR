---
id: performance
title: Mesures de performances
description: Qualité synthétique, flux CPU et déformation GPU mesurés à l’origine du projet.
section: Référence
parent: overview
order: 70
sourceRevision: 1
---

## Contexte des mesures {#context}

Ces mesures d’origine du projet sont conservées comme repères et n’ont pas été répétées pour
cette mise à jour documentaire. Les résultats dépendent du matériel, des pilotes et de la
charge. Ils ne démontrent pas la qualité sur des voix réelles enregistrées.

Mesures sur Ryzen 9 7900X, RTX 3090 et Radeon intégré du 7900X (2 CU), sous Windows avec
MSVC 19.40 en Release (`cynafr-bench`, `cynafr-tests-*`).

## Qualité des modèles {#quality}

Validation sur 24 énoncés synthétiques non vus, réseau brut, après 6000 étapes :

| Entraînement | MAE des 52 ARKit | MAE d’activité vocale | MAE du pire canal | Durée |
| --- | --- | --- | --- | --- |
| CPU Ryzen 9 7900X, Tiny, W = 32, 160 séquences | 0,0044 | 0,016 | 0,028 | 11,3 s, données comprises |
| RTX 3090, Tiny, W = 64, 200 séquences | 0,0042 | 0,014 | 0,029 | 2,9 s |
| Radeon intégré, Tiny, W = 64, 200 séquences | 0,0067 | 0,016 | 0,034 | 4,1 s |

Parité CPU/GPU : même perte à l’étape 0 (écart relatif 1e-5), gradient de perte égal à 6e-11
(maximum 5,6e-4), courbes de perte à moins de 0,2 % sur les 50 premières étapes. Après
400 étapes, l’écart moyen absolu des poids est de 0,001 (RTX 3090) et 0,012 (Radeon).

## Flux CPU {#streaming}

`CpuAfrSession`, entrée à 48 kHz en blocs de 10 ms, un thread :

| Préréglage | Locuteurs | µs / image | µs / bloc de 10 ms, tous locuteurs (p50 / p99) | Charge d’un cœur |
| --- | --- | --- | --- | --- |
| Tiny | 1 | 15,1 | 10,5 / 15,9 | 0,09 % |
| Tiny | 4 | 15,4 | 43 / 63 | 0,37 % |
| Tiny | 16 | 15,4 | 176 / 267 | 1,47 % |
| Balanced | 1 | 19,0 | 14,8 / 17,2 | 0,11 % |
| Balanced | 4 | 19,0 | 60 / 65 | 0,46 % |
| Balanced | 16 | 19,1 | 243 / 264 | 1,83 % |

## Déformation GPU {#morphing}

`VkFacialMorph`, 52 cibles dont environ 20 actives, horodatage GPU, p50 / p99 en ms :

| Sommets | Normales | RTX 3090 | Radeon intégré | Référence CPU, 1 thread |
| --- | --- | --- | --- | --- |
| 20 164 | Deltas mélangés | 0,019 / 0,019 | 0,23 / 0,44 | 1,1 |
| 20 164 | Recalculées | 0,020 / 0,022 | 0,19 / 0,23 | 0,7 |
| 50 176 | Deltas mélangés | 0,035 / 0,040 | 0,54 / 1,07 | 5,4 |
| 50 176 | Recalculées | 0,031 / 0,033 | 0,47 / 1,02 | 3,6 |

## Débit d’entraînement {#throughput}

Pour W = 64 fenêtres de 8 images par étape : Tiny atteint 1550 étapes/s sur RTX 3090,
1500 sur Radeon et 276 sur CPU ; Balanced atteint respectivement 1615, 1056 et 81 étapes/s.

Le premier lancement compile les pipelines d’entraînement CyNNL dans le pilote, environ
45 s sur la RTX 3090 lors de la mesure. Le cache du pilote accélère les créations suivantes.
Les mesures de qualité restent soumises aux [limites de l’entraînement synthétique](doc:overview#limits).
