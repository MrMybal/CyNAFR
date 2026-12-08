---
id: overview
title: CyNAFR
description: Transformer l’audio en animation faciale à 60 Hz avec CyNAFR 0.1.0.
section: Manuel
order: 0
sourceRevision: 1
---

## De l’audio à l’animation faciale {#getting-started}

CyNAFR est une bibliothèque C++20 pour les moteurs de jeu et outils d’animation. Elle convertit
le PCM mono en 52 poids de blendshapes ARKit à 60 Hz avec CyNNL 0.4.0. Le flux CPU est
indépendant de Vulkan ; déformation et entraînement GPU sont facultatifs. Un fichier modèle
est nécessaire à une inférence utile : créer un modèle non entraîné initialise seulement des poids aléatoires.

1. [Compiler la bibliothèque et l’outil en ligne de commande](doc:build#cpu).
2. [Entraîner un modèle et exporter une démonstration](doc:training#quickstart).
3. [Traiter un flux audio dans votre moteur](doc:streaming#session), ou [animer un fichier WAV](doc:training#export).
4. [Appliquer les cibles de morphing GPU](doc:morphing#gpu) si votre hôte utilise Vulkan.

## Chaîne de traitement {#pipeline}

```text
PCM 8–192 kHz → rééchantillonnage 16 kHz → fenêtre Hann 25 ms, 60 images/s
             → FFT 512 points → 26 bandes log-Mel → 13 MFCC + RMS dBFS + ZCR
             → cinq images passées, image courante, 0–2 futures + émotion
             → 64 entrées → MLP Tiny/Balanced → 52 ARKit + activité vocale
             → One-Euro → porte de silence → clignements facultatifs → AfrFrame
```

Les 52 poids occupent 208 octets. `AfrFrame` contient aussi des horodatages, l’activité
vocale, le gain de la porte et les rotations dérivées de mâchoire et d’yeux ; sa taille totale
dépasse 208 octets. Le pas d’analyse alterne 267, 267 et 266 échantillons pour produire exactement 60 images/s.

## Choisir un modèle {#models}

| Préréglage | Couches cachées | Sortie |
| --- | --- | --- |
| Tiny | 2 × 32, ReLU | 53 valeurs sigmoïdes |
| Balanced | 3 × 64, ReLU | 53 valeurs sigmoïdes |

Les cinq commandes d’émotion sont neutre, joyeuse, en colère, triste et surprise. Le réseau
prédit 52 poids et l’activité vocale ; le post-traitement stabilise ensuite le résultat.

## Périmètre et limites {#limits}

L’entraînement et les mesures de qualité présentées reposent uniquement sur de la parole
synthétique. La qualité sur des voix réelles enregistrées n’a pas été mesurée. Le synthétiseur
modélise douze classes de phonèmes : A E I O U M B P F V S SH. Les mouvements fins de langue
et de lèvres sont limités par les cibles qu’elles fournissent.

CyNAFR ne fournit ni périphérique de capture audio ni moteur complet de rendu de personnage.
L’hôte fournit l’audio, un rig compatible, l’ordonnancement et les ressources GPU nécessaires.
Consultez les [performances](doc:performance), les [contrats d’API](doc:api) et les [licences](doc:licenses).
