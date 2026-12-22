---
id: troubleshooting
title: Dépannage et limites
description: Résoudre les dépendances manquantes, sorties silencieuses, pertes d’images et problèmes GPU.
section: Manuel
parent: overview
order: 80
sourceRevision: 2
---

## CyNNL ou compilateur introuvable {#build}

Définissez `CYNNL_DIR` vers des sources contenant `CMakeLists.txt`, en version ≥ 0.4.0 avec une
API 0.4 compatible. Pour un paquet installé, activez `CYNAFR_USE_INSTALLED_CYNNL` et renseignez
`CMAKE_PREFIX_PATH`. Utilisez un environnement C++20. Configurez `CYNAFR_ENABLE_VULKAN=OFF`
pour isoler la compilation CPU.

## La bouche reste fermée {#silence}

Vérifiez que le PCM est mono flottant, que la fréquence déclarée correspond à l’entrée et que
les niveaux sont adaptés. Examinez `rmsDb`, `voiceActivity`, `gateGain` et `lastRawOutput()`
pour distinguer un signal faible d’une fermeture de porte. Utilisez un modèle entraîné.
Adaptez les seuils dans le `PostProcessConfig` de la session si la capture reste faible.
Quand la porte s’ouvre pendant la parole, les poids d’articulation doivent évoluer ; vérifiez
la correspondance des noms de canaux si le rig reste immobile.

## Le visage se fige bouche ouverte {#frozen}

Le son s’est arrêté et rien ne l’a suivi. Continuez à envoyer du silence tant que la voix peut
reprendre, ou appelez `flush` en fin de réplique. Consultez la [fin de parole](doc:streaming#end).

## Des images manquent ou arrivent en retard {#frames}

Comparez `framesProduced` à `framesWritten`. Augmentez la capacité de sortie ou réduisez les
blocs d’entrée si des images sont perdues. Conservez une session entre les rappels. Alignez
le rendu sur `timeSeconds`, en tenant compte de `latencySeconds()` et de vos files. Utilisez
`evaluateClip` pour traiter un fichier entier, y compris sa fin après vidage de l’anticipation.

## Le chargement du modèle échoue {#model}

Consultez le statut renvoyé. Troncature, CRC incorrects ou sections mal formées produisent
`InvalidFormat` ; des constantes de frontal différentes produisent `Unsupported`. Gardez le
fichier original, recopiez-le ou entraînez/exportez avec une version compatible. Renommer
un autre format ne le convertit pas. Consultez le [format version 1](doc:format#validation).

## Erreur Vulkan ou shader {#gpu}

Vérifiez `slangc`, les fonctions Vulkan du périphérique et votre contexte/file. Pour une
compilation à SPIR-V externe, distribuez les vrais fichiers compilés et fournissez leur source
de chargement. N’écrasez pas un emplacement de poids avant la fin de sa lecture GPU précédente.
La première création des pipelines peut durer davantage à cause de la compilation du pilote.
Les tests Vulkan peuvent renvoyer 77 pour un saut lié au périphérique ; cela ne prouve pas une exécution GPU fonctionnelle.

## La voix réelle diffère de la démonstration {#quality}

L’entraînement de référence est synthétique et la qualité sur voix réelles n’a pas été mesurée.
Capturez des exemples audio/ARKit alignés puis utilisez l’API de données et d’entraînement
pour l’affinage. Gardez des locuteurs et enregistrements à part pour la validation.
Consultez les [cibles enregistrées](doc:training#recorded).
