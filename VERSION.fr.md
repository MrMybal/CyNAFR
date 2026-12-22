# CyNAFR 0.1.0

Cette version source fournit l’animation faciale neuronale en temps réel à partir de l’audio,
avec CyNNL 0.4.0. Aucun statut Alpha, Beta ou Stable n’a été établi pour ce projet.

## Changements depuis la première version

Corrections issues de l’audit du 22 décembre 2026, avec les numéros de l’audit. Les fichiers
`.cynafr` ne changent pas : aucun modèle n’est à réexporter ni à réentraîner.

- **B1 — Un échantillon corrompu n’atteint plus la sortie.** `pushAudioAndEval` traite un
  échantillon NaN ou infini comme 0. Avant, `rmsDb` restait infini pendant deux images après un
  échantillon infini. Les échantillons finis sont bornés à ±1e6 (120 dB au-dessus de la pleine
  échelle), car au-delà ils débordaient dans le rééchantillonneur avec le même effet. Les
  résultats ne changent pour aucun autre signal.
- **B2 — Un poids corrompu ne détruit plus le maillage.** `applyMorphCpu`, `VkFacialMorph` et les
  fonctions Slang publiques `cynafrMorphPosition` / `cynafrMorphNormal` comptent un poids NaN ou
  infini comme 0. Avant, un seul poids de ce type rendait tous les sommets NaN. Le module gagne
  `cynafrCleanWeight`, pour les shaders de l’hôte qui lisent eux-mêmes les poids. Les shaders
  compilés par un hôte avec `import cynafr;` sont à recompiler pour profiter de la correction.
- **O1 — `applyMorphCpu` est 3 à 5 fois plus rapide**, avec exactement les mêmes positions et
  normales. Sur un Ryzen 9 7900X, un fil, 12 / 52 canaux actifs : 0,05 / 0,16 ms au lieu de
  0,13 / 0,40 pour 5 041 sommets, 0,16 / 2,6 ms au lieu de 0,8 / 9,7 pour 20 164. Le chemin GPU
  ne change pas.
- **A1 — La bouche se ferme en fin de réplique.** Nouvelle fonction `CpuAfrSession::flush(out)` :
  elle ajoute du silence jusqu’à ce que les derniers sons soient sortis et la porte de silence
  fermée (16 images avec les réglages par défaut et un modèle entraîné). `maxFlushFrames()` donne
  la taille de `out`. Avant, un hôte qui cessait d’envoyer du son gardait la dernière pose, bouche
  ouverte. **Appelez `flush` en fin de réplique, et continuez à envoyer du silence tant que la
  voix peut reprendre.**
- **B3 — Les réglages sont contrôlés partout où ils entrent.** `AfrModel::fromNetwork` et
  `CpuAfrSession::create` refusent (`InvalidArgument`) les réglages de post-traitement qu’un
  fichier `.cynafr` ne peut pas contenir : nombres non finis, coupures ≤ 0, bêta négatif, plus de
  600 images de maintien, d’attaque ou de fermeture. `fromNetwork` refuse aussi une normalisation
  non finie ou dont un `invStd` n’est pas positif, et `serialize` / `save` refusent un modèle que
  `load` rejetterait. Nouvelle fonction `validatePostProcessConfig`. **Un hôte qui dépassait 600
  images dans `AfrSessionConfig::post` reçoit maintenant une erreur.**

## Fonctionnalités disponibles

- Frontal audio C++20, analyse interne à 16 kHz et 52 poids ARKit à 60 Hz.
- Réseaux Tiny et Balanced, cinq commandes d’émotion, filtre One-Euro, porte de silence
  et clignements procéduraux facultatifs.
- Traitement CPU en flux, entraînement synthétique, entrée WAV et export d’animation CSV.
- Déformation faciale Vulkan et entraînement GPU facultatifs, avec CyNNL et Slang.
- Modèles `.cynafr` de format 1 intégrant normalisation, métadonnées, post-traitement et CRC32.
- Manuels hors ligne anglais et français générés avec CyDoc 0.2.0.

## Limites connues

L’entraînement et les mesures de qualité présentées reposent sur de la parole synthétique.
La qualité sur des voix réelles enregistrées n’a pas été mesurée. Le synthétiseur utilise
douze classes de phonèmes ; les mouvements fins de la langue et des lèvres dépendent de ces
cibles. L’entraînement GPU utilise le transfert du réseau initialisé sur CPU décrit dans le manuel.

Cette version ne maintient pas de liste détaillée des bogues. Consultez le
[suivi des problèmes](https://github.com/MrMybal/CyNAFR/issues) et le
[manuel](Documentation/Documentation.html#/fr/troubleshooting) pour les signalements et solutions.
Le dépôt est distribué sous forme de sources ; cette modification ne publie pas de paquets applicatifs précompilés.
