---
id: licenses
title: Licences et composants
description: Licence de CyNAFR et périmètre des dépendances d’exécution, GPU, tests et documentation.
section: Référence
parent: overview
order: 90
sourceRevision: 1
---

## CyNAFR {#cynafr}

CyNAFR est sous licence MIT. Son texte complet accompagne ce manuel dans
[CyNAFR.txt](assets/notices/CyNAFR.txt). La FFT, le banc Mel, le rééchantillonneur et la synthèse
à formants sont implémentés à partir de descriptions publiques des algorithmes.

## Composants {#components}

| Composant | Conditions | Périmètre |
| --- | --- | --- |
| CyNNL 0.4.0 | [MIT](assets/notices/CyNNL.txt) | Exécution neuronale nécessaire ; moteur GPU facultatif |
| doctest 2.4.11 | [MIT](assets/notices/doctest.txt) | Tests uniquement |
| Vulkan-Headers | [Apache-2.0 / MIT selon le fichier](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | Compilation GPU facultative |
| volk | [MIT](assets/notices/volk.txt) | Chargement Vulkan facultatif via CyNNL |
| Slang | [Apache-2.0 avec exception LLVM et notices des composants](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilateur de shaders externe |
| CyDoc 0.2.0 | [MIT](assets/notices/CyDoc.txt) | Lecteur documentaire hors ligne |
| PrismJS | [MIT](assets/notices/PrismJS.txt) | Coloration syntaxique documentaire |
| Marked | [MIT](assets/notices/Marked.txt) | Compilation documentaire uniquement |
| esbuild | [MIT](assets/notices/esbuild.txt) | Assemblage documentaire uniquement |

Le tableau répertorie les textes applicables. Conservez les notices complètes distribuées
avec chaque dépendance lorsque vous livrez ses composants. Les outils GPU et de génération
documentaire sont distincts de l’exécution CPU principale. La licence MIT de l’outillage du
manuel ne remplace pas celle de CyNAFR.
