# Les trois expériences

[Retour au projet](../../README.fr.md) · [English](README.md) · [Fichiers nécessaires](../data.fr.md)

## 1. TORSO-21 · Évaluation de M0

**Comment éviter de tester le modèle sur une scène presque identique à une scène d’entraînement ?** Je suis partie de 8 894 images réelles d’entraînement, de 1 570 images réelles de test et de 5 000 images simulées tirées au hasard. La sélection initiale ne comportait pas d’ensemble de validation.

J’ai comparé séparément les images réelles et simulées. Pour les images réelles, j’ai relié deux séquences dès qu’une paire d’images avait une distance de Hamming inférieure ou égale à 6 sur 64 bits. Si A était liée à B et B à C, les trois séquences restaient ensemble. Le contrôle final n’a trouvé aucune paire répondant à ce critère entre les ensembles. Ce seuil ne détecte pas toutes les scènes similaires.

Lors du premier essai, 40,1 % des images réelles d’entraînement contenaient un robot contre 23,3 % en test. J’ai cherché à équilibrer le nombre d’images et la proportion d’images contenant chaque classe. J’ai réservé les deux plus grands groupes à l’entraînement. Pour la validation et le test, j’ai pénalisé les répartitions comportant moins de cinq groupes ou un groupe représentant plus de 35 % des images.

Sur dix essais de 2 500 itérations, j’ai conservé la répartition de plus faible coût. Le coût est passé de 2,655 à 0,1598. La version publique peut relire le CSV de cette répartition. Son optimiseur simplifié ne reproduit pas toutes les contraintes de l’expérience d’origine.

| Ensemble | Réelles | Simulées | Total |
| --- | ---: | ---: | ---: |
| Entraînement | 7 382 | 5 000 | 12 382 |
| Validation | 1 543 | 0 | 1 543 |
| Test | 1 539 | 0 | 1 539 |

Pour les intersections, la largeur et la hauteur des boîtes valent respectivement 5 % de la largeur et de la hauteur de l’image. Pour les autres classes, j’ai utilisé les coordonnées extrêmes des points annotés. J’ai entraîné YOLO26s avec des entrées de 640 × 640 pixels et des lots de huit images.

Sur Google Colab, j’ai repris les poids de YOLO26s préentraîné sur COCO. J’ai arrêté l’entraînement après 36 époques et conservé les poids de la 26ᵉ époque, qui donnaient la meilleure mAP50–95 en validation.

| Classe | Précision | Rappel | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Balle | 95,6 % | 91,8 % | 95,4 % | 77,4 % |
| Robot | 84,1 % | 72,6 % | 78,3 % | 51,1 % |
| Poteau | 91,2 % | 75,5 % | 86,1 % | 56,6 % |
| L | 91,4 % | 71,6 % | 85,3 % | 43,5 % |
| T | 84,3 % | 78,5 % | 86,5 % | 46,7 % |
| X | 88,6 % | 84,0 % | 90,9 % | 47,2 % |

La balle présente la meilleure AP50. Pour les intersections en L, l’AP passe de 85,3 % à 43,5 % lorsque l’on moyenne les seuils de recouvrement de 0,50 à 0,95. Je n’ai pas entraîné de modèle témoin sans nettoyage ou sans simulation. Je ne peux pas isoler le gain lié à chacun de ces choix.

## 2. Autres matchs · M0 et YOEO

Comme j’avais réorganisé TORSO-21, des images du test d’un modèle pouvaient avoir servi à entraîner l’autre. J’ai sélectionné 1 500 images de SPL, de HULKs et de l’Open Research Challenge. J’en ai conservé 1 015. J’ai retiré proportionnellement plus d’images du Challenge, car la caméra extérieure montrait davantage d’objets à annoter.

J’ai vérifié chaque image dans CVAT et corrigé les classes, les boîtes et les objets oubliés. J’ai comparé uniquement les trois classes communes, avec un seuil de confiance de 0,25 et une IoU de 0,50 pour la précision et le rappel. Le calcul de l’AP utilise les prédictions à partir de 0,001.

| Classe | Modèle | Précision | Rappel | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balle | M0 | 84,5 % | 85,6 % | 87,3 % | 85,2 % |
| Balle | YOEO | 59,8 % | 63,0 % | 64,6 % | 47,3 % |
| Robot | M0 | 87,1 % | 78,4 % | 82,7 % | 77,8 % |
| Robot | YOEO | 78,4 % | 28,7 % | 41,3 % | 20,6 % |
| Poteau | M0 | 78,1 % | 74,2 % | 77,3 % | 71,3 % |
| Poteau | YOEO | 62,3 % | 22,7 % | 29,5 % | 13,3 % |
| Moyenne | M0 | 83,3 % | 79,4 % | 82,4 % | 78,1 % |
| Moyenne | YOEO | 66,8 % | 38,1 % | 45,1 % | 27,1 % |

**Biais de préannotation.** Sur 3 102 boîtes, 2 373 ont gardé la classe et les coordonnées de M0 à 0,01 pixel près, soit 76,5 %. Cela peut favoriser M0, surtout aux seuils d’IoU élevés. Le seuil de confiance retenu pour M0 ne garantit pas le même compromis pour YOEO.

<details>
<summary>Analyse complémentaire par taille de balle sur SPL et HULKs</summary>

![Rappel par groupe de taille](../figures/rappel-balle.svg)

J’ai divisé la surface de chaque boîte par celle de l’image et calculé les quartiles sur 459 balles. J’ai ensuite retiré les 36 balles filmées depuis l’extérieur. Dans le premier groupe, la boîte occupe au plus 0,42 % de l’image. La taille apparente dépend aussi du cadrage et des occultations.

| Groupe | Balles | M0 | YOEO |
| --- | ---: | ---: | ---: |
| Q1 | 80 | 63 | 26 |
| Q2 | 114 | 95 | 65 |
| Q3 | 114 | 110 | 97 |
| Q4 | 115 | 112 | 101 |

</details>

## 3. Naova · Comparaison sur les deux caméras

Après le projet, j’ai testé les deux modèles sur les images référencées dans les fichiers d’annotations du club. J’ai interprété la catégorie 1 comme la balle après inspection visuelle. Les fichiers datent d’avril 2023. Leur origine exacte reste à confirmer. Aucun nom de fichier commun avec mon inventaire TORSO-21 n’a été trouvé, ce qui ne permet pas d’exclure des images renommées.

J’ai converti les images YCbCr en RGB. Les images de la caméra haute mesurent 320 × 240 pixels et celles de la caméra basse 160 × 120. Sur CPU, la taille d’entrée cible était de 640 pour M0 et de 416 pour YOEO. J’ai appliqué un seuil de confiance de 0,25 et retenu une seule correspondance par référence avec une IoU d’au moins 0,50.

| Caméra | Modèle | VP | FP | FN | Précision | Rappel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upper | M0 | 239 | 24 | 24 | 90,9 % | 90,9 % |
| Upper | YOEO | 237 | 36 | 26 | 86,8 % | 90,1 % |
| Lower | M0 | 1 041 | 67 | 17 | 94,0 % | 98,4 % |
| Lower | YOEO | 1 008 | 180 | 50 | 84,8 % | 95,3 % |

- **Upper** · 263 boîtes et 12 entrées vides. Sur les 24 faux négatifs de M0, le modèle a proposé au moins une boîte, sans atteindre le recouvrement demandé. Pour YOEO, c’est le cas de 25 faux négatifs sur 26.
- **Lower** · 1 058 boîtes et 28 entrées vides. M0 ne propose aucune balle dans 2 des 17 faux négatifs, contre 34 sur 50 pour YOEO.
- **Contrôle** · J’ai recadré 15 références aux bords de l’image pour le calcul. Les 40 entrées vides comptent comme des images sans balle. M0 propose une balle sur 2 de ces images et YOEO sur 5. Des annotations manquantes ou décalées peuvent pénaliser les modèles.

Les scènes et les angles diffèrent entre les deux caméras. On ne peut pas attribuer l’écart à la seule résolution. Ces mesures concernent les images référencées, sans mesure du temps réel sur le Booster K1. Seuls les résultats agrégés sont publiés.
