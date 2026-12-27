# RoboCup Vision

**Détection d’objets pour les robots de soccer** · [English](README.md) · [Essayer le projet](#essayer-le-projet) · [Données et Colab](docs/data.md)

Au sein de l’équipe vision de Naova à l’ÉTS, j’ai entraîné un modèle YOLO26s que j’ai appelé **M0**. Lorsque le robot dribble, la balle peut occuper une grande partie de l’image. À l’autre bout du terrain, elle ne mesure parfois que quelques pixels. J’ai voulu savoir dans quel cas l’écart entre M0 et [YOEO](https://github.com/bit-bots/YOEO) était le plus marqué.

![Rappel sur 423 balles de SPL et HULKs. Pour les plus petites, M0 atteint 78,8 % et YOEO 32,5 %. Pour les plus grandes, les rappels atteignent 97,4 % et 87,8 %.](docs/figures/rappel-balle.svg)

**Sur les 80 plus petites balles, M0 en retrouve 63 et YOEO 26.** Sur les 115 plus grandes, M0 en retrouve 112 et YOEO 101. En regardant uniquement le rappel moyen, je serais passée à côté de cette différence.

<details>
<summary>Comment j’ai réparti les balles selon leur taille</summary>

J’ai divisé la surface de chaque boîte par celle de l’image. J’ai formé quatre groupes à partir des 459 balles annotées, puis j’ai retiré les 36 balles filmées par une caméra extérieure. Cela explique les différences d’effectif entre les groupes. Dans le premier groupe, la boîte occupe au plus 0,42 % de l’image. Le cadrage et la partie visible de la balle influencent sa taille apparente. Il reste à faire des essais à des distances connues.

| Groupe | Balles annotées | Détections de M0 | Détections de YOEO |
| --- | ---: | ---: | ---: |
| Q1 · les plus petites | 80 | 63 | 26 |
| Q2 | 114 | 95 | 65 |
| Q3 | 114 | 110 | 97 |
| Q4 · les plus grandes | 115 | 112 | 101 |

</details>

## Mon travail

**1. Limiter les fuites de données.** Dans TORSO-21, j’ai repéré **316 paires d’images similaires** à cheval sur les ensembles d’entraînement et de test. J’ai regroupé les images selon leur séquence vidéo et leur empreinte dHash, avec un seuil de 6 bits différents sur 64. Après répartition des groupes par recuit simulé, **aucune paire répondant à ce critère** ne se retrouvait dans deux ensembles différents. J’ai réservé les 5 000 images simulées à l’entraînement.

**2. Entraîner un détecteur sur six classes.** J’ai converti au format YOLO les annotations de la balle, des robots, des poteaux et des intersections en L, T et X. Sur Colab, je suis partie des poids de YOLO26s préentraîné sur COCO. Après 36 époques, j’ai conservé les poids de la 26ᵉ époque, qui donnaient la meilleure mAP50–95 en validation.

**3. Comparer les modèles sur d’autres matchs.** M0 et YOEO avaient tous les deux été entraînés sur TORSO-21, avec des répartitions potentiellement différentes. J’ai vérifié dans CVAT les annotations de 1 015 images de SPL, de HULKs et de l’Open Research Challenge. J’ai comparé les trois classes communes avec un seuil de confiance de 0,25 et une IoU minimale de 0,50.

## Résultats

| Jeu de test | Mesure | M0 | YOEO |
| --- | --- | ---: | ---: |
| TORSO-21 · 1 539 images réelles · six classes | mAP50 | **87,1 %** | — |
| TORSO-21 · même test | mAP50–95 | **53,7 %** | — |
| Autres matchs · 1 015 images · trois classes | Précision moyenne | **83,3 %** | 66,8 % |
| Autres matchs · même test | Rappel moyen | **79,4 %** | 38,1 % |

La mAP diminue lorsque l’on exige un recouvrement plus précis des boîtes. Pour les intersections, j’ai construit les boîtes de référence à partir de points annotés. Si le robot devait s’en servir pour se localiser, je mesurerais aussi la distance en pixels entre le centre de la boîte prédite et le point annoté.

> **Limites de la comparaison** · J’ai corrigé les prédictions de M0 dans CVAT. Sur 3 102 boîtes de référence, 76,5 % ont conservé la classe et les coordonnées proposées par M0 à 0,01 pixel près. Cela peut l’avantager. De plus, le même seuil de confiance ne garantit pas le même compromis pour les deux modèles. Je voudrais refaire la comparaison avec des annotations indépendantes et mesurer le temps de traitement sur le Booster K1 avant les essais sur le terrain.

## Essayer le projet

Utiliser Python 3.10 ou une version plus récente avec Tkinter. Dans un environnement virtuel, à la racine du dépôt, exécuter les commandes suivantes.

```bash
python -m pip install -r requirements.txt
python main.py
```

1. Sélectionner **Démo synthétique**.
2. Cocher **Préparer le dataset YOLO**. Le contrôle et le nettoyage se cochent automatiquement.
3. Cliquer sur **Lancer**. Les rapports sont enregistrés dans `results/demo/`.

La démo génère 30 images et une copie. Après le nettoyage, les 85 objets sont répartis sur 18 images d’entraînement, 6 de validation et 6 de test. Pour lancer une époque sur CPU et tester les poids obtenus, installer `python -m pip install -r requirements-mini.txt`, relancer le programme et cocher la quatrième case. Le premier lancement peut télécharger les poids de départ.

Le mode **Dossier d’images** permet de contrôler ses propres images sans annotations. Il produit une sélection au format CSV et conserve les fichiers d’origine.

Les images de matchs, les poids de M0 et les liens privés ne sont pas publiés. Les [instructions pour Colab](docs/data.md) précisent les fichiers nécessaires aux expériences complètes.

## Explorer le code

- [Contrôle](src/data_control/main.py), [nettoyage](src/data_cleaning/main.py) et [répartition des images](src/data_preparation/main.py)
- [Entraînement](src/training/main.py), [évaluation](src/evaluation/main.py) et [comparaison avec YOEO](src/comparison/bitbots.py)
- [Notebooks Colab](src/remote.py) et [tests du projet](README.md#checks)

Projet réalisé par [Iseline Castel](https://github.com/iselinecastel-source) dans le cadre du cours SYS819 à l’ÉTS de Montréal. [Sources et outils](README.md#credits).
