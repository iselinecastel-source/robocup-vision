# RoboCup Vision

**Détection d’objets pour les robots de soccer de Naova** · [English](README.md) · [Expériences](docs/experiments/README.fr.md) · [Essayer le projet](#essayer-le-projet)

Naova est un club de robotique de l’ÉTS de Montréal qui développe et programme des robots humanoïdes pour jouer au soccer. Lors d’un match de RoboCup, les robots prennent leurs décisions sans aide humaine. Par exemple, pour faire une passe, le robot doit repérer la balle, ses coéquipiers et les adversaires qui pourraient intercepter la passe.

Quand j’ai rejoint l’équipe vision, le club utilisait des NAO V6 et commençait sa transition vers le Booster K1. Le fabricant du K1 fournissait un modèle de vision dont nous n’avions pas les poids. Si le robot confondait une personne avec un joueur, nous ne pouvions pas reprendre l’entraînement avec nos propres images pour corriger cette erreur.

Dans le cadre du cours SYS819, j’ai entraîné **M0**, un modèle YOLO26s que le club pourra adapter à ses besoins. J’ai aussi développé des programmes en Python pour contrôler de nouvelles bases, préparer les annotations et évaluer les modèles.

## Pourquoi le nettoyage m’a pris plus de temps que l’entraînement

Au départ, je voulais comparer l’apprentissage supervisé et semi-supervisé. En parcourant les images de [TORSO-21](https://github.com/bit-bots/TORSO_21_dataset), j’ai constaté que des images presque identiques pouvaient se retrouver dans l’entraînement et le test. J’ai consacré l’essentiel du projet à la préparation des données et limité l’entraînement à l’apprentissage supervisé.

![Deux images similaires A1 et A2 passent dans le même ensemble. Le nombre de paires détectées entre ensembles passe de 316 à zéro.](docs/figures/groupes.svg)

**Repérer les images similaires.** Sur 15 464 fichiers, je n’ai trouvé aucun doublon exact avec SHA-256. Pourtant, deux images consécutives d’une vidéo peuvent se ressembler même si la balle s’est déplacée de quelques pixels. J’ai calculé une empreinte dHash par image et enregistré les empreintes pour éviter de les recalculer à chaque essai. Parmi les 10 464 images réelles, j’ai repéré 1 333 paires similaires, dont 316 réparties entre l’entraînement et le test.

**Conserver les images et répartir les séquences.** J’ai regroupé les images selon leur séquence d’origine, puis relié les séquences qui avaient des images similaires. Lors de mon premier essai, un seul groupe représentait 57,1 % du test. J’ai utilisé le recuit simulé pour répartir les 35 groupes en tenant compte du nombre d’images et de la fréquence de chaque classe. La part du plus grand groupe du test est passée à 26,4 %. Les 5 000 images simulées ont servi uniquement à l’entraînement.

**Corriger les annotations.** Mon programme a recadré 3 834 boîtes qui dépassaient les bords des images et écarté 10 annotations invalides. Pour les intersections, je disposais uniquement d’un point. J’ai centré sur chacun de ces points une boîte proportionnelle aux dimensions de l’image. Au total, j’ai conservé **115 043 objets annotés**.

[Contrôle des images](src/data_control/main.py) · [Nettoyage](src/data_cleaning/main.py) · [Répartition et export YOLO](src/data_preparation/main.py)

## Résultats sur TORSO-21

J’ai repris les poids de YOLO26s préentraîné sur COCO pour détecter la balle, les robots, les poteaux et les intersections en L, T et X. Sur Google Colab, j’ai arrêté l’entraînement après 36 époques et conservé les poids de la 26ᵉ époque, qui donnaient la meilleure mAP50–95 en validation.

| Test sur 1 539 images réelles | Précision | Rappel | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| M0 · moyenne sur six classes | 89,2 % | 79,0 % | **87,1 %** | 53,7 % |

Les résultats diminuent quand on exige que les boîtes prédites recouvrent plus précisément les références. Pour les intersections, je mesurerais aussi la distance entre le centre prédit et le point annoté. C’est cette position qui servirait au robot pour se localiser.

## Détection de la balle sur les images de Naova

Après le projet, j’ai retrouvé des annotations datant de 2023 dans les archives du club. J’ai comparé M0 à [YOEO](https://github.com/bit-bots/YOEO) sur les 1 361 images référencées par les deux caméras, avec un seuil de confiance de 0,25 et une IoU minimale de 0,50.

| Caméra | Précision M0 | Précision YOEO | Rappel M0 | Rappel YOEO |
| --- | ---: | ---: | ---: | ---: |
| Haute · 275 images | 90,9 % | 86,8 % | 90,9 % | 90,1 % |
| Basse · 1 086 images | **94,0 %** | 84,8 % | **98,4 %** | 95,3 % |

Sur la caméra haute, les deux modèles retrouvent presque autant de balles. Sur la caméra basse, l’écart le plus marqué concerne les faux positifs. J’en ai compté **67 pour M0 et 180 pour YOEO** avec les annotations disponibles.

Certaines boîtes de référence sont décalées. Ces résultats restent provisoires. Avant d’envisager de remplacer le modèle du fabricant, il faudra comparer les deux modèles sur les mêmes images et mesurer le temps de traitement sur le Booster K1.

[Consulter les trois expériences, les résultats par classe et les limites](docs/experiments/README.fr.md)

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
