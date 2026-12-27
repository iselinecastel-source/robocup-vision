# RoboCup Vision

**Détection d’objets pour les robots de soccer de Naova** · [English](README.md) · [Expériences](docs/experiments/README.fr.md)

> **[Lancer la démo locale](#lancer-la-démo)**
> Testez le nettoyage et la préparation YOLO sur **30 vraies images de TORSO-21**. Le contrôle et l’export fonctionnent sur CPU et produisent des rapports HTML.

Naova est un club de robotique de l’ÉTS de Montréal qui développe des robots humanoïdes pour jouer au soccer. Quand j’ai rejoint l’équipe vision, le club commençait à passer du NAO V6 au Booster K1. Comme nous n’avions pas accès aux poids du modèle fourni par le fabricant, nous ne pouvions pas reprendre son entraînement avec nos propres images.

J’ai entraîné **M0**, un modèle YOLO26s que le club pourra adapter à ses besoins. Sur cette photo, on retrouve les six classes que j’ai conservées pour le projet.

![M0 détecte trois robots, la balle, deux poteaux et des intersections en L, T et X.](docs/figures/m0-robocup.jpg)

*Prédictions de M0 sur une photo du match B-Human contre UT Austin à la RoboCup 2016. [Photo originale de ubahnverleih](https://commons.wikimedia.org/wiki/File%3ARoboCup_2016_Leipzig_-_Standard_Platform_League_%2839%29.jpg) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/deed.fr).*

## Nettoyage et préparation des données

Pour entraîner M0, j’ai choisi [TORSO-21](https://github.com/bit-bots/TORSO_21_dataset), une base de données publiée par les Hamburg Bit-Bots. Elle regroupe des images annotées prises par des robots de soccer sur différents terrains et des images générées en simulation.

Le nettoyage m’a demandé le plus de travail. Parmi les 15 464 images que j’ai retenues, je n’ai trouvé aucun doublon exact. Pourtant, dans **316 paires d’images très similaires**, une image servait à l’entraînement et l’autre au test. Je risquais de surestimer les performances de mon modèle.

Pour conserver les images, je les ai regroupées par séquence vidéo et par similarité visuelle avec dHash. J’ai gardé chaque groupe dans un seul ensemble en veillant à équilibrer le nombre d’images et la présence de chaque classe. Après ce tri, aucune des paires repérées ne se retrouvait dans deux ensembles différents.

J’ai aussi automatisé le contrôle des annotations. Mon programme a recadré 3 834 boîtes qui dépassaient de l’image et écarté 10 annotations invalides.

## Résultats sur TORSO-21

| Test sur 1 539 images réelles | Précision | Rappel | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| M0 · moyenne sur six classes | 89,2 % | 79,0 % | **87,1 %** | 53,7 % |

## Détection de la balle sur les images de Naova

J’ai comparé M0 à [YOEO](https://github.com/bit-bots/YOEO) sur 1 361 images provenant des deux caméras des robots du club.

| Caméra | Précision M0 | Précision YOEO | Rappel M0 | Rappel YOEO |
| --- | ---: | ---: | ---: | ---: |
| Haute · 275 images | 90,9 % | 86,8 % | 90,9 % | 90,1 % |
| Basse · 1 086 images | **94,0 %** | 84,8 % | **98,4 %** | 95,3 % |

Sur la caméra haute, les deux modèles retrouvent presque autant de balles. Sur la caméra basse, M0 produit moins de faux positifs que YOEO (67 contre 180). Certaines annotations sont décalées, ce qui peut pénaliser les deux modèles.

[Voir les trois expériences, les résultats par classe et les limites](docs/experiments/README.fr.md)

## Lancer la démo

### Sur de vraies images de TORSO-21

Télécharger le [jeu de test réel officiel](https://data.bit-bots.de/TORSO-21/reality/test.zip), l’extraire, puis installer les dépendances depuis le dossier du projet et indiquer le chemin du dossier extrait qui contient `images/` et `annotations.yaml`.

```bash
python -m pip install -r requirements.txt
python src/torso_demo.py "/chemin/vers/test"
```

Le script tire au hasard **30 séquences**, puis une image annotée par séquence, avec une graine fixe pour reproduire le tirage. Il ajoute une copie exacte pour tester la détection des doublons, puis lance le contrôle, le nettoyage et l’export YOLO. Ouvrir `results/demo_torso21/3.html` pour voir la répartition obtenue.

### Aperçu sans télécharger d’images

Le programme dessine **30 images de terrain de soccer** avec des robots, des balles, des poteaux et des intersections, puis crée leurs annotations. Les positions des robots et des balles varient selon un tirage à graine fixe, ce qui donne les mêmes images à chaque génération. Le lot est entièrement synthétique.

Une copie exacte est ajoutée pour tester le nettoyage. Après détection du doublon, il reste **18 images pour l’entraînement, 6 pour la validation et 6 pour le test**.

Utiliser Python 3.10 ou une version plus récente avec Tkinter. Dans un environnement virtuel, à la racine du dépôt, exécuter les commandes suivantes.

```bash
python -m pip install -r requirements.txt
python main.py
```

1. Sélectionner **Démo synthétique**.
2. Cocher **Préparer le dataset YOLO**. Le contrôle et le nettoyage se cochent automatiquement.
3. Cliquer sur **Lancer**. Les rapports sont enregistrés dans `results/demo/`.

Pour entraîner et tester le mini-modèle sur CPU, installer `python -m pip install -r requirements-mini.txt`, puis relancer le programme et cocher la quatrième case.

## Accès aux données et aux poids

La démo fonctionne sans demander d’accès à mes fichiers. Pour reproduire les expériences, vous pouvez télécharger [TORSO-21 auprès des Hamburg Bit-Bots](https://github.com/bit-bots/TORSO_21_dataset) et suivre le [guide de préparation](docs/data.fr.md).

Pour demander l’accès à l’intégralité du jeu de données préparé pour le projet ou aux poids de M0, vous pouvez me contacter via [mon profil GitHub](https://github.com/iselinecastel-source).

## Explorer le code

- [Contrôle](src/data_control/main.py), [nettoyage](src/data_cleaning/main.py) et [répartition des images](src/data_preparation/main.py)
- [Entraînement](src/training/main.py), [évaluation](src/evaluation/main.py) et [comparaison avec YOEO](src/comparison/bitbots.py)
- [Notebooks Colab](src/remote.py) et [tests du projet](README.md#checks)

Projet réalisé par [Iseline Castel](https://github.com/iselinecastel-source) dans le cadre du cours SYS819 à l’ÉTS de Montréal. [Sources et outils](README.md#credits).
