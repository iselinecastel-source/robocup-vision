# RoboCup Vision

**Détection d’objets pour les robots de soccer de Naova** · [English](README.md) · [Expériences](docs/experiments/README.fr.md) · [Rapport final (PDF)](docs/paper/rapport-final-fr.pdf) · [Rapport anglais (PDF)](docs/paper/report-en.pdf) · [Résumé en anglais](docs/paper/report-en.md)

Projet réalisé dans le cadre du cours **SYS819 – Apprentissage profond** à l’ÉTS de Montréal, en lien avec l’équipe vision du club Naova.

Naova est un club de robotique de l’ÉTS de Montréal qui développe des robots humanoïdes pour jouer au soccer. Quand j’ai rejoint l’équipe vision, le club commençait à passer du NAO V6 au Booster K1. Comme nous n’avions pas accès aux poids du modèle fourni par le fabricant, nous ne pouvions pas reprendre son entraînement avec nos propres images.

J’ai entraîné **M0**, un modèle YOLO26s que le club pourra adapter à ses besoins. Sur cette photo, on retrouve les six classes que j’ai conservées pour le projet.

![M0 détecte trois robots, la balle, deux poteaux et des intersections en L, T et X.](docs/figures/m0-robocup.jpg)

*Prédictions de M0 sur une photo du match B-Human contre UT Austin à la RoboCup 2016. [Photo originale de ubahnverleih](https://commons.wikimedia.org/wiki/File%3ARoboCup_2016_Leipzig_-_Standard_Platform_League_%2839%29.jpg) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/deed.fr).*

La visionneuse permet de tirer au hasard une des 30 images du jeu de test TORSO-21 et de comparer les prédictions de M0 aux annotations de référence. **[Explorer les détections de M0](https://iselinecastel-source.github.io/robocup-vision/demo/?lang=fr)**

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

## Utiliser l’application

```bash
python -m pip install -r requirements.txt
python main.py
```

Choisir **Dossier d’images local → Parcourir…** pour contrôler un dossier d’images et repérer les doublons exacts. L’application peut exporter une sélection au format CSV et conserve les fichiers d’origine. Les expériences complètes sur Colab se trouvent dans **Options avancées**.

Si tu as reçu les poids de M0, installe `requirements-mini.txt`, coche **Détecter avec M0**, puis choisis le fichier avec **Poids M0…**. Les images annotées s’ouvrent dans une galerie locale. [Fiche du modèle](docs/model.md)

## Accès aux données et aux poids

Je peux fournir **les poids entraînés de M0 et la base TORSO-21 finale préparée pour le projet** sur demande. [Me contacter via GitHub](https://github.com/iselinecastel-source)

Pour reprendre la préparation à partir des données d’origine, les Hamburg Bit-Bots proposent le téléchargement de TORSO-21. [Jeu de données officiel](https://github.com/bit-bots/TORSO_21_dataset) · [Guide de préparation](docs/data.fr.md)

## Explorer le code

- [Contrôle](src/data_control/main.py), [nettoyage](src/data_cleaning/main.py) et [répartition des images](src/data_preparation/main.py)
- [Entraînement](src/training/main.py), [évaluation](src/evaluation/main.py) et [comparaison avec YOEO](src/comparison/bitbots.py)
- [Notebooks Colab](src/remote.py) et [tests du projet](README.md#checks)

Projet réalisé par [Iseline Castel](https://github.com/iselinecastel-source) dans le cadre du cours SYS819 à l’ÉTS de Montréal. [Sources et outils](README.md#credits).

## Licence

Le code est publié sous [AGPL-3.0](LICENSE). Les images et annotations TORSO-21 incluses conservent leur [licence MIT](demo_images/torso21/LICENSE).
