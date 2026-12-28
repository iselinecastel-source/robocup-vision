# RoboCup Vision

**Détection d’objets pour les robots de soccer de Naova** · [English](README.md) · [Expériences](docs/experiments/README.fr.md) · [Rapport final (PDF)](docs/paper/rapport-final-fr.pdf) · [Rapport anglais (PDF)](docs/paper/report-en.pdf) · [Résumé en anglais](docs/paper/report-en.md)

**[Explorer les détections de M0](https://iselinecastel-source.github.io/robocup-vision/demo/?lang=fr)**

<a href="https://iselinecastel-source.github.io/robocup-vision/demo/?lang=fr"><img src="docs/demo/preview.webp" width="600" alt="Aperçu cliquable des détections de M0 sur TORSO-21"></a>

Clique sur l’aperçu pour tirer une image parmi les 30 du jeu de test et afficher les prédictions de M0 ou les annotations de référence.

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

Le dépôt inclut **120 images annotées** du jeu de test réel de TORSO-21. À chaque lancement, 30 images sont tirées au hasard sans remise. Deux tirages peuvent avoir des images en commun. Le programme contrôle les annotations, écarte les doublons exacts, répartit les images en gardant les groupes de scènes proches ensemble, puis entraîne et teste un mini-modèle sur CPU. Il part de YOLO26s préentraîné sur COCO, poursuit l’entraînement sur le petit lot TORSO-21 pendant une époque et évalue les poids obtenus sur les images réservées au test.

```bash
python -m pip install -r requirements-mini.txt
python main.py
```

Dans la fenêtre, choisir **Démo TORSO-21** et cliquer sur **Lancer**. Les quatre étapes sont cochées au départ. La page récapitulative s’ouvre à la fin et donne accès aux rapports des étapes cochées. Chaque lancement crée un dossier dans `results/demo_torso21/` avec la liste des images tirées et les rapports HTML. Le premier entraînement peut télécharger les poids publics de YOLO26s préentraîné sur COCO. La démo fonctionne aussi avec `python src/torso_demo.py`.

Images et annotations de Hamburg Bit-Bots, sous licence MIT. [Projet source](https://github.com/bit-bots/TORSO_21_dataset) · [Licence](demo_images/torso21/LICENSE) · [Citation](demo_images/torso21/CITATION.cff)

**Analyser ses propres images.** Dans l’application, choisir **Dossier d’images local**, puis **Parcourir…**. Le contrôle fonctionne avec des images sans annotations et peut produire un CSV des fichiers sans doublons exacts. Les modes Colab se trouvent dans **Options avancées**.

### Évaluer M0 sur 30 images annotées

Dans **Démo TORSO-21**, cocher **Tester M0 sur 30 images**, sélectionner les poids M0 puis cliquer sur **Lancer**. Le test utilise directement le modèle déjà entraîné et compare ses prédictions aux annotations de 30 images du vrai jeu de test de M0. Le rapport affiche la précision, le rappel et la mAP sur cet échantillon.

## Tester M0 sur un dossier d’images

Installer les dépendances de la démo, puis ouvrir l’application. Choisir **Dossier d’images local → Parcourir…**, sélectionner le dossier et cocher **Détecter avec M0**. Télécharger `M0.pt` depuis la release, le sélectionner avec **Poids M0…**, puis cliquer sur **Lancer**. Tu peux aussi placer le fichier dans `models/M0.pt` pour qu’il soit sélectionné à l’ouverture.

M0 est déjà entraîné et applique ses prédictions directement sur CPU. Le navigateur ouvre une galerie avec les boîtes et les scores. La démo TORSO-21 reste accessible pour essayer le mini-entraînement.

[Télécharger M0.pt](https://github.com/iselinecastel-source/robocup-vision/releases/download/m0-v1/M0.pt) · [Fiche du modèle](docs/model.md)

## Accès aux données

La démo fonctionne sans demander d’accès à mes fichiers. Pour reproduire les expériences, vous pouvez télécharger [TORSO-21 auprès des Hamburg Bit-Bots](https://github.com/bit-bots/TORSO_21_dataset) et suivre le [guide de préparation](docs/data.fr.md).

Pour demander l’accès à l’intégralité du jeu de données préparé pour le projet, vous pouvez me contacter via [mon profil GitHub](https://github.com/iselinecastel-source).

## Explorer le code

- [Contrôle](src/data_control/main.py), [nettoyage](src/data_cleaning/main.py) et [répartition des images](src/data_preparation/main.py)
- [Entraînement](src/training/main.py), [évaluation](src/evaluation/main.py) et [comparaison avec YOEO](src/comparison/bitbots.py)
- [Notebooks Colab](src/remote.py) et [tests du projet](README.md#checks)

Projet réalisé par [Iseline Castel](https://github.com/iselinecastel-source) dans le cadre du cours SYS819 à l’ÉTS de Montréal. [Sources et outils](README.md#credits).

## Licence

Le code et les poids de M0 sont publiés sous [AGPL-3.0](LICENSE). Les images et annotations TORSO-21 incluses conservent leur [licence MIT](demo_images/torso21/LICENSE).
