# Télécharger TORSO-21

[English](data.md) · [Retour au projet](../README.fr.md)

La démo utilise les 120 images TORSO-21 incluses dans le dépôt. Pour essayer le contrôle sur de vraies images, je conseille de commencer par le jeu de test d’origine. Les Hamburg Bit-Bots fournissent le script sur [leur dépôt GitHub](https://github.com/bit-bots/TORSO_21_dataset#download-dataset-and-labels) et les images annotées sur [leur serveur](https://data.bit-bots.de/TORSO-21/).

## Essayer le contrôle sur des images réelles

1. Télécharger [reality/test.zip](https://data.bit-bots.de/TORSO-21/reality/test.zip) et extraire l’archive en dehors du projet. Prévoir de la place pour le ZIP et les fichiers extraits.
2. Suivre les [instructions d’installation](../README.fr.md#lancer-la-démo), puis lancer `python main.py` depuis le dossier `robocup-vision`.
3. Choisir **Dossier d’images local**, cliquer sur **Parcourir…** et sélectionner le dossier extrait `test/images`. Cela évite d’inclure les masques de segmentation.
4. Cocher **Contrôler les données** et cliquer sur **Lancer**. Pour obtenir la liste des fichiers lisibles sans doublons exacts, cocher aussi **Sélectionner les images uniques (CSV)**. Le programme conserve les originaux et enregistre les rapports dans `results/`. Ce mode ne lit pas les annotations.

### Télécharger avec le terminal

Pour automatiser le téléchargement, ouvrir un terminal dans un dossier extérieur au projet et exécuter les commandes suivantes avec Git et Python installés.

```bash
git clone https://github.com/bit-bots/TORSO_21_dataset.git
cd TORSO_21_dataset
python scripts/download_dataset.py --real --test
```

Dans l’application, choisir `TORSO_21_dataset/data/reality/test/images`. Pour connaître les autres options de téléchargement, exécuter `python scripts/download_dataset.py --help`.

## Expériences complètes

### Refaire la sélection de M0 et entraîner sur Colab

Le test officiel contient 1 570 images. Après regroupement des séquences, mon test en contient 1 539. Le [fichier de répartition](../src/m0_split.tsv) associe chaque identifiant d’image à son ensemble. Il permet de retrouver les 10 464 images réelles et les 5 000 images simulées retenues sans refaire de tirage aléatoire.

1. Télécharger [reality.zip](https://data.bit-bots.de/TORSO-21/reality.zip) et [simulation.zip](https://data.bit-bots.de/TORSO-21/simulation.zip) dans le même dossier. Les deux archives représentent environ **241 Go**. Prévoir **31 Go supplémentaires** pour les fichiers extraits. Si les données officielles sont déjà décompressées, passer directement à l’étape 3.
2. Depuis le dépôt, remplacer les deux chemins ci-dessous. Le dossier de destination `data` doit être nouveau. Le script extrait uniquement les images sélectionnées et les trois fichiers d’annotations.

```bash
python src/torso.py "/chemin/archives" "/chemin/TORSO_21_dataset/data"
```

3. Sur son propre Drive, placer le dossier `TORSO_21_dataset` à la racine de Mon Drive. Vérifier la présence de `data/reality/train`, `data/reality/test` et `data/simulation/train`, chacun avec `images/` et `annotations.yaml`. Les ZIP peuvent rester hors du Drive.
4. Lancer `python main.py`, choisir **Options avancées → TORSO-21 complet**, cocher les étapes voulues puis **Lancer**. La quatrième case inclut l’entraînement et le test. Le programme génère un notebook dans `results/`.
5. Ouvrir le notebook sur Colab et vérifier le code avant d’autoriser le montage, qui donne accès à l’ensemble du Drive du compte connecté. Pour entraîner, sélectionner un GPU. Prévoir au moins 36 Go libres sur la machine virtuelle pour la préparation. Exécuter les cellules. Les résultats sont enregistrés dans `TORSO_21_dataset/SYS819_exports/` sur le Drive.

Le programme vérifie la répartition (12 382 / 1 543 / 1 539) et les 115 043 objets avant l’entraînement. Il reprend le calendrier de 100 époques et s’arrête après 36. Il évalue les meilleurs poids de cette nouvelle exécution. Le matériel, l’ordre des données et les opérations numériques peuvent faire varier les scores. La 26ᵉ époque était la meilleure de mon essai d’origine.

Les modes sur archives déjà préparées, les poids M0 d’origine et les comparaisons sur d’autres matchs nécessitent des [fichiers supplémentaires](../src/inputs.py). Le club ne diffuse pas ses images dans ce dépôt. [Détail des expériences](experiments/README.fr.md).
