# Télécharger TORSO-21

[English](data.md) · [Retour au projet](../README.fr.md)

La démo synthétique fonctionne sans télécharger TORSO-21. Pour essayer le contrôle sur de vraies images, je conseille de commencer par le jeu de test d’origine. Les Hamburg Bit-Bots fournissent le script sur [leur dépôt GitHub](https://github.com/bit-bots/TORSO_21_dataset#download-dataset-and-labels) et les images annotées sur [leur serveur](https://data.bit-bots.de/TORSO-21/).

## Essayer le contrôle sur des images réelles

1. Télécharger [reality/test.zip](https://data.bit-bots.de/TORSO-21/reality/test.zip) et extraire l’archive en dehors du projet. Prévoir de la place pour le ZIP et les fichiers extraits.
2. Suivre les [instructions d’installation](../README.fr.md#essayer-le-projet), puis lancer `python main.py` depuis le dossier `robocup-vision`.
3. Choisir **Dossier d’images**, cliquer sur **Parcourir…** et sélectionner le dossier extrait `test/images`. Cela évite d’inclure les masques de segmentation.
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

Le test officiel contient 1 570 images réelles. Après avoir regroupé les séquences vidéo, j’ai obtenu un jeu de test de 1 539 images réelles. Le téléchargement de TORSO-21 seul ne permet donc pas de reproduire les scores de M0.

- **Données brutes sur Colab** · Le notebook attend les images dans `MyDrive/ETS/SYS819/DATASETS/TORSO_21/data`, les annotations de ma sélection simulée et le CSV de répartition de M0. Le montage donne au notebook accès à l’ensemble du Drive. Vérifier le code avant de l’exécuter.
- **Entraînement et évaluation** · Les notebooks sur données préparées attendent les [fichiers indiqués dans le code](../src/inputs.py) dans `/content/vision_inputs/`. Les poids de M0 et les images du club ne sont pas distribués.
- **Résultats** · Utiliser un GPU pour les expériences complètes et sauvegarder les résultats avant la fermeture de la session Colab. Consulter le [détail des trois expériences](experiments/README.fr.md).
