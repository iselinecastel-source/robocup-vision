# RoboCup Vision

[English](README.md) · [Données et Colab](docs/data.md)

Dans le cadre du cours SYS819 à l’ÉTS, j’ai développé un modèle qui détecte la balle, les robots, les poteaux et les intersections en L, T et X sur un terrain de soccer. Mon objectif était de permettre à l’équipe vision de Naova de réentraîner un modèle avec ses propres images.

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

## Ce que j’ai étudié

Deux images consécutives d’un match peuvent être presque identiques. Si une seule sert à l’entraînement et que l’autre se retrouve dans le test, les résultats risquent de surestimer les performances du modèle. J’ai regroupé les images selon leur séquence et leur empreinte dHash avant de répartir les groupes par recuit simulé.

Sur les 1 539 images réelles du test TORSO-21, M0 obtient une mAP50 de 87,1 % sur six classes. Sur 1 015 images d’autres matchs, le rappel moyen des trois classes communes atteint 79,4 % pour M0 et 38,1 % pour YOEO. L’écart est particulièrement marqué pour les petites balles sur SPL et HULKs.

J’ai corrigé dans CVAT les préannotations de M0. Cette méthode peut avantager mon modèle. Il reste à refaire la comparaison avec des annotations indépendantes et à mesurer la vitesse de détection sur le Booster K1. Ces résultats proviennent du projet de recherche. La démo sert uniquement à vérifier le fonctionnement du code.
