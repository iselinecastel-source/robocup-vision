# RoboCup Vision

**Object detection for Naova’s humanoid soccer robots** · [Français](README.fr.md) · [Experiments](docs/experiments/README.md) · [English paper (PDF)](docs/paper/report-en.pdf) · [English summary](docs/paper/report-en.md) · [Original report in French (PDF)](docs/paper/rapport-final-fr.pdf)

Course project for **SYS819 – Deep Learning** at ÉTS Montréal, carried out in connection with Naova’s vision team.

Naova is a student robotics club at ÉTS Montréal whose humanoid robots play soccer at RoboCup. When I joined the vision team, the club was moving from the NAO V6 to the Booster K1. Without access to the factory detector’s weights, we couldn’t fine-tune it on our own footage.

I trained **M0**, a YOLO26s detector the club can adapt. This photo shows all six classes I selected for the project.

![M0 detects three robots, the ball, two goalposts and L, T and X field intersections.](docs/figures/m0-robocup.jpg)

*M0 predictions on a photo of B-Human vs. UT Austin at RoboCup 2016. [Original photo by ubahnverleih](https://commons.wikimedia.org/wiki/File%3ARoboCup_2016_Leipzig_-_Standard_Platform_League_%2839%29.jpg) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/).*

The viewer lets you draw one of 30 held-out TORSO-21 images at random and compare M0’s predictions with the reference annotations. **[Explore M0 detections](https://iselinecastel-source.github.io/robocup-vision/demo/?lang=en)**

## Cleaning and preparing the data

I trained M0 on [TORSO-21](https://github.com/bit-bots/TORSO_21_dataset), a dataset published by Hamburg Bit-Bots. It combines annotated images captured by soccer robots on different fields with images generated in simulation.

Preparing the data took the most time. I found no exact duplicates among the 15,464 images I selected. Yet **316 pairs of visually similar frames** spanned training and test sets. Evaluating M0 on scenes it had nearly seen before could inflate its scores.

To keep the footage, I grouped frames by video sequence and visual similarity using dHash. I kept each group in one split while balancing image counts and class frequencies. No flagged pair crossed the new split boundaries.

I also automated annotation checks. My program clipped 3,834 boxes to the image boundaries and discarded 10 invalid annotations.

## TORSO-21 results

| Test on 1,539 real images | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| M0 · six-class average | 89.2% | 79.0% | **87.1%** | 53.7% |

## Ball detection on Naova camera footage

I compared M0 with [Bit-Bots’ YOEO](https://github.com/bit-bots/YOEO) on 1,361 images from the club’s two robot cameras.

| Camera | M0 precision | YOEO precision | M0 recall | YOEO recall |
| --- | ---: | ---: | ---: | ---: |
| Upper · 275 images | 90.9% | 86.8% | 90.9% | 90.1% |
| Lower · 1,086 images | **94.0%** | 84.8% | **98.4%** | 95.3% |

Both models found nearly the same number of balls on the upper camera. On the lower camera, M0 produced fewer false positives than YOEO (67 vs. 180). Some reference boxes are misplaced, which may penalize both models.

[Explore all three experiments, class-level results and limitations](docs/experiments/README.md)

## Run the application

```bash
python -m pip install -r requirements.txt
python main.py
```

Choose **Dossier d’images local → Parcourir…** (local image folder → Browse) to audit a folder and find exact duplicates. The app can export a CSV selection and preserves the original files. The full Colab workflows are under **Options avancées**.

If you have received the M0 weights, install `requirements-mini.txt`, check **Détecter avec M0** and select the file using **Poids M0…**. Annotated images open in a local gallery. [Model card](docs/model.md)

## Data and model access

I can provide **the trained M0 weights and the final TORSO-21 dataset prepared for this project** upon request. [Contact me on GitHub](https://github.com/iselinecastel-source)

To rebuild the dataset from the original files, download TORSO-21 from Hamburg Bit-Bots. [Official dataset](https://github.com/bit-bots/TORSO_21_dataset) · [Setup guide](docs/data.md)

## Explore the code

- [Data audit](src/data_control/main.py) and [cleaning](src/data_cleaning/main.py) check annotations, compute fingerprints and preserve the original files.
- [Split assignment](src/data_preparation/main.py) keeps related frames together and checks for overlap between splits.
- [Training](src/training/main.py), [evaluation](src/evaluation/main.py) and [YOEO integration](src/comparison/bitbots.py) support the research workflow.
- [Colab notebook generation](src/remote.py) separates large GPU runs from local analysis. Research inputs are not distributed.

## Checks

<details>
<summary>Run local checks</summary>

From the repository root, run these commands in order. The notebook check validates generated Python syntax without launching Colab.

```bash
python src/torso_demo.py --prepare-only --lang en
python tests/check_notebooks.py
```

</details>

## Credits

Independent student project by [Iseline Castel](https://github.com/iselinecastel-source). Research data sources include TORSO-21, SPL, HULKs and the Open Research Challenge. Built with [Ultralytics](https://github.com/ultralytics/ultralytics), [Bit-Bots YOEO](https://github.com/bit-bots/YOEO) and [CVAT](https://github.com/cvat-ai/cvat). Third-party software, datasets and weights remain subject to their own terms.

## License

The code is released under the [AGPL-3.0](LICENSE). The bundled TORSO-21 images and annotations retain their [MIT license](demo_images/torso21/LICENSE).
