# RoboCup Vision

**Object detection for Naova’s humanoid soccer robots** · [Français](README.fr.md) · [Experiments](docs/experiments/README.md) · [English paper (PDF)](docs/paper/report-en.pdf) · [English summary](docs/paper/report-en.md) · [Original report in French (PDF)](docs/paper/rapport-final-fr.pdf)

**[Explore M0 detections](https://iselinecastel-source.github.io/robocup-vision/demo/?lang=en)**

<a href="https://iselinecastel-source.github.io/robocup-vision/demo/?lang=en"><img src="docs/demo/preview.webp" width="600" alt="Clickable preview of M0 detections on TORSO-21"></a>

Click the preview to draw from 30 held-out test images and display M0 predictions or the reference labels.

> **[Run the local demo](#run-the-demo)**
> Run the cleaning and YOLO preparation pipeline on **30 real TORSO-21 images**. The audit and export run on CPU and produce HTML reports.

Naova is a student robotics club at ÉTS Montréal whose humanoid robots play soccer at RoboCup. When I joined the vision team, the club was moving from the NAO V6 to the Booster K1. Without access to the factory detector’s weights, we couldn’t fine-tune it on our own footage.

I trained **M0**, a YOLO26s detector the club can adapt. This photo shows all six classes I selected for the project.

![M0 detects three robots, the ball, two goalposts and L, T and X field intersections.](docs/figures/m0-robocup.jpg)

*M0 predictions on a photo of B-Human vs. UT Austin at RoboCup 2016. [Original photo by ubahnverleih](https://commons.wikimedia.org/wiki/File%3ARoboCup_2016_Leipzig_-_Standard_Platform_League_%2839%29.jpg) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/).*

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

## Run the demo

The repository includes **120 annotated images** from the real TORSO-21 test set. Each run draws 30 images uniformly without replacement. Different runs may share some images. The demo checks the labels, excludes exact duplicates, keeps related frames together when splitting the data and trains and tests a small model on CPU. The demo starts from YOLO26s pretrained on COCO, fine-tunes it on the small TORSO-21 training split for one epoch and evaluates the resulting weights on the held-out test images.

```bash
python -m pip install -r requirements-mini.txt
python main.py
```

Choose **Démo TORSO-21** and click **Lancer**. All four steps are selected by default. The overview opens at the end and links to the reports from the selected steps. Each run writes the sampled filenames and HTML reports to a new folder under `results/demo_torso21/`. The first training run may download the public COCO-pretrained YOLO26s weights. You can also run `python src/torso_demo.py --lang en`.

Images and annotations by Hamburg Bit-Bots, under the MIT license. [Source project](https://github.com/bit-bots/TORSO_21_dataset) · [License](demo_images/torso21/LICENSE) · [Citation](demo_images/torso21/CITATION.cff)

**Audit your own images.** Choose **Dossier d’images local** (local image folder), then **Parcourir…** (Browse). The audit accepts unannotated images and can export a CSV excluding exact duplicates. The Colab workflows are under **Options avancées**.

### Evaluate M0 on 30 annotated images

In **Démo TORSO-21**, select **Tester M0 sur 30 images**, choose the M0 weights and click **Lancer**. The app evaluates the trained model on 30 annotated images from its held-out TORSO-21 test split. The report shows precision, recall and mAP for that sample.

## Run M0 on your own images

Install the demo dependencies and open the app. Choose **Dossier d’images local → Parcourir…** (local image folder → Browse), select a folder and check **Détecter avec M0**. Download `M0.pt` from the release, select it using **Poids M0…**, then click **Lancer**. Placing the file in `models/M0.pt` selects it automatically when the app opens.

M0 is already trained and runs inference on CPU. The browser displays a gallery with bounding boxes and confidence scores. The TORSO-21 demo remains available for trying the mini-training workflow.

[Download M0.pt](https://github.com/iselinecastel-source/robocup-vision/releases/download/m0-v1/M0.pt) · [Model card](docs/model.md)

## Data access

The demo requires no access to my files. To reproduce the experiments, download [TORSO-21 from Hamburg Bit-Bots](https://github.com/bit-bots/TORSO_21_dataset) and follow the [setup guide](docs/data.md).

To request access to the full prepared project dataset, contact me through [my GitHub profile](https://github.com/iselinecastel-source).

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

The code and M0 weights are released under the [AGPL-3.0](LICENSE). The bundled TORSO-21 images and annotations retain their [MIT license](demo_images/torso21/LICENSE).
