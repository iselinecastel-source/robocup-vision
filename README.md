# RoboCup Vision

**Object detection for Naova’s humanoid soccer robots** · [Français](README.fr.md) · [Experiments](docs/experiments/README.md)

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

### On real TORSO-21 images

Download and extract the [official real-world test subset](https://data.bit-bots.de/TORSO-21/reality/test.zip). Install the requirements from this repository and pass the extracted directory that contains `images/` and `annotations.yaml`.

```bash
python -m pip install -r requirements.txt
python src/torso_demo.py "/path/to/test" --lang en
```

The script randomly samples **30 sequences** and one annotated image per sequence, using a fixed seed to reproduce the selection. It adds one exact copy to exercise duplicate detection, then runs the audit, cleaning and YOLO export. Open `results/demo_torso21/3.html` to see the resulting split.

### Preview without an image download

The program draws **30 soccer field images** with robots, balls, goalposts and field intersections, then generates their annotations. Robot and ball positions vary using fixed random seeds, so each generation produces the same synthetic images.

An exact copy is added to test duplicate detection. After deduplication, **18 images go to training, 6 to validation and 6 to testing**.

Use Python 3.10+ with Tkinter. Run the following from the project directory in a virtual environment.

```bash
python -m pip install -r requirements.txt
python main.py
```

Choose **Démo synthétique**, check **Préparer le dataset YOLO** and click **Lancer**. The first three steps run locally without a GPU, an account or a dataset download. The interface is in French. Select English for the HTML reports.

For CPU training and evaluation, install `python -m pip install -r requirements-mini.txt`, reopen the app and check the fourth box.

## Data and model access

The demo requires no access to my files. To reproduce the experiments, download [TORSO-21 from Hamburg Bit-Bots](https://github.com/bit-bots/TORSO_21_dataset) and follow the [setup guide](docs/data.md).

To request access to the full prepared project dataset or to the M0 weights, contact me through [my GitHub profile](https://github.com/iselinecastel-source).

## Explore the code

- [Data audit](src/data_control/main.py) and [cleaning](src/data_cleaning/main.py) check annotations, compute fingerprints and preserve the original files.
- [Split assignment](src/data_preparation/main.py) keeps related frames together and checks for overlap between splits.
- [Training](src/training/main.py), [evaluation](src/evaluation/main.py) and [YOEO integration](src/comparison/bitbots.py) support the research workflow.
- [Colab notebook generation](src/remote.py) separates large GPU runs from local analysis. Research inputs are not distributed.

## Checks

<details>
<summary>Run local checks</summary>

From the repository root, run these commands in order. The training check uses mocks. The notebook check validates generated Python syntax without launching Colab.

```bash
python src/sample.py
python tests/check.py
python tests/check_public.py
python -c "import main; main.run(0, '', 3, 'en')"
python tests/check_training.py
python tests/check_notebooks.py
```

</details>

## Credits

Independent student project by [Iseline Castel](https://github.com/iselinecastel-source). Research data sources include TORSO-21, SPL, HULKs and the Open Research Challenge. Built with [Ultralytics](https://github.com/ultralytics/ultralytics), [Bit-Bots YOEO](https://github.com/bit-bots/YOEO) and [CVAT](https://github.com/cvat-ai/cvat). Third-party software, datasets and weights remain subject to their own terms.
