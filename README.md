# RoboCup Vision

**Object detection for Naova’s humanoid soccer robots** · [Français](README.fr.md) · [Experiments](docs/experiments/README.md) · [Run the demo](#run-the-demo)

Naova is a student robotics club at ÉTS Montréal. Its humanoid robots play soccer autonomously at RoboCup. Before a robot passes the ball, it has to locate the ball, find a teammate and spot opponents who might intercept the pass.

When I joined the vision team, Naova was starting to transition from the NAO V6 to the Booster K1. We had no access to the weights of the K1’s factory detector. If the robot mistook a person on the field for a player, we couldn’t fine-tune that detector on our own footage.

For my SYS819 project, I trained **M0**, a YOLO26s detector the club can adapt. I also wrote Python tools to audit new datasets, prepare annotations and evaluate models on match footage.

## Why preparing the data took longer than training

I originally planned to compare supervised and semi-supervised learning. While reviewing [TORSO-21](https://github.com/bit-bots/TORSO_21_dataset), I found nearly identical frames on both sides of the train/test split. I spent most of the project preparing the data and limited training to supervised learning.

![Similar frames A1 and A2 are assigned together. Flagged real-image pairs spanning splits drop from 316 to zero.](docs/figures/groups.svg)

**Finding similar frames.** SHA-256 found no identical files among 15,464 images. But two successive video frames can look almost identical even when the ball moves a few pixels. I computed a dHash fingerprint for each image and cached it for later experiments. Among 10,464 real frames, I found 1,333 candidate pairs, including 316 spanning training and test.

**Keeping the footage and splitting by sequence.** I grouped frames by their original video sequence and linked sequences that shared similar frames. In my first attempt, a single group accounted for 57.1% of the test set. I used simulated annealing to assign 35 groups while balancing image counts and class frequencies. The largest group’s share of the test set dropped to 26.4%. All 5,000 simulated images stayed in training.

**Repairing labels.** My program clipped 3,834 boxes to the image boundaries and discarded 10 invalid annotations. For field intersections, the dataset supplied only point coordinates. I converted each point into a centered box scaled to the image dimensions. The final dataset contained **115,043 labeled objects**.

[Image audit](src/data_control/main.py) · [Cleaning](src/data_cleaning/main.py) · [Split assignment and YOLO export](src/data_preparation/main.py)

## TORSO-21 results

I fine-tuned YOLO26s from COCO weights to detect balls, robots, goalposts and L, T and X field intersections. I stopped training on Google Colab after 36 epochs and kept the checkpoint from epoch 26, which had the highest validation mAP50–95.

| Test on 1,539 real images | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| M0 · six-class average | 89.2% | 79.0% | **87.1%** | 53.7% |

Scores dropped as the required overlap between predicted and reference boxes increased. For field intersections, I would also measure the pixel distance between the predicted center and the annotated point. That position is what the robot would use for localization.

## Ball detection on Naova camera footage

After the course, I found annotations dated 2023 in the club’s archives. I compared M0 with [Bit-Bots’ YOEO](https://github.com/bit-bots/YOEO) on all 1,361 images listed in the two camera label files, using a confidence threshold of 0.25 and a minimum IoU of 0.50.

| Camera | M0 precision | YOEO precision | M0 recall | YOEO recall |
| --- | ---: | ---: | ---: | ---: |
| Upper · 275 images | 90.9% | 86.8% | 90.9% | 90.1% |
| Lower · 1,086 images | **94.0%** | 84.8% | **98.4%** | 95.3% |

On the upper camera, the two detectors found nearly the same number of balls. The clearest difference on the lower camera was the number of false positives. I counted **67 for M0 and 180 for YOEO** against the available labels.

Some reference boxes are misplaced, so these results are preliminary. Before field deployment, I still need to compare M0 with the factory detector on the same images and measure inference time on the Booster K1.

[See all three experiments, class-level results and limitations](docs/experiments/README.md)

## Run the demo

Use Python 3.10+ with Tkinter. Run the following from the project directory in a virtual environment.

```bash
python -m pip install -r requirements.txt
python main.py
```

Choose **Démo synthétique**, check **Préparer le dataset YOLO** and click **Lancer**. The first three steps run locally without a GPU, an account or a dataset download. The interface is in French. Select English for the HTML reports.

| Check | Expected outcome |
| --- | --- |
| Exact duplicate | 31 generated files → 30 distinct images |
| Annotation conversion | 85 objects across six classes |
| Sequence grouping | 10 sequences, each assigned to a single split |
| Export | 18 training, 6 validation and 6 test images |

For a one-epoch CPU training and evaluation run, install `python -m pip install -r requirements-mini.txt`, reopen the app and check the fourth box. The first run may download pretrained weights. Subsequent runs reuse the local checkpoint. Open `results/mini_evaluation/05_evaluation.html` for the evaluation. The synthetic shapes exercise the software. Their scores do not estimate match performance.

Full experiments require [separate research inputs](docs/data.md). The public repository contains no match footage, trained M0 weights or private dataset links.

## Explore the code

- [Data audit](src/data_control/main.py) and [cleaning](src/data_cleaning/main.py) check annotations, compute fingerprints and preserve the original files.
- [Split assignment](src/data_preparation/main.py) groups related frames and uses simulated annealing to balance image counts and class representation.
- [Training](src/training/main.py), [evaluation](src/evaluation/main.py) and [YOEO integration](src/comparison/bitbots.py) support the research workflow.
- [Colab notebook generation](src/remote.py) separates large GPU runs from local analysis. Research inputs are not distributed.

## Checks

From the repository root, run these commands in order. The training check uses mocks. The notebook check validates generated Python syntax without launching Colab.

```bash
python src/sample.py
python tests/check.py
python -c "import main; main.run(0, '', 3, 'en')"
python tests/check_training.py
python tests/check_notebooks.py
```

## Credits

Independent student project by [Iseline Castel](https://github.com/iselinecastel-source). Research data sources include TORSO-21, SPL, HULKs and the Open Research Challenge. Built with [Ultralytics](https://github.com/ultralytics/ultralytics), [Bit-Bots YOEO](https://github.com/bit-bots/YOEO) and [CVAT](https://github.com/cvat-ai/cvat). Third-party software, datasets and weights remain subject to their own terms.
