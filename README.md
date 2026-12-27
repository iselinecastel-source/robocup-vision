# RoboCup Vision

**Object detection for humanoid soccer robots** · [Français](README.fr.md) · [Run the demo](#run-the-demo) · [Explore the code](#explore-the-code)

I trained **M0**, a YOLO26s detector, for the Naova vision team at ÉTS Montréal. A robot looking down at its feet sees a very different ball from one looking across the field. I wanted to know where my model gained the most over [Bit-Bots’ YOEO](https://github.com/bit-bots/YOEO).

![Ball recall on 423 SPL and HULKs annotations. For the smallest balls M0 achieves 78.8% and YOEO 32.5%. For the largest, recall reaches 97.4% and 87.8%.](docs/figures/ball-recall.svg)

**M0 found 63 of the 80 smallest balls. YOEO found 26.** For the largest balls, the gap narrowed to 112 versus 101 out of 115. A single recall score would have hidden that difference.

<details>
<summary>How I measured apparent size and checked the comparison</summary>

I divided each annotated ball’s bounding-box area by the image area. I defined quartiles on all 459 balls, then excluded 36 from external cameras to focus on robot-mounted cameras. This explains the unequal group sizes. In Q1, each box occupied at most 0.42% of the image. Apparent size also depends on framing and occlusion, so it cannot establish distance by itself.

| Group | Annotated balls | M0 detections | YOEO detections |
| --- | ---: | ---: | ---: |
| Q1 · smallest | 80 | 63 | 26 |
| Q2 | 114 | 95 | 65 |
| Q3 | 114 | 110 | 97 |
| Q4 · largest | 115 | 112 | 101 |

</details>

## What I built

**1. A check for data leakage.** I found **316 pairs of similar frames** spanning the original TORSO-21 training and test sets. I linked frames by video sequence and dHash distance (at most 6 of 64 bits), then assigned whole groups to splits using simulated annealing. After reassignment, **zero pairs met that cross-split criterion**. I kept all 5,000 simulated images in training.

**2. A six-class detector.** I converted annotations into YOLO boxes for balls, robots, goalposts and L, T and X field intersections. I fine-tuned YOLO26s from COCO weights on Colab. Validation mAP50–95 peaked at epoch 26. I stopped after 36 epochs and kept the best checkpoint.

**3. A comparison on other matches.** Both models had used TORSO-21 with potentially different splits. I reviewed 1,015 images from SPL, HULKs and the Open Research Challenge in CVAT, then compared the three shared classes at confidence 0.25 and IoU 0.50.

## Results

| Test set | Measure | M0 | YOEO |
| --- | --- | ---: | ---: |
| TORSO-21 · 1,539 real images · six classes | mAP50 | **87.1%** | — |
| TORSO-21 · same test | mAP50–95 | **53.7%** | — |
| Other matches · 1,015 images · three classes | Macro precision | **83.3%** | 66.8% |
| Other matches · same test | Macro recall | **79.4%** | 38.1% |

The drop from mAP50 to mAP50–95 shows how much stricter box overlap requirements affect the scores. Field intersections illustrate why this matters. Their reference boxes were constructed around annotated points. For robot localization, I would also measure the pixel error between predicted and annotated centers.

> **Evaluation limits** · I corrected M0 predictions in CVAT. Of 3,102 reference boxes, 76.5% retained M0’s class and coordinates within 0.01 pixel. That may favor M0. The same confidence threshold may also affect the two models differently. My next steps are independent annotation and a latency test on the Booster K1 before any field deployment.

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
