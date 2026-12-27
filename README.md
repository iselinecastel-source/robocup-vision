# RoboCup Vision

**Can a robot soccer detector still find the ball when it occupies only a few pixels?**

I built this Python pipeline to train and evaluate a six-class YOLO26s detector for humanoid soccer. The project began in the Naova vision team at ÉTS Montréal as part of SYS819. It covers dataset quality, leakage across video sequences, model training and comparison with Bit-Bots' YOEO.

[Français](README.fr.md) · [Run the demo](#run-the-demo) · [Experimental results](#experimental-results) · [Data and Colab](docs/data.md)

```mermaid
flowchart LR
    A[Images + labels] --> B[Audit and exact duplicates]
    B --> C[Group related frames]
    C --> D[Train / validation / test]
    D --> E[YOLO26s]
    E --> F[Evaluation reports]
    G[YOEO predictions] --> F
```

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

## Experimental results

The research run used 10,464 real frames and 5,000 simulated frames from TORSO-21. I grouped frames by sequence and dHash similarity before splitting, keeping simulated frames in training. The detector predicts the ball, robots, goalposts and L, T and X field intersections.

| Evaluation | Metric | M0 (YOLO26s) | YOEO |
| --- | --- | ---: | ---: |
| 1,539 held-out real TORSO-21 images · six classes | mAP@0.50 | 87.1% | — |
| 1,015 external match images · three shared classes | Macro recall | 79.4% | 38.1% |

For the external comparison, I used a confidence threshold of 0.25 and IoU of 0.50. Breaking down recall by ball size exposed a wider gap on small balls in SPL and HULKs footage. I corrected M0 predictions in CVAT to build the reference labels. That procedure may favor M0, and the same threshold need not suit both models. Independent annotation and latency tests on the Booster K1 remain open work.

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
