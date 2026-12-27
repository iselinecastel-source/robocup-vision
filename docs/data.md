# Getting TORSO-21

[Français](data.fr.md) · [Back to the project](../README.md)

The synthetic demo works offline without TORSO-21. To try the image audit on real robot footage, start with the original test subset. The [Hamburg Bit-Bots repository](https://github.com/bit-bots/TORSO_21_dataset#download-dataset-and-labels) contains the download script. The images and annotations are hosted on the [Bit-Bots data server](https://data.bit-bots.de/TORSO-21/).

## Try real images

1. Download [reality/test.zip](https://data.bit-bots.de/TORSO-21/reality/test.zip) and extract it outside this project. Allow space for both the ZIP and the extracted files.
2. Follow the [setup instructions](../README.md#run-the-demo) and launch `python main.py` from the `robocup-vision` directory.
3. Choose **Dossier d’images**, click **Parcourir…** and select the extracted `test/images` folder. This avoids including segmentation masks.
4. Select **Contrôler les données** and click **Lancer**. To export a list of unique readable files, also check **Sélectionner les images uniques (CSV)**. Reports appear under `results/`. This mode checks images only and leaves the originals untouched.

### Optional command-line download

Instead of downloading the ZIP manually, run these commands from a directory outside this project with Git and Python installed.

```bash
git clone https://github.com/bit-bots/TORSO_21_dataset.git
cd TORSO_21_dataset
python scripts/download_dataset.py --real --test
```

Select `TORSO_21_dataset/data/reality/test/images` in the app. For other subsets, run `python scripts/download_dataset.py --help`.

## Reproducing the research runs

The official test set contains 1,570 real images. I regrouped video sequences before training M0, so my test set contains 1,539 real images. The original download alone cannot reproduce those scores.

The full research modes expect project-specific files. Trained M0 weights, private links and club footage are not included.

## Local use

- **Dossier d’images** scans a directory recursively and writes the list of unique readable files under `results/`. Keep the output directory outside the input directory.
- Cached analysis expects precomputed audit files. See [the reader](../src/cached_analysis.py) for the schema.
- The offline evaluation views require the original summary and per-class CSVs under `results/M0_test/` or `results/M0_YOEO/`. Select the Colab option to generate a notebook instead.

## Research runs

Open the generated notebook under `results/` with a Colab kernel and run the cells after reviewing them. Choose a GPU for full training and evaluation. Copy outputs out of the temporary runtime before disconnecting.

The raw-data notebook mounts your own Google Drive, which gives the runtime access beyond the project folder. Use it only with trusted code. It expects `MyDrive/ETS/SYS819/DATASETS/TORSO_21/data`, the simulation selection and the original split CSV. See [data control](../src/data_control/main.py) and [split assignment](../src/data_preparation/main.py).

Prepared training and evaluation notebooks read user-supplied files from `/content/vision_inputs/`. See [the input manifest](../src/inputs.py) for the exact archive names. Use only trusted weights and archives.

| Mode | Required files |
| --- | --- |
| Prepared training | Three ZIP archives containing the original Takeout/Drive/YOLO_FINAL layout |
| TORSO-21 test | Same archives and best.pt |
| External comparison | best.pt, dataset_1015_annotees_YOLO.zip and predictions_yoeo.csv |
| Regenerate YOEO predictions | Same external test archive and best.pt, with network access for the Bit-Bots code and weights |

Only the synthetic demo and generic image audit are designed for immediate use without the original research inputs. Keep experimental data, generated notebooks and credentials outside version control.
