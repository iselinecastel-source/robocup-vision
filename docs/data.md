# Getting TORSO-21

[Français](data.fr.md) · [Back to the project](../README.md)

The demo uses the 120 TORSO-21 images included in this repository. To try the image audit on real robot footage, start with the original test subset. The [Hamburg Bit-Bots repository](https://github.com/bit-bots/TORSO_21_dataset#download-dataset-and-labels) contains the download script. The images and annotations are hosted on the [Bit-Bots data server](https://data.bit-bots.de/TORSO-21/).

## Try real images

1. Download [reality/test.zip](https://data.bit-bots.de/TORSO-21/reality/test.zip) and extract it outside this project. Allow space for both the ZIP and the extracted files.
2. Follow the [setup instructions](../README.md#run-the-demo) and launch `python main.py` from the `robocup-vision` directory.
3. Choose **Dossier d’images local**, click **Parcourir…** and select the extracted `test/images` folder. This avoids including segmentation masks.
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

### Rebuild the M0 split and train on Colab

The [split manifest](../src/m0_split.tsv) maps hashed relative paths to the original assignments. It selects the same 10,464 real frames and 5,000 simulated frames without another random draw.

1. Place [reality.zip](https://data.bit-bots.de/TORSO-21/reality.zip) and [simulation.zip](https://data.bit-bots.de/TORSO-21/simulation.zip) together. Allow **241 GB** for the archives plus **31 GB** for extraction. If the official data is already extracted, skip to step 3.
2. From this repository, replace the example paths below. The destination directory must be new. Only selected images and the three annotation files are extracted.

```bash
python src/torso.py "/path/to/archives" "/path/to/TORSO_21_dataset/data"
```

3. Put `TORSO_21_dataset` at the root of your own My Drive. Each of `data/reality/train`, `data/reality/test` and `data/simulation/train` must contain `images/` and `annotations.yaml`. The ZIPs can stay off Drive.
4. Run `python main.py`, choose **Options avancées → TORSO-21 complet**, select the steps and click **Lancer**. Checking the fourth box includes training and testing. Open the notebook generated in `results/` on Colab.
5. Review the code before mounting your own Drive. The runtime can access the entire mounted Drive. Allow at least 36 GB of free runtime storage for preparation. Select a GPU for training and run the cells. Results go to `TORSO_21_dataset/SYS819_exports/` on Drive.

Before training, the pipeline checks the split sizes (12,382 / 1,543 / 1,539) and 115,043 objects. It keeps the original 100-epoch schedule and stops after 36 epochs. Evaluation uses the best checkpoint from the new run. Hardware, data ordering and numerical operations can affect scores. Epoch 26 was best in the original run.

## Local use

- **Dossier d’images local** scans a directory recursively and writes the list of unique readable files under `results/`. Keep the output directory outside the input directory.
- Cached analysis expects precomputed audit files. See [the reader](../src/cached_analysis.py) for the schema.
- The offline evaluation views require the original summary and per-class CSVs under `results/M0_test/` or `results/M0_YOEO/`. Select the Colab option to generate a notebook instead.

## Research runs

Open the generated notebook under `results/` with a Colab kernel and run the cells after reviewing them. Choose a GPU for full training and evaluation. Copy outputs out of the temporary runtime before disconnecting.

Prepared training and evaluation notebooks read user-supplied files from `/content/vision_inputs/`. See [the input manifest](../src/inputs.py) for the exact archive names. Use only trusted weights and archives.

| Mode | Required files |
| --- | --- |
| Prepared training | Three ZIP archives containing the original Takeout/Drive/YOLO_FINAL layout |
| TORSO-21 test | Same archives and best.pt |
| External comparison | best.pt, dataset_1015_annotees_YOLO.zip and predictions_yoeo.csv |
| Regenerate YOEO predictions | Same external test archive and best.pt, with network access for the Bit-Bots code and weights |

Keep experimental data, generated notebooks and credentials outside version control.
