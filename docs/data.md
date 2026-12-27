# Research inputs and Colab

The public demo generates its own images locally. No dataset, private share link, trained checkpoint or prediction file is included. The full research modes expect the original file layouts and counts. They cannot reproduce the published metrics from a fresh clone alone.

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
