"""Validate user-provided Colab files without embedding any share links."""
from pathlib import Path


def fetch(stage, folder):
    archives = [f"takeout-20261124T215900Z-1-{i:03}.zip" for i in range(1, 4)]
    test = ["best.pt", "dataset_1015_annotees_YOLO.zip"]
    files = {4: archives, 5: ["best.pt"] + archives,
             6: test + ["predictions_yoeo.csv"], 7: test}[stage]
    missing = [name for name in files if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Upload to {folder}: {', '.join(missing)}")
    return folder
