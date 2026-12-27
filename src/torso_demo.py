"""Run the preparation and training demo on a fresh sample of TORSO-21."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import random
import shutil
import tempfile
from types import SimpleNamespace

import yaml

from common import ROOT, load, match_names
from data_control.main import main as audit
from data_cleaning.main import main as clean
from data_preparation.main import main as prepare

DEMO_POOL = ROOT / "demo_images/torso21"


def run(test_folder=DEMO_POOL, output=None, lang="fr", stage=4):
    images = test_folder / "images"
    destination = (output or ROOT / "results/demo_torso21").resolve()
    if destination.is_relative_to(test_folder.resolve()):
        raise ValueError("Choose an output directory outside the dataset.")
    available = {path.name for path in images.iterdir() if path.is_file()}
    with (test_folder / "annotations.yaml").open("rb") as stream:
        frames = yaml.safe_load(stream)["images"]
    frames = match_names(frames, available)
    names = random.SystemRandom().sample(sorted(available.intersection(frames)), 30)

    destination.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run-", dir=destination))
    (out / "draw.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="torso-demo-") as temporary:
        root = Path(temporary)
        sample = root / "reality/train"
        sample_images = sample / "images"
        sample_images.mkdir(parents=True)
        for name in names:
            shutil.copyfile(images / name, sample_images / name)
        selected = {name: frames[name] for name in names}
        (sample / "annotations.yaml").write_text(
            yaml.safe_dump({"images": selected}), encoding="utf-8"
        )
        args = SimpleNamespace(
            root=root, data=root, out=out, full=False, optimize=False,
            threshold=6, lang=lang,
        )
        steps = (audit, clean, prepare)
        for args.stage, step in enumerate(steps[:stage], start=1):
            step(args)

    if stage < 4:
        return out / f"{stage}.html"

    import torch
    from ultralytics import YOLO
    from training.main import train, validate
    from evaluation.main import evaluate

    torch.set_num_threads(2)
    with (out / "split.csv").open(encoding="utf-8-sig", newline="") as stream:
        counts = Counter(row["target"] for row in csv.DictReader(stream))
    objects = sum(len(row["labels"]) for row in load(out / "selection.json")["rows"])
    dataset, = out.glob("yolo_*")
    config = validate(dataset, counts, objects)
    training = out / "training"
    training.mkdir()
    train(config, training, lang, torch, YOLO, mini=True)
    return evaluate(training / "weights/best.pt", config, out / "evaluation", lang, mini=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_folder", nargs="?", type=Path, default=DEMO_POOL)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lang", choices=["fr", "en"], default="fr")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    print(run(args.test_folder, args.out, args.lang, 3 if args.prepare_only else 4))
