"""Run the preparation demo on a reproducible sample of real TORSO-21 images."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
import re
import shutil
import tempfile
from types import SimpleNamespace

import yaml

from common import ROOT, match_names
from data_control.main import main as audit
from data_cleaning.main import main as clean
from data_preparation.main import main as prepare


def run(test_folder, output, lang):
    images = test_folder / "images"
    output = output.resolve()
    if output.is_relative_to(test_folder.resolve()):
        raise ValueError("Choose an output directory outside the dataset.")
    available = {path.name for path in images.iterdir() if path.is_file()}
    with (test_folder / "annotations.yaml").open("rb") as stream:
        frames = yaml.safe_load(stream)["images"]
    frames = match_names(frames, available)
    sequences = defaultdict(list)
    for name in sorted(available.intersection(frames)):
        match = re.match(r"^(\d+)-", name)
        if match:
            sequences[match[1]].append(name)
    if len(sequences) < 30:
        raise ValueError("Expected the official real test subset with at least 30 sequences.")

    rng = random.Random(819)
    names = [rng.choice(sequences[seq]) for seq in rng.sample(sorted(sequences), 30)]
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="torso-demo-") as temporary:
        root = Path(temporary)
        sample = root / "reality/train"
        sample_images = sample / "images"
        sample_images.mkdir(parents=True)
        for name in names:
            shutil.copyfile(images / name, sample_images / name)
        copy = f"{Path(names[0]).stem}-demo-copy{Path(names[0]).suffix}"
        shutil.copyfile(sample_images / names[0], sample_images / copy)
        selected = {name: frames[name] for name in names}
        selected[copy] = frames[names[0]]
        (sample / "annotations.yaml").write_text(
            yaml.safe_dump({"images": selected}), encoding="utf-8"
        )
        args = SimpleNamespace(
            root=root, data=root, out=output, full=False, optimize=False,
            threshold=6, lang=lang,
        )
        for args.stage, step in enumerate((audit, clean, prepare), start=1):
            step(args)
    return output / "3.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_folder", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results/demo_torso21")
    parser.add_argument("--lang", choices=["fr", "en"], default="fr")
    args = parser.parse_args()
    print(run(args.test_folder, args.out, args.lang))
