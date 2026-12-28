"""Evaluate the published M0 checkpoint on 30 held-out TORSO-21 images."""
import hashlib
from pathlib import Path
import shutil
import tempfile

from PIL import Image
import yaml

from common import CLASSES, ROOT
from data_control.main import inspect_box
from evaluation.main import evaluate
from torso import key, plan
from torso_demo import DEMO_POOL

SUPPLEMENT = ROOT / "demo_images/m0_test"
M0_SHA256 = "888cf92b9bdfa9bd79a1c6191b3dafb80bf3687ad9cc35b9ab534c872830e271"


def held_out_images():
    manifest = plan()
    selected = {}
    for folder in (DEMO_POOL, SUPPLEMENT):
        frames = yaml.safe_load((folder / "annotations.yaml").read_bytes())["images"]
        for name, frame in sorted(frames.items()):
            if manifest.get(key(f"reality/test/images/{name}")) != "test":
                if folder == SUPPLEMENT:
                    raise ValueError(f"Image outside the M0 test split: {name}")
                continue
            if name in selected:
                raise ValueError(f"Duplicate test image: {name}")
            selected[name] = (folder / "images" / name, frame)
    target_size = 30
    if len(selected) != target_size:
        raise ValueError(f"Expected {target_size} held-out images, got {len(selected)}")

    return selected


def run(weights, lang="fr"):
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != M0_SHA256:
        raise ValueError("Pour ce test, sélectionne les poids M0.pt de la release m0-v1.")
    selected = held_out_images()
    target_size = len(selected)

    destination = ROOT / "results/m0_test_sample"
    destination.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run-", dir=destination))
    (out / "images_test.txt").write_text("\n".join(sorted(selected)) + "\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="m0-test-") as work:
        dataset = Path(work)
        images = dataset / "test/images"
        labels = dataset / "test/labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for name, (path, frame) in sorted(selected.items()):
            shutil.copyfile(path, images / name)
            with Image.open(path) as image:
                width, height = image.size
            rows = []
            for annotation in frame.get("annotations", []):
                _, box = inspect_box(annotation, width, height, simulation=False)
                if box:
                    rows.append(f"{box[0]} " + " ".join(f"{value:.8f}" for value in box[1:]))
            (labels / Path(name).with_suffix(".txt")).write_text("\n".join(rows), encoding="utf-8")

        # Ultralytics requires train and val keys in YAML even when evaluating only split=test.
        config = dataset / "dataset.yaml"
        config.write_text(yaml.safe_dump({
            "path": str(dataset),
            "train": "test/images", "val": "test/images", "test": "test/images",
            "nc": len(CLASSES), "names": CLASSES,
        }), encoding="utf-8")
        return evaluate(weights, config, out, lang, sample_size=target_size)
