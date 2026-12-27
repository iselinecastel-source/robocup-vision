"""Exercise the public ZIP workflow with a tiny fixture and no Drive access."""
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import csv
import sys
import tempfile
import zipfile

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torso
from common import options
from data_control.main import main as audit
from data_cleaning.main import main as clean
import data_preparation.main as prepare
from training.main import stop_m0, validate
from sample import BASE, generate


def test_public():
    generate()
    assert len(torso.plan()) == 15464
    trainer = SimpleNamespace(epoch=34, stop=False)
    stop_m0(trainer)
    assert not trainer.stop
    trainer.epoch = 35
    stop_m0(trainer)
    assert trainer.stop
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        names = sorted((BASE / "images").glob("*.png"))
        manifest = {}
        for source in ("reality", "simulation"):
            with zipfile.ZipFile(root / (source + ".zip"), "w") as archive:
                for part in torso.PARTS:
                    if not part.startswith(source + "/"):
                        continue
                    frames = {}
                    indices = {"reality/train": [0, 3], "reality/test": [6],
                               "simulation/train": [9, 12]}[part]
                    for i in indices:
                        name = f"{i+1}-frame:01.png"
                        key = f"{part}/images/{name}"
                        archive.write(names[i], key)
                        frames[name] = {"annotations": [{"type": "ball", "in_image": True,
                                                         "vector": [[10, 10], [30, 30]]}]}
                        if i != 12:
                            manifest[torso.key(key)] = {0:"train", 3:"val", 6:"test", 9:"train"}[i]
                    archive.writestr(part + "/annotations.yaml", yaml.safe_dump({"images":frames}))
        with patch.object(torso, "plan", return_value=manifest), patch.object(
            prepare, "M0_COUNTS", (2,1,1)
        ):
            torso.unpack(root, root / "data")
            assert len(list((root / "data").rglob("*.png"))) == 4
            a = options(1, ["--full", "--root", str(root)])
            for a.stage, step in enumerate([audit, clean, prepare.main], 1):
                step(a)
            with (a.out / "split.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            assert [r["target"] for r in rows] == ["train", "val", "test", "train"]
            validate(next(a.out.glob("yolo_*")), {"train":2,"val":1,"test":1}, 4)
    print("Public ZIP fixture OK")


if __name__ == "__main__":
    test_public()
