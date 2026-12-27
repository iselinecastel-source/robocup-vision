from pathlib import Path
import sys
import tempfile
import csv
import shutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import options
from data_control.main import main as control
from data_cleaning.main import main as clean
from data_preparation.main import main as prepare


def run():
    with tempfile.TemporaryDirectory() as tmp:
        a = options(1)
        a.out = Path(tmp)
        a.lang = "en"
        control(a)
        a.stage = 2
        clean(a)
        a.stage = 3
        prepare(a)
        prepare(a)
        with (a.out / "split.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 30
        assert len({(r["video"], r["target"]) for r in rows}) == 10
        assert {r["target"] for r in rows} == {"train", "val", "test"}
        assert len(list(a.out.glob("yolo_*/**/labels/*.txt"))) == 30
        a.root = a.out / "fixture"
        a.data = a.root / "DATASETS/TORSO_21/data"
        src = ROOT / "sample_data/reality/train"
        frames = yaml.safe_load((src / "annotations.yaml").read_bytes())["images"]
        names = sorted(frames)[:30]
        for source, split, subset in [
            ("reality", "train", names[:21]),
            ("reality", "test", names[21:27]),
            ("simulation", "train", names[27:]),
        ]:
            folder = a.data / source / split
            (folder / "images").mkdir(parents=True)
            for name in subset:
                shutil.copyfile(src / "images" / name, folder / "images" / name)
            path = (
                folder / "annotations.yaml"
                if source == "reality"
                else a.root
                / "CONTROLES/TORSO_21_SIMULATION/annotations_selection_5000.yaml"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                yaml.safe_dump({"images": {n: frames[n] for n in subset}}),
                encoding="utf8",
            )
        a.full = True
        a.optimize = True
        for a.stage, fn in enumerate((control, clean, prepare), 1):
            fn(a)
        with (a.out / "split.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        assert (
            len(
                [
                    r
                    for r in rows
                    if r["group"] == "simulation" and r["target"] == "train"
                ]
            )
            == 3
        )
        assert len(rows) == 30
        print("OK")


if __name__ == "__main__":
    run()
