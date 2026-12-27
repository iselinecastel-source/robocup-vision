import sys, tempfile, zipfile
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import training.main as m


def check():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        dataset = next(
            (Path(__file__).resolve().parents[1] / "results/demo").glob("yolo_*")
        )
        files = [p for p in dataset.rglob("*") if p.is_file()]
        for i, name in enumerate(m.ARCHIVES):
            with zipfile.ZipFile(base / name, "w") as z:
                for file in files[i::3]:
                    z.write(
                        file,
                        "Takeout/Drive/YOLO_FINAL/"
                        + file.relative_to(dataset).as_posix(),
                    )
        validate = m.validate
        with patch.object(
            m,
            "validate",
            lambda path: validate(path, {"train": 18, "val": 6, "test": 6}, 85),
        ):
            folder = m.unpack(base, base / "content")
        config = folder / "dataset_colab.yaml"
        assert config.exists()
        for resume in [False, True]:
            run = base / str(resume)
            weights = run / "weights"
            weights.mkdir(parents=True)
            yolo = Mock()
            torch = Mock()
            if resume:
                (weights / "last.pt").touch()
                torch.load.return_value = {"epoch": 3, "optimizer": {}}

            def simulate(**kw):
                assert kw.get("resume", False) == resume
                if not resume:
                    assert (kw["epochs"], kw["batch"], kw["imgsz"]) == (100, 8, 640)
                for name in ["best.pt", "last.pt"]:
                    (weights / name).touch()
                (run / "results.csv").write_text(
                    "epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n1,0.5,0.4,0.3,0.2\n"
                )

            yolo.return_value.train.side_effect = simulate
            m.train(config, run, "fr", torch, yolo)
            assert "20.00%" in (run / "04_training.html").read_text(encoding="utf8")
            assert (run / "ENTRAINEMENT_TERMINE.txt").exists()
    print("Training checks OK")


if __name__ == "__main__":
    check()
