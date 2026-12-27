from pathlib import Path
import sys, os, subprocess

ROOT = Path(__file__).resolve().parents[2]


def launch(lang="fr"):
    env = os.environ.copy()
    home = ROOT / "results/cache"
    home.mkdir(parents=True, exist_ok=True)
    python = Path(sys.executable)
    env.update(MPLBACKEND="Agg", OMP_NUM_THREADS="2", YOLO_AUTOINSTALL="false")
    out = ROOT / "results/mini_training"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "ENTRAINEMENT_TERMINE.txt").is_file():
        from training.main import write_report

        write_report(out, lang, mini=True)
        return out / "04_training.html"
    log = out / "training.log"
    with log.open("w", encoding="utf8") as stream:
        proc = subprocess.run(
            [str(python), "-X", "utf8", "-u", str(Path(__file__).resolve()), lang],
            cwd=home,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        raise RuntimeError(f"Voir le journal : {log}")
    return out / "04_training.html"


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    from training.main import train, validate
    import torch

    torch.set_num_threads(2)
    from ultralytics import YOLO
    import tempfile, shutil
    import csv

    with (ROOT / "results/demo/split.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    folders = [
        p
        for p in (ROOT / "results/demo").glob("yolo_*")
        if all((p / r["export"]).is_file() for r in rows)
    ]
    if len(folders) != 1 or len(rows) != 30:
        raise ValueError("Vérifier la préparation de la démo")
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "demo"
        shutil.copytree(folders[0], data)
        config = validate(data, {"train": 18, "val": 6, "test": 6}, 85)
        train(
            config, ROOT / "results/mini_training", sys.argv[1], torch, YOLO, mini=True
        )
