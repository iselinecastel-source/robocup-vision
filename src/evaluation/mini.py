from pathlib import Path
import sys, os, tempfile, shutil, subprocess

ROOT = Path(__file__).resolve().parents[2]


def launch(lang):
    env = os.environ.copy()
    home = ROOT / "results/cache"
    home.mkdir(parents=True, exist_ok=True)
    python = Path(sys.executable)
    env.update(MPLBACKEND="Agg", OMP_NUM_THREADS="2", YOLO_AUTOINSTALL="false")
    out = ROOT / "results/mini_evaluation"
    out.mkdir(exist_ok=True, parents=True)
    log = out / "evaluation.log"
    with log.open("w", encoding="utf8") as f:
        proc = subprocess.run(
            [str(python), "-X", "utf8", "-u", str(Path(__file__).resolve()), lang],
            cwd=home,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        raise RuntimeError(log)
    return out / "05_evaluation.html"


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    from evaluation.main import evaluate
    from training.main import validate
    import torch

    torch.set_num_threads(2)
    (dataset,) = list((ROOT / "results/demo").glob("yolo_*"))
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "sample"
        shutil.copytree(dataset, data)
        yaml = validate(data, {"train": 18, "val": 6, "test": 6}, 85)
        evaluate(
            ROOT / "results/mini_training/weights/best.pt",
            yaml,
            ROOT / "results/mini_evaluation",
            sys.argv[1],
            True,
        )
