"""Entraînement M0 sur la machine Colab."""

import csv, hashlib, os, re, shutil, zipfile
from pathlib import Path
from collections import Counter

EPOCHS, IMGSZ, BATCH, WORKERS = 100, 640, 8, 2
COUNTS = {"train": 12382, "val": 1543, "test": 1539}
ARCHIVES = [
    "takeout-20261124T215900Z-1-001.zip",
    "takeout-20261124T215900Z-1-002.zip",
    "takeout-20261124T215900Z-1-003.zip",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def unpack(source, work):
    work.mkdir(parents=True, exist_ok=True)
    paths = [source / name for name in ARCHIVES]
    # zipfile vérifie le CRC pendant l’extraction.
    for src in paths:
        if not src.is_file():
            raise FileNotFoundError(src)
    signature = str([(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths])
    folder = work / hashlib.sha256(signature.encode()).hexdigest()[:16]
    dataset = folder / "Takeout/Drive/YOLO_FINAL"
    done = folder / ".ready"
    if done.exists():
        return dataset
    folder.mkdir(exist_ok=True)
    seen = set()
    for src in paths:
        print("Extraction", src.name, flush=True)
        local = src
        with zipfile.ZipFile(local) as z:
            entries = [
                m
                for m in z.infolist()
                if m.filename.startswith("Takeout/Drive/YOLO_FINAL/") and not m.is_dir()
            ]
            if (
                shutil.disk_usage(work).free
                < sum(m.file_size for m in entries) + 3_000_000_000
            ):
                raise RuntimeError("Espace Colab insuffisant pour décompresser")
            for m in entries:
                target = (folder / m.filename).resolve()
                if not target.is_relative_to(dataset.resolve()) or target in seen:
                    raise ValueError(m.filename)
                seen.add(target)
                z.extract(m, folder)

    validate(dataset)
    done.touch()
    return dataset


def validate(
    dataset, expected_counts=COUNTS, expected_objects=115043, check_images=True
):
    counts = {}
    all_labels = []
    for split, expected in expected_counts.items():
        imgdir = dataset / split / "images"
        lbldir = dataset / split / "labels"
        if not imgdir.is_dir() or not lbldir.is_dir():
            raise RuntimeError(f"Manque le dossier {imgdir} ou {lbldir}")
        imgs = [
            p
            for p in imgdir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
        labs = list(lbldir.glob("*.txt"))
        if len(imgs) != expected or len(labs) != expected:
            raise RuntimeError(
                f"{split}: attendu {expected} images et labels, obtenu {len(imgs)}/{len(labs)}"
            )
        img_stems = [p.stem for p in imgs]
        if len(set(img_stems)) != len(img_stems) or {p.stem for p in labs} != set(
            img_stems
        ):
            raise RuntimeError(f"Correspondance images-labels incorrecte dans {split}")
        counts[split] = (len(imgs), len(labs))
        all_labels.extend(labs)
        if check_images:
            from PIL import Image

            for j, path in enumerate(imgs):
                try:
                    with Image.open(path) as im:
                        im.verify()
                except Exception as e:
                    raise RuntimeError(f"Image illisible : {path}") from e
            print("Images lisibles :", split, flush=True)

    classes = Counter()
    for label in all_labels:
        # Les labels vides sont autorises (image sans objet)
        with open(label, encoding="utf-8-sig") as f:
            for lineno, line in enumerate(f, 1):
                a = line.strip().split()
                if not a:
                    continue
                if len(a) != 5:
                    raise RuntimeError(
                        f"Format YOLO attendu : 5 colonnes : {label}:{lineno} -> {a}"
                    )
                try:
                    vals = [float(v) for v in a]
                    cls = int(vals[0])
                    if cls != vals[0] or not (0 <= cls < 6):
                        raise ValueError("classe hors limites")
                    x, y, w, h = vals[1:]
                    if (
                        not all(map(lambda v: 0 <= v <= 1, (x, y, w, h)))
                        or w <= 0
                        or h <= 0
                    ):
                        raise ValueError("coordonnees YOLO invalides")
                except ValueError as e:
                    raise RuntimeError(
                        f"Annotation incorrecte : {label}:{lineno} -> {a}"
                    ) from e
                classes[cls] += 1
    print("Repartition verifiee :", counts)
    print("Objets par classe (ID 0..5) :", dict(sorted(classes.items())))
    if sum(classes.values()) != expected_objects:
        raise ValueError(f"Nombre d’objets inattendu : {sum(classes.values())}")

    # 5) YAML LOCAL avec chemin adapte au Colab (on ne modifie pas le YAML original)
    import yaml

    original_yaml = dataset / "dataset.yaml"
    if not original_yaml.is_file():
        raise FileNotFoundError(f"Fichier dataset.yaml manquant: {original_yaml}")
    with open(original_yaml, encoding="utf-8") as f:
        original = yaml.safe_load(f)
    expected_names = [
        "ball",
        "robot",
        "goalpost",
        "L-Intersection",
        "T-Intersection",
        "X-Intersection",
    ]
    names = original.get("names")
    if isinstance(names, dict):
        names = [names[k] if k in names else names[str(k)] for k in range(6)]
    if original.get("nc") != 6 or names != expected_names:
        raise RuntimeError(f"Classes inattendues dans dataset.yaml: {original}")
    new_config = {}
    new_config.update(
        path=str(dataset),
        train="train/images",
        val="val/images",
        test="test/images",
        nc=6,
        names=expected_names,
    )
    local_yaml = dataset / "dataset_colab.yaml"
    with open(local_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(new_config, f, sort_keys=False, allow_unicode=True)

    print("DATASET VALIDE :", local_yaml, flush=True)
    return local_yaml


def write_report(run_dir, lang, mini=False):
    with (run_dir / "results.csv").open(encoding="utf-8-sig") as f:
        rows = [
            {k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)
        ]
    keys = [
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]
    best = max(rows, key=lambda r: float(r[keys[-1]]))
    names = (
        ["Précision", "Rappel", "mAP50", "mAP50–95"]
        if lang == "fr"
        else ["Precision", "Recall", "mAP50", "mAP50–95"]
    )
    cells = "".join(
        f"<tr><td>{n}</td><th>{float(best[k]):.2%}</th></tr>"
        for n, k in zip(names, keys)
    )
    title = (
        "Meilleure mAP50–95 en validation"
        if lang == "fr"
        else "Best validation mAP50–95"
    )
    page = f"""<!doctype html><html lang="{lang}"><meta charset="utf-8"><title>SYS819 · YOLO26s</title>
    <style>body{{font:16px/1.55 system-ui;background:#f2f6fa;color:#33214c;max-width:820px;margin:5% auto}}main{{padding:5%;background:white;border-top:5px solid #8655c5}}table,img{{width:100%}}td,th{{padding:9px;border-bottom:1px solid #dae4ef}}th{{text-align:right}}a{{color:#7038ac}}body{{background:linear-gradient(125deg,#f1ebff,#fff4fa);color:#33214c}}main{{border:1px solid #e6daf7;border-radius:18px;background:linear-gradient(110deg,#8451d1,#d94b97) top/100% 6px no-repeat,white}}h1,h2{{color:#52227c}}small{{color:#922064}}a{{color:#702a96}}nav a,footer a{{background:#efe8ff;border-radius:8px;padding:6px 10px;text-decoration:none}}a:hover{{text-decoration:underline}}table{{border-collapse:collapse}}tr:nth-child(even){{background:#faf6ff}}th{{color:#592890;background:#f1eaff}}tr:nth-child(even) th{{color:#90235e;background:#fce8f4}}td,th{{border-color:#eee5f7}}meter{{accent-color:#8650cd}}meter::-webkit-meter-bar{{background:#f3eafc;border:none}}meter::-webkit-meter-optimum-value{{background:linear-gradient(90deg,#8661d8,#d450a0)}}svg{{max-width:100%;height:auto}}@media print{{body{{background:white}}main{{border:0}}}}</style>
    <main>SYS819 / NAOVA · TORSO-21<h1>04 — YOLO26s</h1>
    <p>Train 12 382 · Validation 1 543 · 640 px · Batch 8</p>
    <h2>{title}</h2><p>Epoch {int(float(best['epoch']))} / {len(rows)}</p>
    <table>{cells}</table><p><a href="results.csv">CSV</a> · <a href="weights/best.pt">best.pt</a> · <a href="weights/last.pt">last.pt</a></p>"""
    if mini:
        page = page.replace(
            "Train 12 382 · Validation 1 543 · 640 px · Batch 8",
            (
                "Poids de départ YOLO26s préentraînés sur COCO · 1 époque sur TORSO-21 · 320 px · Lot de 2"
                if lang == "fr"
                else "COCO-pretrained YOLO26s weights · 1 epoch on TORSO-21 · 320 px · Batch 2"
            ),
        ).replace(
            "04 — YOLO26s",
            "YOLO26s · Démo CPU" if lang == "fr" else "YOLO26s · CPU demo",
        )
    if (run_dir / "results.png").exists():
        page += '<img src="results.png" alt="YOLO26s">'
    (run_dir / "04_training.html").write_text(page + "</main></html>", encoding="utf8")


def finish(run_dir):
    for name in ["weights/best.pt", "weights/last.pt", "results.csv"]:
        if not (run_dir / name).is_file():
            raise FileNotFoundError(run_dir / name)
    (run_dir / "ENTRAINEMENT_TERMINE.txt").write_text("OK")


def stop_m0(trainer):
    # Keep the 100-epoch learning-rate schedule used before the manual stop.
    if trainer.epoch + 1 >= 36:
        trainer.stop = True


def train(local_yaml, run_dir, lang, torch, YOLO, mini=False, replay_m0=False):
    last_pt = run_dir / "weights" / "last.pt"
    finished_flag = run_dir / "ENTRAINEMENT_TERMINE.txt"

    def checkpoint_valide(path):
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            return (
                isinstance(ckpt, dict)
                and isinstance(ckpt.get("epoch"), int)
                and ckpt["epoch"] >= 0
                and ckpt.get("optimizer") is not None
            )
        except Exception as e:
            print("Checkpoint inutilisable :", path.name, str(e)[:160])
            return False

    # Utiliser last.pt, ou un checkpoint d epoque precedent s il est corrompu.
    import re

    candidats = ([last_pt] if last_pt.exists() else []) + sorted(
        (
            p
            for p in (run_dir / "weights").glob("epoch*.pt")
            if re.fullmatch(r"epoch\d+\.pt", p.name)
        ),
        key=lambda p: int(re.search(r"\d+", p.stem).group()),
        reverse=True,
    )
    checkpoint = next((p for p in candidats if checkpoint_valide(p)), None)

    if finished_flag.exists():
        print("ENTRAINEMENT DEJA TERMINE. Poids :", run_dir / "weights" / "best.pt")
    elif checkpoint is not None:
        print("REPRISE depuis :", checkpoint, flush=True)
        model = YOLO(str(checkpoint))
        # Le checkpoint restaure l optimiseur, les epochs et les parametres precedents.
        model.train(resume=True, data=str(local_yaml), device="cpu" if mini else 0)
        finish(run_dir)
    else:
        # Eviter de perdre un entrainement si tous les checkpoints sont illisibles.
        if (
            candidats
            or (run_dir / "results.csv").exists()
            or (run_dir / "weights/best.pt").exists()
        ):
            raise RuntimeError(
                "Des checkpoints existent, mais aucun ne permet une reprise. Intervention manuelle necessaire."
            )
        print("NOUVEL ENTRAINEMENT : telechargement yolo26s.pt", flush=True)
        model = YOLO("yolo26s.pt")
        if replay_m0:
            model.add_callback("on_train_epoch_end", stop_m0)
        model.train(
            data=str(local_yaml),
            epochs=1 if mini else EPOCHS,
            seed=0,
            deterministic=True,
            optimizer="auto",
            imgsz=320 if mini else IMGSZ,
            batch=2 if mini else BATCH,
            device="cpu" if mini else 0,
            workers=0 if mini else WORKERS,
            project=str(run_dir.parent),
            name=run_dir.name,
            exist_ok=True,
            save=True,
            save_period=1,
            cache=False,
            amp=not mini,
            patience=100,
            plots=True,
        )
        finish(run_dir)
    write_report(run_dir, lang, mini)
    print("CHECKPOINTS ET RESULTATS :", run_dir)
    print("BEST :", run_dir / "weights" / "best.pt")
    print("LAST :", run_dir / "weights" / "last.pt")


def start(root, lang, work=Path("/content/sys819_m0")):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Choisis un GPU Colab avant de lancer l’entraînement.")
    from ultralytics import YOLO

    run_dir = (
        root.parent if root.name == "vision_inputs" else root
    ) / "SYS819_exports/training/YOLO26s_M0_01"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "ENTRAINEMENT_TERMINE.txt").exists():
        write_report(run_dir, lang)
    else:
        dataset = unpack(
            (
                root
                if root.name == "vision_inputs"
                else root / "DATASETS_PREPARES/TORSO_21/YOLO_FINAL_ZIPPE"
            ),
            work,
        )
        train(dataset / "dataset_colab.yaml", run_dir, lang, torch, YOLO)
    return run_dir / "04_training.html"
