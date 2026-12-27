from pathlib import Path
from collections import Counter
import csv, re, yaml
from common import match_names, options, report, table
from data_control.main import inspect_box, compare
from data_preparation.main import assign


def analyze(root, output, lang="fr"):
    a = options(
        1, ["--full", "--root", str(root), "--out", str(output), "--lang", lang]
    )
    rows = []
    stats = Counter()
    classes = Counter()
    issues = []
    for source in ("reality", "simulation"):
        base = a.root / "CONTROLES" / ("TORSO_21_" + source.upper())
        with (base / "_CACHE_SIMILARITE/empreintes_dhash.csv").open(
            encoding="utf-8-sig"
        ) as stream:
            cache = {e["fichier"]: e for e in csv.DictReader(stream)}
        sim = source == "simulation"
        for split in ["train"] if sim else ["train", "test"]:
            folder = a.data / source / split
            annotations = (
                base / "annotations_selection_5000.yaml"
                if sim
                else folder / "annotations.yaml"
            )
            frames = yaml.load(
                annotations.read_bytes(),
                Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader),
            )["images"]
            files = {
                p.name: p
                for p in (folder / "images").iterdir()
                if p.suffix.lower() in (".png", ".jpg", ".jpeg")
            }
            frames = match_names(frames, files)
            keys = match_names(
                {
                    Path(k).name: v
                    for k, v in cache.items()
                    if k.startswith(split + "/")
                },
                files,
            )
            if files.keys() != frames.keys() or not files.keys() <= keys.keys():
                raise ValueError(
                    f"{folder}: inventaire, cache ou annotations incomplets"
                )
            for name, path in sorted(files.items()):
                item = keys[name]
                if path.stat().st_size != int(item["taille_octets"]):
                    raise ValueError(f"Cache périmé : {name}")
                frame = frames[name]
                w, h = int(frame["width"]), int(frame["height"])
                video = re.match(r"^(\d+)-", name)
                key = path.relative_to(a.data).as_posix()
                rows.append(
                    dict(
                        image=key,
                        source=source,
                        split=split,
                        video=video[1] if video and not sim else key,
                        dhash=item["dhash_hex"],
                        width=w,
                        height=h,
                    )
                )
                for obj in frame.get("annotations", []):
                    status, box = inspect_box(obj, w, h, sim)
                    stats[status] += 1
                    if status in ["invalid", "clipped"]:
                        issues.append([key, status, obj.get("type")])
                    if box:
                        classes[box[0]] += 1
            print(source, split, len(files), flush=True)
    pairs = list(compare(rows, 6))
    table(a.out / "pairs.csv", "left right distance across_splits", pairs)
    table(a.out / "issues.csv", "image status class", issues)
    groups = assign(a, rows)
    fields = "image width height video group split target dhash"
    table(
        a.out / "inventory.csv", fields, ([r[k] for k in fields.split()] for r in rows)
    )
    targets = {r["image"]: r["target"] for r in rows}
    splits = Counter(targets.values())
    metrics = {
        "Images|Images": len(rows),
        "Objets retenus|Selected objects": sum(classes.values()),
        "Boîtes recadrées|Clipped boxes": stats["clipped"],
        "Annotations invalides|Invalid labels": stats["invalid"],
        "Paires dHash réelles ≤ 6|Real dHash pairs ≤ 6": sum(
            p[0].startswith("reality/") for p in pairs
        ),
        "Paires dHash simulées ≤ 6|Simulation dHash pairs ≤ 6": sum(
            p[0].startswith("simulation/") for p in pairs
        ),
        "Paires entre ensembles avant répartition|Cross-split pairs before": sum(
            p[3] for p in pairs
        ),
        "Paires entre ensembles après répartition|Cross-split pairs after": sum(
            targets[p[0]] != targets[p[1]] for p in pairs
        ),
        "Supergroupes réels|Real groups": groups,
        "Train|Train": splits["train"],
        "Validation|Validation": splits["val"],
        "Test|Test": splits["test"],
    }
    print(list(metrics.values()), flush=True)
    report(
        a,
        metrics,
        "Analyse des annotations et des dHash enregistrés. Noms et tailles vérifiés. Pixels et SHA-256 non relus. Comparaisons séparées pour les images réelles et simulées.|Saved dHash and annotation analysis. Names and sizes checked. Pixels and SHA-256 not verified. Real and simulated images compared separately.",
        ["inventory.csv", "pairs.csv", "issues.csv"],
        [classes[i] for i in range(6)],
    )
    return a.out / "index.html"
