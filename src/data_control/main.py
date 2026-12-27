import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib
import math
import re
from collections import Counter
import numpy as np
from PIL import Image, ImageOps
import yaml
from common import match_names
from common import CLASSES, options, save, load, table, report


def inspect_box(obj, w, h, simulation):
    name = obj.get("type")
    if name not in CLASSES:
        return "excluded", None
    if obj.get("in_image") is False or (
        not simulation and obj.get("in_image") is not True
    ):
        return "absent", None
    try:
        points = obj["vector"]
        if name.endswith("Intersection"):
            # Je garde la boîte de 5 % utilisée dans le notebook.
            x, y = map(float, points[0][:2])
            box = (x - 0.025 * w, y - 0.025 * h, x + 0.025 * w, y + 0.025 * h)
        else:
            xs, ys = zip(*[(float(p[0]), float(p[1])) for p in points])
            if not all(map(math.isfinite, xs + ys)):
                return "invalid", None
            box = (min(xs), min(ys), max(xs), max(ys))
        if not all(map(math.isfinite, box)):
            return "invalid", None
    except (ValueError, IndexError, KeyError, TypeError):
        return "invalid", None
    x, y, r, b = box
    clipped = (max(0, x), max(0, y), min(w, r), min(h, b))
    x, y, r, b = clipped
    if x >= r or y >= b:
        return "invalid", None
    return ("clipped" if clipped != box else "valid"), [
        CLASSES.index(name),
        (x + r) / (2 * w),
        (y + b) / (2 * h),
        (r - x) / w,
        (b - y) / h,
    ]


def fingerprints(path, cache):
    stat = path.stat()
    key = str(path)
    signature = [stat.st_size, stat.st_mtime_ns]
    if cache.get(key, [])[:2] != signature:
        raw = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1048576), b""):
                raw.update(chunk)
            f.seek(0)
            with Image.open(f) as im:
                gray = (
                    ImageOps.exif_transpose(im)
                    .convert("L")
                    .resize((9, 8), Image.Resampling.LANCZOS)
                )
                p = np.asarray(gray)
                bits = np.packbits(p[:, :-1] > p[:, 1:]).tobytes().hex()
                cache[key] = signature + [raw.hexdigest(), bits, *im.size]
    return cache[key][2:]


def scan_folder(a):
    cache_path = a.out / "hashes.json"
    cache = load(cache_path) if cache_path.exists() else {}
    rows, issues = [], []
    aliases = {
        "train": "train",
        "training": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "test": "test",
    }
    for path in sorted(a.data.rglob("*")):
        if (
            path.suffix.lower()
            not in {".jpeg", ".jpg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
            or not path.is_file()
            or path.is_symlink()
        ):
            continue
        relative = path.relative_to(a.data)
        key = relative.as_posix()
        try:
            sha, dh, w, h = fingerprints(path, cache)
        except (ValueError, OSError, Image.DecompressionBombError):
            issues.append([key, "unreadable"])
            continue
        split = next(
            (aliases[x.lower()] for x in relative.parts[:-1] if x.lower() in aliases),
            "unknown",
        )
        match = re.match(r"^(.+?)[_-](?:frame|img|image)?[_-]?\d+$", path.stem, re.I)
        video = match[1] if match else ""
        rows.append(
            dict(
                image=key,
                source="images",
                split=split,
                video=video,
                sha=sha,
                dhash=dh,
                width=w,
                height=h,
                labels=[],
            )
        )
        if len(rows) % 500 == 0:
            save(cache_path, cache)
    save(cache_path, cache)
    return rows, issues


def scan(a):
    cache_path = a.out / "hashes.json"
    cache = load(cache_path) if cache_path.exists() else {}
    rows = []
    issues = []
    folders = [("reality", "train")]
    if a.full:
        folders.extend([("reality", "test"), ("simulation", "train")])
    public = a.full and not a.optimize and (a.data / "simulation/train/annotations.yaml").is_file()
    if public:
        import torso
        manifest = torso.plan()
        used = set()
    for source, split in folders:
        folder = a.data / source / split
        sim = source == "simulation"
        ann = (
            a.root / "CONTROLES/TORSO_21_SIMULATION/annotations_selection_5000.yaml"
            if sim
            else folder / "annotations.yaml"
        )
        if public:
            frames = torso.selected(folder, f"{source}/{split}", manifest)
        else:
            frames = yaml.load(
                ann.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)
            )["images"]
        names = {
            p.name
            for p in (folder / "images").iterdir()
            if p.suffix.lower()
            in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        }
        if public:
            # Keep the original file spelling for disk access.
            chosen = {}
            for original, frame in frames.items():
                ident = torso.key(f"{source}/{split}/images/{original}")
                variants = {original, original.replace(":", " "), original.replace(":", "_")}
                candidates = variants.intersection(names)
                if len(candidates) != 1 or ident not in manifest or ident in used:
                    raise ValueError(f"Missing or ambiguous TORSO-21 frame: {original}")
                actual = candidates.pop()
                if actual in chosen:
                    raise ValueError(f"Repeated image: {actual}")
                chosen[actual] = (frame, ident)
                used.add(ident)
            names = set(chosen)
            frames = {name: pair[0] for name, pair in chosen.items()}
        print(source, split, len(names), flush=True)
        frames = match_names(frames, names)
        for extra in frames.keys() - names:
            issues.append([f"{source}/{split}/{extra}", "missing_image"])
        for name in sorted(names):
            path = folder / "images" / name
            key = path.relative_to(a.data).as_posix()
            try:
                sha, dh, w, h = fingerprints(path, cache)
            except (OSError, ValueError):
                issues.append([key, "unreadable"])
                continue
            video = re.match(r"^(\d+)-", name)
            labels = []
            if name not in frames:
                issues.append([key, "missing_annotations"])
            for obj in (frames.get(name) or {}).get("annotations", []):
                status, box = inspect_box(obj, w, h, sim)
                if status != "valid":
                    issues.append([key, status])
                if box:
                    labels.append(box)
            rows.append(
                dict(
                    image=key,
                    source=source,
                    split=split,
                    video=video[1] if video and not sim else key,
                    sha=sha,
                    dhash=dh,
                    width=w,
                    height=h,
                    labels=labels,
                )
            )
            if public:
                rows[-1]["m0_id"] = chosen[name][1]
            if len(rows) % 500 == 0:
                save(cache_path, cache)
                print(len(rows), flush=True)
    if public and used != set(manifest):
        raise ValueError(f"Incomplete TORSO-21 selection: {len(used)}/{len(manifest)}")
    save(cache_path, cache)
    return rows, issues


def compare(rows, threshold):
    # Les deux bases ont été contrôlées séparément.
    lookup = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    for source in sorted({r["source"] for r in rows}):
        batch = [r for r in rows if r["source"] == source]
        hashes = np.array([int(r["dhash"], 16) for r in batch], dtype=np.uint64)
        for i, r in enumerate(batch):
            xor = (hashes[:i] ^ hashes[i]).view(np.uint8).reshape(-1, 8)
            distances = lookup[xor].sum(axis=1)
            for j in np.flatnonzero(distances <= threshold):
                yield [
                    batch[j]["image"],
                    r["image"],
                    int(distances[j]),
                    int(
                        "unknown" not in (batch[j]["split"], r["split"])
                        and batch[j]["split"] != r["split"]
                    ),
                ]


def main(a):
    generic = getattr(a, "generic", False)
    rows, issues = scan_folder(a) if generic else scan(a)
    if not rows:
        raise ValueError("Aucune image lisible / No readable images")
    pair_counts = Counter()

    def stream():
        for pair in compare(rows, a.threshold):
            pair_counts["pairs"] += 1
            pair_counts["cross"] += pair[3]
            yield pair

    seen = {}
    duplicates = []
    for r in rows:
        first = seen.setdefault(r["sha"], r["image"])
        if first != r["image"]:
            duplicates.append([first, r["image"]])
    counts = Counter(reason for _, reason in issues)
    blocked = sum(
        counts[k] for k in ("missing_image", "unreadable", "missing_annotations")
    )
    fields = "image source split video sha dhash width height"
    table(
        a.out / "inventory.csv", fields, ([r[k] for k in fields.split()] for r in rows)
    )
    table(a.out / "issues.csv", "image reason", issues)
    table(a.out / "duplicates.csv", "original copy", duplicates)
    table(a.out / "pairs.csv", "left right distance across_splits", stream())
    save(
        a.out / "audit.json",
        dict(
            root=str(a.data),
            rows=rows,
            blocked=blocked,
            threshold=a.threshold,
            counts=counts,
        ),
    )
    videos = {}
    for r in rows:
        if r["video"] and r["video"] != r["image"] and r["split"] != "unknown":
            videos.setdefault(r["video"], set()).add(r["split"])
    shared = [
        (v, ",".join(sorted(parts))) for v, parts in videos.items() if len(parts) > 1
    ]
    table(a.out / "shared_sequences.csv", "sequence splits", shared)
    sizes = Counter((r["width"], r["height"]) for r in rows)
    table(
        a.out / "dimensions.csv",
        "width height images",
        ((w, h, n) for (w, h), n in sizes.most_common()),
    )
    report(
        a,
        {
            "Images lisibles|Readable images": len(rows),
            "Copies exactes|Exact copies": len(duplicates),
            "Seuil dHash|dHash threshold": a.threshold,
            "Paires proches|Similar pairs": pair_counts["pairs"],
            "Paires entre ensembles|Cross-split pairs": pair_counts["cross"],
            "Formats de dimensions|Image sizes": len(sizes),
            "Séquences possibles entre ensembles|Potential shared sequences": len(
                shared
            ),
            "Images illisibles|Unreadable images": counts["unreadable"],
            "Images sans ensemble identifié|Unknown split": sum(
                r["split"] == "unknown" for r in rows
            ),
            **(
                {}
                if generic
                else {
                    "Boîtes à recadrer|Boxes to clip": counts["clipped"],
                    "Annotations invalides|Invalid annotations": counts["invalid"],
                }
            ),
            "Erreurs bloquantes|Blocking errors": blocked,
        },
        (
            "Annotations non examinées. Les séquences sont estimées par nom de fichier. Vérifier les paires proches avant tout tri.|Labels not checked. Sequences inferred from filenames. Review similar pairs."
            if generic
            else "Vérifier les erreurs avant de poursuivre. Regrouper les images proches sans les supprimer.|Check errors before continuing. Keep similar images together."
        ),
        [
            "inventory.csv",
            "duplicates.csv",
            "pairs.csv",
            "issues.csv",
            "dimensions.csv",
            "shared_sequences.csv",
        ],
    )


if __name__ == "__main__":
    main(options(1))
