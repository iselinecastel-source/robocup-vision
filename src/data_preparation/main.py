import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import random
import shutil
import hashlib
from collections import defaultdict
import yaml
from common import match_names
from common import options, load, table, report, CLASSES, SPLITS


M0_COUNTS = (12382, 1543, 1539)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def group_images(a, rows):
    parent = {r["image"]: r["video"] for r in rows if r["source"] == "reality"}
    groups = {v: v for v in parent.values()}

    def find(v):
        while groups[v] != v:
            groups[v] = groups[groups[v]]
            v = groups[v]
        return v

    for pair in read_csv(a.out / "pairs.csv"):
        left, right = pair["left"], pair["right"]
        if left in parent and right in parent:
            groups[find(parent[left])] = find(parent[right])
    result = defaultdict(list)
    for row in rows:
        if row["source"] == "reality":
            result[find(row["video"])].append(row)
    return result


def optimize(groups, targets=(0.70, 0.15, 0.15)):
    if len(groups) < 3:
        raise ValueError(
            "Moins de trois groupes indépendants / Fewer than three independent groups"
        )
    rng = random.Random(819)
    vectors = []
    for batch in groups.values():
        v = [len(batch)] + [0] * len(CLASSES)
        for r in batch:
            for label in r["labels"]:
                v[1 + label[0]] += 1
        vectors.append(v)
    totals = list(map(sum, zip(*vectors)))

    def score(plan):
        cost = 0
        for split, target in enumerate(targets):
            items = [v for i, v in enumerate(vectors) if plan[i] == split]
            if not items:
                return float("inf")
            n, *counts = map(sum, zip(*items))
            cost += ((n / totals[0] - target) / target) ** 2
            cost += sum(
                (c / n - t / totals[0]) ** 2 for c, t in zip(counts, totals[1:])
            )
        return cost

    plan = [0, 1, 2] + rng.choices(range(3), weights=targets, k=len(groups) - 3)
    best = score(plan)
    for _ in range(3000):
        trial = plan.copy()
        i, j = rng.choices(range(len(groups)), k=2)
        if rng.random() < 0.5:
            trial[i], trial[j] = trial[j], trial[i]
        else:
            trial[i] = rng.randrange(3)
        value = score(trial)
        if value < best:
            plan, best = trial, value
    return {
        r["image"]: SPLITS[i] for batch, i in zip(groups.values(), plan) for r in batch
    }


def assign(a, rows):
    groups = group_images(a, rows)
    if a.full and not a.optimize and any("m0_id" in row for row in rows):
        import torso
        manifest = torso.plan()
        if len(rows) != len(manifest) or {r["m0_id"] for r in rows} != set(manifest):
            raise ValueError("M0 selection mismatch after cleaning")
        plan = {r["image"]: manifest[r["m0_id"]] for r in rows}
    elif a.full and not a.optimize:
        # Pour M0, je reprends la répartition validée à la fin du projet.
        ref = read_csv(
            a.root
            / "DATASETS_PREPARES/TORSO_21/NETTOYAGE/repartition_reality_finale.csv"
        )
        plan = {"reality/" + r["image"]: r["split_final"] for r in ref}
        plan = match_names(plan, {r["image"] for r in rows})
        if len(ref) != len(plan) or set(plan) != {
            r["image"] for b in groups.values() for r in b
        }:
            raise ValueError(
                "La sélection ne correspond pas au CSV M0 / M0 split mismatch"
            )
    else:
        plan = optimize(groups) if a.full else optimize(groups, (0.6, 0.2, 0.2))
    for group, batch in groups.items():
        if len({plan[r["image"]] for r in batch}) != 1:
            raise ValueError(f"Fuite entre ensembles / Cross-split group: {group}")
        for r in batch:
            r.update(group=group, target=plan[r["image"]])
    for r in rows:
        if r["source"] == "simulation":
            r.update(group="simulation", target="train")
    if {r["target"] for r in rows} != set(SPLITS):
        raise ValueError("Répartition invalide / Invalid split")
    return len(groups)


def main(a):
    selection = load(a.out / "selection.json")
    audit = load(a.out / "audit.json")
    rows = selection["rows"]
    expected = {}
    for r in audit["rows"]:
        expected.setdefault(r["sha"], r)
    if (
        selection["root"] != str(a.data)
        or audit["root"] != str(a.data)
        or audit["blocked"]
        or rows != list(expected.values())
    ):
        raise ValueError("Relancer le nettoyage / Run cleaning again")
    total_groups = assign(a, rows)
    counts = [0] * 6
    targets = [sum(r["target"] == s for r in rows) for s in SPLITS]
    if a.full and not a.optimize and targets != list(M0_COUNTS):
        raise ValueError(f"Effectifs inattendus / Unexpected counts: {targets}")
    key = hashlib.sha256(repr(rows).encode()).hexdigest()[:12]
    dest = a.out / ("yolo_" + key)
    reuse = dest.is_dir()
    import tempfile

    with tempfile.TemporaryDirectory(dir=a.out) as temp:
        export = Path(temp) / "yolo"
        for split in SPLITS:
            for kind in ("images", "labels"):
                (export / split / kind).mkdir(parents=True)
        for i, r in enumerate(rows):
            path = a.data / r["image"]
            name = f"{i:06d}_{path.stem}"
            folder = export / r["target"]
            if reuse:
                folder = dest / r["target"]
            image = folder / "images" / (name + path.suffix)
            if not reuse:
                shutil.copyfile(path, image)
            if hashlib.sha256(image.read_bytes()).hexdigest() != r["sha"]:
                raise ValueError(f"Image modifiée / Changed file: {path}")
            lines = []
            for c, *coords in r["labels"]:
                if (
                    c not in range(6)
                    or len(coords) != 4
                    or not all(0 <= v <= 1 for v in coords)
                    or min(coords[2:]) <= 0
                ):
                    raise ValueError(path)
                lines.append(str(c) + " " + " ".join(f"{v:.8f}" for v in coords))
                counts[c] += 1
            label = folder / "labels" / (name + ".txt")
            if reuse:
                if label.read_text(encoding="utf8") != "\n".join(lines):
                    raise ValueError(label)
            else:
                label.write_text("\n".join(lines), encoding="utf8")
            r["export"] = image.relative_to(dest if reuse else export).as_posix()
        config = {s: f"{s}/images" for s in SPLITS}
        config.update(nc=6, names=CLASSES)
        (export / "dataset.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf8"
        )
        if not reuse:
            export.rename(dest)
        elif (
            yaml.safe_load((dest / "dataset.yaml").read_text(encoding="utf8")) != config
        ):
            raise ValueError(dest / "dataset.yaml")
    fields = "image video group target export"
    table(a.out / "split.csv", fields, ([r[k] for k in fields.split()] for r in rows))
    report(
        a,
        {
            "Groupes réels|Real image groups": total_groups,
            "Train|Train": targets[0],
            "Validation|Validation": targets[1],
            "Test|Test": targets[2],
            "Objets|Objects": sum(counts),
        },
        "Aucune séquence réelle partagée entre les ensembles.|No real sequence crosses splits.",
        ["split.csv", dest.name + "/dataset.yaml"],
        counts,
    )


if __name__ == "__main__":
    main(options(3))
