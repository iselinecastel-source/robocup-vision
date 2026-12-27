import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import options, load, save, report, table


def main(a):
    audit = load(a.out / "audit.json")
    if audit["root"] != str(a.data) or audit["blocked"]:
        raise ValueError(
            "Relancer le contrôle et vérifier issues.csv / Check audit and issues.csv"
        )
    unique = {}
    removed = []
    for row in audit["rows"]:
        first = unique.setdefault(row["sha"], row)
        if first is row:
            continue
        # Même image, annotations différentes : je préfère vérifier avant de choisir.
        if (
            sorted(first["labels"]) != sorted(row["labels"])
            or first["source"] != row["source"]
        ):
            raise ValueError(
                f"Conflicting duplicate: {row['image']} / {first['image']}"
            )
        removed.append([row["image"], first["image"]])
    selected = list(unique.values())
    table(a.out / "excluded.csv", "excluded retained", removed)
    table(
        a.out / "selection.csv",
        "image objects",
        ([r["image"], len(r["labels"])] for r in selected),
    )
    save(a.out / "selection.json", dict(rows=selected, root=audit["root"]))
    counts = audit["counts"]
    report(
        a,
        {
            "Images retenues|Selected images": len(selected),
            "Copies écartées|Excluded copies": len(removed),
            "Boîtes recadrées|Clipped boxes": counts.get("clipped", 0),
            "Annotations invalides ignorées|Invalid labels skipped": counts.get(
                "invalid", 0
            ),
            "Objets hors classes|Out-of-scope objects": counts.get("excluded", 0),
        },
        "Les originaux restent intacts. Seules les copies exactes sont écartées de la sélection.|Original files are unchanged. Only exact copies are left out.",
        ["selection.csv", "excluded.csv", "issues.csv"],
    )


if __name__ == "__main__":
    main(options(2))
