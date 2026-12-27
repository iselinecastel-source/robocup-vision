"""Use the published M0 split with original Bit-Bots data or ZIP archives."""
from collections import Counter
import hashlib
from pathlib import Path
import shutil
import zipfile

PARTS = ("reality/train", "reality/test", "simulation/train")


def key(path):
    # Drive and Windows can replace timestamp colons with spaces when extracting archives.
    return hashlib.sha256(path.replace(":", " ").encode()).hexdigest()[:24]


def plan():
    rows = (Path(__file__).with_name("m0_split.tsv")).read_text().splitlines()
    result = dict(line.split() for line in rows)
    if len(rows) != len(result) or Counter(result.values()) != {
        "train": 12382, "val": 1543, "test": 1539
    }:
        raise ValueError("Invalid M0 split manifest")
    return result


def selected(folder, part, manifest):
    import yaml
    if part.startswith("reality/"):
        # Real annotations reuse YAML anchors across different frames.
        return yaml.load((folder / "annotations.yaml").read_bytes(),
                         Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["images"]
    # TORSO-21 stores one image per top-level entry under "images".
    # Parse small batches to avoid building the entire simulation tree in RAM.
    chosen = {}
    batch = []
    def flush():
        if not batch:
            return
        frames = yaml.load("images:\n" + "".join(batch),
                           Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["images"]
        for name, frame in frames.items():
            if key(f"{part}/images/{name}") in manifest:
                chosen[name] = frame
        batch.clear()

    with (folder / "annotations.yaml").open(encoding="utf-8-sig") as stream:
        if next(stream).strip() != "images:":
            raise ValueError(f"Expected TORSO-21 annotations in {folder}")
        for line in stream:
            if line.strip() and not line.startswith(" "):
                break
            if line.startswith("  ") and not line.startswith("   ") and len(batch) > 4000:
                flush()
            batch.append(line)
    flush()
    return chosen


def unpack(archives, dest):
    """Read only the three YAML files and the selected PNG/JPEG files."""
    manifest = plan()
    entries = {}
    for source in ("reality", "simulation"):
        archive = Path(archives) / (source + ".zip")
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                name = info.filename
                if not any(name == part + "/annotations.yaml" or
                           (name.startswith(part + "/images/") and key(name) in manifest)
                           for part in PARTS if part.startswith(source + "/")):
                    continue
                if name in entries or ".." in name or "\\" in name or name.count("/") > 3:
                    raise ValueError(name)
                entries[name] = archive, info.file_size
    if len(entries) != len(manifest) + 3 or not all(
        part + "/annotations.yaml" in entries for part in PARTS
    ):
        raise ValueError(f"Unexpected TORSO-21 archive contents: {len(entries)} entries")
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    needed = sum(size for _, size in entries.values())
    if shutil.disk_usage(dest.parent).free < needed:
        raise OSError(f"Extraction requires {needed} bytes")
    dest.mkdir()
    for archive in sorted({item[0] for item in entries.values()}):
        with zipfile.ZipFile(archive) as z:
            for name, (src, _) in entries.items():
                if archive != src:
                    continue
                target = dest / name.replace(":", " ")
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as stream, target.open("xb") as out:
                    shutil.copyfileobj(stream, out, 1024 * 1024)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    unpack(args.archives, args.destination)
