"""Build the static M0 viewer assets from the 30 held-out TORSO-21 images."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_control.main import inspect_box
from m0_test_sample import M0_SHA256, held_out_images


def build(weights):
    if hashlib.sha256(weights.read_bytes()).hexdigest() != M0_SHA256:
        raise ValueError("Use the M0.pt file from the m0-v1 release.")

    torch.set_num_threads(3)
    model = YOLO(str(weights))
    destination = ROOT / "docs/demo"
    (destination / "images").mkdir(parents=True, exist_ok=True)
    records = []
    preview_saved = False
    for index, (name, (path, frame)) in enumerate(sorted(held_out_images().items()), 1):
        with Image.open(path) as source:
            image = source.convert("RGB")
        predicted, = model.predict(image, conf=0.25, imgsz=640, device="cpu", verbose=False)
        annotations = []
        for annotation in frame.get("annotations", []):
            _, box = inspect_box(annotation, *image.size, simulation=False)
            if box:
                cls, x, y, w, h = box
                annotations.append([cls, x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        boxes = [
            [int(cls), *map(float, xyxy), round(float(score), 3)]
            for cls, xyxy, score in zip(
                predicted.boxes.cls.tolist(),
                predicted.boxes.xyxyn.tolist(),
                predicted.boxes.conf.tolist(),
            )
        ]
        if not preview_saved and len({box[0] for box in boxes}) >= 4:
            preview = Image.fromarray(predicted.plot(line_width=2)[..., ::-1])
            preview.thumbnail((820, 560))
            preview.save(destination / "preview.webp", quality=86)
            preview_saved = True
        image.thumbnail((1000, 750))
        filename = f"images/{index:02}.webp"
        image.save(destination / filename, quality=85)
        records.append(dict(name=name, image=filename, predictions=boxes, references=annotations))

    if not preview_saved:
        raise RuntimeError("No suitable preview image found.")
    (destination / "data.json").write_text(json.dumps(records, separators=(",", ":")), encoding="utf-8")
    print(f"{len(records)} images exported.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    build(parser.parse_args().weights)
