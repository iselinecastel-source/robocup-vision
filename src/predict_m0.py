"""Run M0 on a local image and save annotated predictions and scores."""
import argparse
import csv
from pathlib import Path


def predict(image, weights, output, confidence):
    from ultralytics import YOLO

    if not image.is_file():
        raise FileNotFoundError(image)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1.")
    result, = YOLO(str(weights)).predict(
        str(image), imgsz=640, conf=confidence, device="cpu", verbose=False
    )
    output.mkdir(parents=True, exist_ok=True)
    annotated = output / "detections.jpg"
    result.save(filename=str(annotated))
    with (output / "detections.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", "confidence", "left", "top", "right", "bottom"])
        for left, top, right, bottom, score, label in result.boxes.data.tolist():
            writer.writerow([result.names[int(label)], score, left, top, right, bottom])
    return annotated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=Path("results/m0_inference"))
    args = parser.parse_args()
    print(predict(args.image, args.weights, args.out, args.confidence))
