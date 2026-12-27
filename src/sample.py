"""Build a small deterministic fixture. No external images or network access."""
from pathlib import Path
from random import Random
import shutil
import yaml
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parents[1] / "sample_data/reality/train"


def generate():
    labels = BASE / "annotations.yaml"
    if labels.exists():
        return
    folder = BASE / "images"
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Expected an empty demo directory")
    frames = {}
    for i in range(30):
        sequence, frame = divmod(i, 3)
        name = f"{1000 + sequence}-img{frame:05}.png"
        rng = Random(i)
        image = Image.new("RGB", (320, 240), "#215a46")
        draw = ImageDraw.Draw(image)
        for x in range(0, 320, 32):
            for y in range(0, 240, 30):
                draw.rectangle((x, y, x+31, y+29), (32, rng.randrange(80, 145), 79))
        x = rng.randint(55, 205)
        draw.rectangle((x, 47, x+32, 81), "#eeeeff")
        draw.rectangle((x+4, 56, x+28, 64), "#273455")
        draw.rectangle((x, 82, x+32, 121), "#ed4977")
        for dx in (0, 22):
            draw.rectangle((x+dx, 122, x+dx+10, 150), "white")
        bx = rng.randint(42, 285)
        draw.ellipse((bx, 177, bx+22, 199), "white", outline="black")
        draw.ellipse((bx+7, 184, bx+14, 191), "#253345")
        objects = [("robot", [[x, 47], [x+32, 150]]),
                   ("ball", [[bx, 177], [bx+22, 199]])]
        if i < 25:
            kind = ["goalpost", "L-Intersection", "T-Intersection", "X-Intersection"][i % 4]
            if kind == "goalpost":
                draw.rectangle((14, 23, 24, 132), "white")
                points = [[14, 23], [24, 132]]
            else:
                draw.line((265 if i % 4 == 1 else 242, 98, 288, 98), "white", 3)
                draw.line((265, 75 if i % 4 == 3 else 98, 265, 121), "white", 3)
                points = [[265, 98]]
            objects.append((kind, points))
        image.save(folder / name)
        frames[name] = {"annotations": [
            {"type": kind, "vector": points, "in_image": True}
            for kind, points in objects
        ]}
    first = next(iter(frames))
    copy = "9999-copy.png"
    shutil.copyfile(folder / first, folder / copy)
    frames[copy] = frames[first]
    labels.write_text(yaml.safe_dump({"images": frames}), encoding="utf8")


if __name__ == "__main__":
    generate()
