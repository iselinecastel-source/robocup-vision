"""Run object detection on a folder and write a local HTML gallery."""
from html import escape
from pathlib import Path
import tempfile

from PIL import Image, ImageOps

from common import CLASSES, ROOT

MODEL_RELEASE = "https://github.com/iselinecastel-source/robocup-vision/releases/tag/m0-v1"
DEFAULT_WEIGHTS = ROOT / "models/M0.pt"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def predict_folder(folder, weights, lang="fr", audit_report=None):
    from ultralytics import YOLO

    folder = folder.resolve()
    destination = ROOT / "results/m0_detections"
    if not folder.is_dir():
        raise ValueError(f"Dossier introuvable / Folder not found: {folder}")
    if destination.is_relative_to(folder):
        raise ValueError("Choisis un dossier d’images en dehors des résultats.")
    if not weights.is_file():
        raise ValueError("Sélectionne le fichier des poids M0 (.pt).")
    images = sorted(
        path for path in folder.rglob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file() and not path.is_symlink()
    )
    if not images:
        raise ValueError("Aucune image compatible dans ce dossier / No supported images found.")

    model = YOLO(str(weights))
    if list(model.names.values()) != CLASSES:
        raise ValueError("Le fichier choisi doit utiliser les six classes de M0.")

    destination.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run-", dir=destination))
    cards = []
    skipped = []
    fr = lang == "fr"
    for idx, path in enumerate(images, start=1):
        name = escape(path.relative_to(folder).as_posix())
        try:
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            skipped.append(name)
            continue

        prediction, = model.predict(image, conf=0.25, imgsz=640, device="cpu", verbose=False)
        filename = f"image-{idx:05d}.jpg"
        prediction.save(filename=str(out / filename))
        count = len(prediction.boxes)
        summary = f"{count} détection(s)" if fr else f"{count} detection(s)"
        cards.append(
            f'<figure><a href="{filename}"><img src="{filename}" loading="lazy" alt="{name}"></a>'
            f'<figcaption>{name} · {summary}</figcaption></figure>'
        )

    if not cards:
        raise ValueError("Aucune image lisible dans ce dossier / No readable images found.")

    title = "Détections avec M0"
    if not fr:
        title = "M0 detections"
    subtitle = (
        f"{len(cards)} image(s) · Seuil de confiance de 0,25"
        if fr else f"{len(cards)} image(s) · Confidence threshold 0.25"
    )
    link = ""
    if audit_report:
        label = "Rapports de contrôle et de nettoyage" if fr else "Audit and cleaning reports"
        link = f'<p><a href="{escape(audit_report.as_uri(), quote=True)}">{label}</a></p>'
    warnings = ""
    if skipped:
        label = "Images illisibles" if fr else "Unreadable images"
        warnings = f"<details><summary>{label} ({len(skipped)})</summary><ul>"
        warnings += "".join(f"<li>{name}</li>" for name in skipped) + "</ul></details>"
    gallery = out / "index.html"
    gallery.write_text(f"""<!doctype html>
<html lang="{lang}">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{margin: 0; background: #f7f3fa; color: #33214c; font: 16px/1.5 system-ui;}}
main {{max-width: 1180px; margin: auto; padding: 2rem;}}
h1 {{margin-bottom: .3rem;}} a {{color: #702a96;}}
section {{display: grid; grid-template-columns: repeat(auto-fit,minmax(min(100%,320px),1fr)); gap: 1rem;}}
figure {{margin: 0; background: white; border-radius: .75rem; overflow: hidden;}}
img {{width: 100%; aspect-ratio: 4 / 3; object-fit: contain; display:block; background: #201830;}}
figcaption {{padding: .6rem .8rem; overflow-wrap: anywhere;}}
</style>
<main><h1>{title}</h1><p>{subtitle}</p>{link}{warnings}<section>{''.join(cards)}</section></main>
</html>
""", encoding="utf-8")
    return gallery
