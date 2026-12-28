import argparse
import csv
import json
import os
from pathlib import Path
from html import escape

ROOT = Path(__file__).resolve().parents[1]
CLASSES = [
    "ball",
    "robot",
    "goalpost",
    "L-Intersection",
    "T-Intersection",
    "X-Intersection",
]
SPLITS = ["train", "val", "test"]


def options(stage, argv=None, image_folder=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.getenv("SYS819_ROOT", ".")),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lang", choices=["fr", "en"], default="fr")
    parser.add_argument("--threshold", type=int, choices=range(65), default=6)
    parser.add_argument("--optimize", action="store_true")
    args = parser.parse_args(argv)
    args.root = args.root.resolve() if args.full else ROOT / "sample_data"
    args.data = args.root / "DATASETS/TORSO_21/data" if args.full else (image_folder or args.root)
    if args.full and not args.data.is_dir():
        args.data = args.root / "data" if (args.root / "data").is_dir() else args.root
        if not (args.data / "reality/train/images").is_dir():
            parser.error("Expected data/reality/train/images")
    if not args.data.is_dir():
        parser.error(f"Source introuvable / Missing source: {args.data}")
    output_root = args.root.parent if args.data == args.root else args.root
    default = output_root / "SYS819_exports" if args.full else ROOT / "results/demo"
    args.out = (args.out or default).resolve()
    if args.out.is_relative_to(args.data.resolve()):
        parser.error(
            "Choisir une sortie hors des données / Output must be outside the input"
        )
    args.stage = stage
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields.split())
        writer.writerows(rows)


def report(a, metrics, notes, files, counts=None):
    def t(pair):
        return escape(pair.split("|")[int(a.lang == "en")])

    titles = [
        "Contrôle des données|Data quality",
        "Nettoyage|Cleaning",
        "Préparation YOLO|YOLO preparation",
    ]
    title = t(titles[a.stage - 1])
    nav = "".join(
        f'<a href="{i}.html">0{i} · {t(s)}</a>'
        for i, s in enumerate(titles, 1)
        if i == a.stage or (a.out / f"{i}.html").exists()
    )
    bars = ""
    if counts:
        bars = "".join(
            f'<p>{name} · {n:,}<meter max="{max(1,max(counts))}" value="{n}"></meter></p>'
            for name, n in zip(CLASSES, counts)
        )
        table(a.out / "classes.csv", "class objects", zip(CLASSES, counts))
        files.append("classes.csv")
        svg = '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="340" viewBox="0 0 760 340"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" font-size="18" fill="#33214c">'
        for i, (label, n) in enumerate(zip(CLASSES, counts)):
            y = 22 + 52 * i
            width = 460 * n / max(1, max(counts))
            svg += f'<text x="18" y="{y+20}">{label}</text><rect x="175" y="{y}" width="{width}" height="26" fill="#8655c5"/><text x="{185+width}" y="{y+20}">{n}</text>'
        (a.out / "classes.svg").write_text(svg + "</g></svg>", encoding="utf8")
        files.append("classes.svg")
    links = "".join(f'<a href="{f}">{f}</a>' for f in files)
    data = "".join(
        f"<tr><td>{t(k)}</td><th>{v:,}</th></tr>" for k, v in metrics.items()
    )
    mode = t("Complet|Full" if a.full else "Échantillon|Sample")
    if getattr(a, "generic", False):
        mode = escape(a.data.name)
    page = f"""<!doctype html><html lang="{a.lang}"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width"><title>{title}</title>
    <style>body{{font:16px/1.55 system-ui;background:#f2f6fa;color:#33214c;margin:5% auto;padding:0 4%;max-width:820px}}
    main{{background:white;padding:5%;border-top:5px solid #8655c5}}a{{display:inline-block;margin:6px 18px 6px 0;color:#7038ac}}
    table,meter{{width:100%}}meter{{display:block;accent-color:#8655c5}}th,td{{padding:9px;border-bottom:1px solid #dae4ef}}th{{text-align:right}}
    small{{letter-spacing:2px}}h1{{line-height:1.1}}@media print{{nav,footer{{display:none}}}}body{{background:linear-gradient(125deg,#f1ebff,#fff4fa);color:#33214c}}main{{border:1px solid #e6daf7;border-radius:18px;background:linear-gradient(110deg,#8451d1,#d94b97) top/100% 6px no-repeat,white}}h1,h2{{color:#52227c}}small{{color:#922064}}a{{color:#702a96}}nav a,footer a{{background:#efe8ff;border-radius:8px;padding:6px 10px;text-decoration:none}}a:hover{{text-decoration:underline}}table{{border-collapse:collapse}}tr:nth-child(even){{background:#faf6ff}}th{{color:#592890;background:#f1eaff}}tr:nth-child(even) th{{color:#90235e;background:#fce8f4}}td,th{{border-color:#eee5f7}}meter{{accent-color:#8650cd}}meter::-webkit-meter-bar{{background:#f3eafc;border:none}}meter::-webkit-meter-optimum-value{{background:linear-gradient(90deg,#8661d8,#d450a0)}}svg{{max-width:100%;height:auto}}@media print{{body{{background:white}}main{{border:0}}}}</style>
    <nav>{nav}</nav><main><small>SYS819 / NAOVA · {'Images' if getattr(a,'generic',False) else 'TORSO-21'} · {mode}</small>
    <h1>0{a.stage} — {title}</h1><table>{data}</table>{bars}
    <p>{t(notes)}</p><footer>{links}</footer></main></html>"""
    path = a.out / f"{a.stage}.html"
    path.write_text(page, encoding="utf8")
    (a.out / "index.html").write_text(page, encoding="utf8")
    print(title, path)


def match_names(mapping, names):
    # Drive remplace les deux-points des heures par des espaces sous Windows.
    result = {}
    for original, value in mapping.items():
        local = original.replace(":", " ")
        key = local if original not in names and local in names else original
        if key in result:
            raise ValueError(f"Nom ambigu / Ambiguous name: {key}")
        result[key] = value
    return result
