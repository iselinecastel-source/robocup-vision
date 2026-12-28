from pathlib import Path
import csv
from html import escape
from statistics import mean

METRICS = ["precision", "rappel", "mAP50", "mAP50_95"]
MODELS = ["M0 YOLO26", "YOEO Bit-Bots"]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(folder, lang="fr", comparison=False, mini=False, historical=True, sample_size=None):
    en = lang == "en"
    names = (
        ["Precision", "Recall", "mAP50", "mAP50–95"]
        if en
        else ["Précision", "Rappel", "mAP50", "mAP50–95"]
    )
    if comparison:
        summary, detail = "comparaison_globale.csv", "comparaison_par_classe.csv"
        title = "06 — M0 / YOEO"
        note = (
            "1,015 manually annotated images · 3,102 objects. Macro averages over three classes. COCO AP uses predictions from 0.001. Precision and recall use 0.25."
            if en
            else "1 015 images annotées à la main · 3 102 objets. Moyenne des trois classes. AP COCO sur les prédictions dès 0,001. Précision et rappel à 0,25."
        )
    else:
        summary, detail = "resultats_test.csv", "resultats_par_classe.csv"
        title = "05 — " + ("Mini YOLO26s" if mini else "M0 · TORSO-21")
        note = (
            (
                "Test of the demo model, fine-tuned on TORSO-21 from COCO-pretrained YOLO26s weights."
                if en
                else "Test du mini-modèle entraîné sur TORSO-21 à partir des poids YOLO26s préentraînés sur COCO."
            )
            if mini
            else (
                "1,539 test images · 6 classes"
                if en
                else "1 539 images de test · 6 classes"
            )
        )
    if sample_size is not None:
        title = f"M0 · {sample_size} images"
        note = (
            f"CPU evaluation of the trained M0 model on {sample_size} held-out TORSO-21 images. "
            "Scores describe this sample."
            if en
            else f"M0 déjà entraîné · Évaluation sur CPU sur {sample_size} images réservées au test de TORSO-21. "
            "Les scores portent sur cet échantillon."
        )

    overall = read(folder / summary)
    rows = read(folder / detail)
    if comparison:
        for model in MODELS:
            data = [r for r in rows if r["modele"] == model]
            if len(data) != 3 or {
                r["classe"]: int(r["objets_annotes"]) for r in data
            } != {"ball": 459, "robot": 1930, "goalpost": 713}:
                raise ValueError(model)
            summary_row = next(r for r in overall if r["modele"] == model)
            for m in METRICS:
                if abs(mean(float(r[m]) for r in data) - float(summary_row[m])) > 1e-6:
                    raise ValueError(m)
        overall.sort(key=lambda r: MODELS.index(r["modele"]))
        differences = []
        for label in ("ball", "robot", "goalpost"):
            pair = {r["modele"]: r for r in rows if r["classe"] == label}
            for metric in METRICS:
                left, right = [100 * float(pair[m][metric]) for m in MODELS]
                differences.append(dict(classe=label, metrique=metric, M0_pct=left,
                                        YOEO_pct=right, ecart_points=left-right))
        save(folder / "ecarts_par_classe.csv", differences)
    source = (
        ("Saved results" if en else "Résultats enregistrés")
        if historical
        else ("New evaluation" if en else "Nouvelle évaluation")
    )
    header = (
        "<tr><th>"
        + ("Model" if en else "Modèle")
        + "</th>"
        + "".join(f"<th>{n}</th>" for n in names)
        + "</tr>"
    )

    def line(r):
        label = " · ".join(filter(None, [r.get("classe"), r.get("modele")]))
        return (
            "<tr><td>"
            + escape(label)
            + "</td>"
            + "".join(f"<td>{float(r[m]):.2%}</td>" for m in METRICS)
            + "</tr>"
        )

    delta = ""
    if comparison:
        delta = (
            "<tr><th>M0 − YOEO (pts)</th>"
            + "".join(
                f"<th>{100*(float(overall[0][m])-float(overall[1][m])):+.2f}</th>"
                for m in METRICS
            )
            + "</tr>"
        )
    page = f"""<!doctype html><html lang="{lang}"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{title}</title>
    <style>body{{font:16px/1.55 system-ui;background:#f2f6fa;color:#33214c;margin:5% auto;max-width:930px}}main{{background:white;padding:5%;border-top:5px solid #8655c5;overflow:auto}}table{{width:100%;border-collapse:collapse}}td,th{{padding:10px;border-bottom:1px solid #dae4ef;text-align:right}}tr>:first-child{{text-align:left}}th{{background:#eaf5f4}}a{{color:#7038ac}}img{{max-width:100%}}body{{background:linear-gradient(125deg,#f1ebff,#fff4fa);color:#33214c}}main{{border:1px solid #e6daf7;border-radius:18px;background:linear-gradient(110deg,#8451d1,#d94b97) top/100% 6px no-repeat,white}}h1,h2{{color:#52227c}}small{{color:#922064}}a{{color:#702a96}}nav a,footer a{{background:#efe8ff;border-radius:8px;padding:6px 10px;text-decoration:none}}a:hover{{text-decoration:underline}}table{{border-collapse:collapse}}tr:nth-child(even){{background:#faf6ff}}th{{color:#592890;background:#f1eaff}}tr:nth-child(even) th{{color:#90235e;background:#fce8f4}}td,th{{border-color:#eee5f7}}meter{{accent-color:#8650cd}}meter::-webkit-meter-bar{{background:#f3eafc;border:none}}meter::-webkit-meter-optimum-value{{background:linear-gradient(90deg,#8661d8,#d450a0)}}svg{{max-width:100%;height:auto}}@media print{{body{{background:white}}main{{border:0}}}}</style>
    <main>SYS819 / NAOVA · {source}<h1>{title}</h1><p>{note}</p>
    <table>{header}{''.join(map(line,overall))}{delta}</table>
    <h2>{'Per class' if en else 'Par classe'}</h2><table>{header}{''.join(map(line,rows))}</table>
    <p><a href="{summary}">CSV · Total</a> &nbsp; <a href="{detail}">CSV · {'Classes' if en else 'Par classe'}</a></p>"""
    if comparison:
        parts = [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 375" width="780" height="375"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" font-size="17" fill="#33214c">'
        ]
        for j, (model, color) in enumerate(zip(MODELS, ["#7038ac", "#bb2879"])):
            parts.append(
                f'<text x="{165+j*230}" y="27" font-weight="bold" fill="{color}">{model}</text>'
            )
            for i, metric in enumerate(METRICS):
                value = float(overall[j][metric])
                y = 51 + 80 * i + 26 * j
                if j == 0:
                    parts.append(f'<text x="10" y="{y+25}">{names[i]}</text>')
                parts.append(
                    f'<rect x="165" y="{y}" width="{500*value}" height="20" fill="{color}"/><text x="{175+500*value}" y="{y+16}">{value:.2%}</text>'
                )
        chart = "".join(parts) + "</g></svg>"
        (folder / "comparison.svg").write_text(chart, encoding="utf8")
        page = page.replace(
            "<h2>", chart + '<p><a href="comparison.svg">SVG</a></p><h2>'
        )
    if sample_size is not None:
        label = "Test image list" if en else "Liste des images de test"
        page += f'<p><a href="images_test.txt">{label}</a></p>'
    for image in ["confusion_matrix_normalized.png", "val_batch0_pred.jpg"]:
        if (folder / image).exists():
            page += f'<img src="{image}" alt="{image}">'
    dest = folder / ("06_comparison.html" if comparison else "05_evaluation.html")
    dest.write_text(page + "</main></html>", encoding="utf8")
    return dest


def evaluate(weights, dataset, out, lang, mini=False, sample_size=None):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    result = model.val(
        data=str(dataset),
        split="test",
        device="cpu" if mini or sample_size is not None else 0,
        batch=2 if mini else 8,
        imgsz=320 if mini else 640,
        workers=0,
        plots=True,
        project=str(out.parent),
        name=out.name,
        exist_ok=True,
    )
    table = [
        dict(
            classe=model.names[int(c)],
            **dict(zip(METRICS, map(float, result.box.class_result(i)))),
        )
        for i, c in enumerate(result.box.ap_class_index)
    ]
    save(out / "resultats_par_classe.csv", table)
    save(
        out / "resultats_test.csv",
        [
            dict(
                modele="Mini" if mini else "M0",
                **dict(zip(METRICS, map(float, result.box.mean_results()))),
            )
        ],
    )
    return report(out, lang, mini=mini, historical=False, sample_size=sample_size)
