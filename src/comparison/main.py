import numpy as np
from pathlib import Path
from collections import defaultdict
from PIL import Image
import zipfile
from evaluation.main import save, read, report, METRICS, MODELS

NOMS = ["ball", "robot", "goalpost"]
CONF = 0.25



# MÃªme interpolation que dans le test indÃ©pendant du projet.
def iou_boites(box, boxes):
    if len(boxes) == 0:
        return np.empty(0)

    xy1 = np.maximum(box[:2], boxes[:, :2])
    xy2 = np.minimum(box[2:4], boxes[:, 2:4])
    wh = np.maximum(0, xy2 - xy1)

    inter = wh[:, 0] * wh[:, 1]
    aire_a = np.prod(np.maximum(0, box[2:4] - box[:2]))
    aire_b = np.prod(np.maximum(0, boxes[:, 2:4] - boxes[:, :2]), axis=1)

    return inter / np.maximum(aire_a + aire_b - inter, 1e-9)


def evaluate_model(nom_modele, predictions, truth, sizes):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    # La précision et le rappel utilisent 0,25. L’AP utilise toute la courbe.
    db = COCO()
    images, annotations, detections = [], [], []
    counts = np.zeros((3,3), dtype=int)
    for i, (key, gt) in enumerate(truth.items(), 1):
        w,h = sizes[key]
        images.append(dict(id=i, width=w, height=h))
        for c,x,y,u,v in gt:
            counts[int(c),0] += 1
            annotations.append(dict(id=len(annotations)+1, image_id=i,
                category_id=int(c)+1, bbox=[x,y,u-x,v-y], area=(u-x)*(v-y), iscrowd=0))
        used = set()
        pred = predictions.get(key, np.empty((0,6)))
        for row in pred[np.argsort(-pred[:,4],kind='stable')]:
            x,y,u,v,score,c = map(float,row)
            c = int(c)
            if score < 0.001:
                break
            detections.append(dict(image_id=i, category_id=c+1, score=score,
                                   bbox=[x,y,u-x,v-y]))
            if score < CONF:
                continue
            counts[c,1] += 1
            overlaps = iou_boites(row[:4],gt[:,1:])
            for j in np.argsort(-overlaps):
                if overlaps[j] < 0.5:
                    break
                if j not in used and gt[j,0] == c:
                    counts[c,2] += 1
                    used.add(j)
                    break
    db.dataset = dict(images=images, annotations=annotations, info={},
                      categories=[dict(id=i+1,name=n) for i,n in enumerate(NOMS)])
    db.createIndex()
    if detections:
        ev = COCOeval(db,db.loadRes(detections),'bbox')
        ev.evaluate()
        ev.accumulate()
        ap = ev.eval['precision'][:,:,:,0,2]
    else:
        ap = np.zeros((10,101,3))
    rows = []
    for i,name in enumerate(NOMS):
        n,total,tp = map(int,counts[i])
        rows.append(dict(modele=nom_modele, classe=name, precision=tp/max(1,total),
                         rappel=tp/max(1,n), mAP50=float(ap[0,:,i].mean()) if n else 0.,
                         mAP50_95=float(ap[:,:,i].mean()) if n else 0.,objets_annotes=n))
    return rows


def compare(root, work, out, lang, weights):
    from ultralytics import YOLO

    archive = (
        root
        / "DATASETS_PREPARES/Dataset_annote_a_la_main/DATASET_FINAL/dataset_1015_annotees_YOLO.zip"
    )
    cached = root / "RESULTATS_TESTS/02_YOEO_BITBOTS/M_YELO_BITBOT/predictions_yoeo.csv"
    if root.name == "vision_inputs":
        archive = root / archive.name
        cached = root / cached.name
    yoeo = defaultdict(list)
    for row in read(cached):
        cls = int(row["classe_id"])
        if cls not in range(3) or row["classe"] != NOMS[cls]:
            raise ValueError(row)
        yoeo[row["image"]].append(
            [float(row[k]) for k in ("x1", "y1", "x2", "y2", "confiance", "classe_id")]
        )
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if item.filename.startswith(("images/", "labels/")) and not item.is_dir():
                z.extract(item, work)
    images = sorted(
        p
        for p in (work / "images").rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    )
    names = {im.name for im in images}
    if (
        len(names) != 1015
        or len(images) != 1015
        or not set(yoeo) <= names
        or sum(map(len, yoeo.values())) != 24589
    ):
        raise ValueError("VÃ©rifier les images et les prÃ©dictions YOEO.")
    model = YOLO(str(weights))
    if [model.names[i] for i in range(3)] != NOMS:
        raise ValueError(model.names)
    truth, preds, sizes = {}, {}, {}
    for i, im in enumerate(images):
        with Image.open(im) as image:
            w, h = image.size
        labels = (work / "labels" / im.relative_to(work / "images")).with_suffix(".txt")
        boxes = []
        for line in labels.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            c, x, y, bw, bh = map(float, line.split())
            if c in (0, 1, 2):
                boxes.append(
                    [
                        c,
                        max(0, (x - bw / 2) * w),
                        max(0, (y - bh / 2) * h),
                        min(w, (x + bw / 2) * w),
                        min(h, (y + bh / 2) * h),
                    ]
                )
        sizes[im.name] = (w,h)
        truth[im.name] = np.array(boxes, dtype=float).reshape(-1, 5)
        pred = model.predict(
            source=str(im),
            imgsz=640,
            conf=0.001,
            iou=0.5,
            classes=[0, 1, 2],
            device=0,
            verbose=False,
        )[0].boxes
        preds[im.name] = pred.data.cpu().numpy().reshape(-1, 6)
        if i % 100 == 0:
            print(i, len(images), flush=True)
    yoeo = {key: np.array(v) for key, v in yoeo.items()}
    detail = []
    summary = []
    for model_name, values in zip(MODELS, [preds, yoeo]):
        rows = evaluate_model(model_name, values, truth, sizes)
        detail.extend(rows)
        summary.append(
            dict(
                modele=model_name,
                **{m: float(np.mean([r[m] for r in rows])) for m in METRICS},
            )
        )
    save(out / "comparaison_par_classe.csv", detail)
    save(out / "comparaison_globale.csv", summary)
    return report(out, lang, comparison=True, historical=False)


def live_compare(weights, archive, cache, out, lang="fr"):
    import cv2, torch
    from ultralytics import YOLO
    from comparison.bitbots import detector

    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    if [model.names[i] for i in range(3)] != NOMS:
        raise ValueError(model.names)
    yoeo = detector(cache)
    truth, sizes = {}, {}
    predictions = [{}, {}]
    with zipfile.ZipFile(archive) as z:
        files = sorted(
            n
            for n in z.namelist()
            if n.startswith("images/")
            and Path(n).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        )
        if len(files) != 1015 or len({Path(n).name for n in files}) != 1015:
            raise ValueError(f"Images: {len(files)}")
        for i, n in enumerate(files):
            key = Path(n).name
            bgr = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(key)
            h, w = bgr.shape[:2]
            labels = Path("labels") / Path(n).relative_to("images").with_suffix(".txt")
            boxes = []
            for line in z.read(labels.as_posix()).decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                c, x, y, bw, bh = map(float, line.split())
                if c in (0, 1, 2):
                    boxes.append(
                        [
                            c,
                            max(0, (x - bw / 2) * w),
                            max(0, (y - bh / 2) * h),
                            min(w, (x + bw / 2) * w),
                            min(h, (y + bh / 2) * h),
                        ]
                    )
            sizes[key] = (w,h)
            truth[key] = np.array(boxes, dtype=float).reshape(-1, 5)
            pred = model.predict(
                source=bgr,
                imgsz=640,
                conf=0.001,
                iou=0.5,
                classes=[0, 1, 2],
                device=0 if torch.cuda.is_available() else "cpu",
                verbose=False,
            )[0].boxes
            predictions[0][key] = pred.data.cpu().numpy().reshape(-1, 6)
            predictions[1][key] = yoeo(bgr)
            if i % 100 == 0 or i == 1014:
                print(i + 1, len(files), flush=True)
    detail = []
    summary = []
    for model_name, values in zip(MODELS, predictions):
        rows = evaluate_model(model_name, values, truth, sizes)
        detail.extend(rows)
        summary.append(
            dict(
                modele=model_name,
                **{m: float(np.mean([r[m] for r in rows])) for m in METRICS},
            )
        )
        print(model_name, summary[-1], flush=True)
    save(out / "comparaison_par_classe.csv", detail)
    save(out / "comparaison_globale.csv", summary)
    return report(out, lang, comparison=True, historical=False)
