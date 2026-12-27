from pathlib import Path
import sys, subprocess, hashlib
import numpy as np
import yaml

REVISION = "6a3ce221e0106aecb1b190146fb453daefdfb758"
URL = "https://data.bit-bots.de/models/2021_12_06_flo_torso21_yoeo_7/yoeo.pth"
SHA = "e6eac1971a6311eb9bb00e34bf1e3f3d3b1a7586cb4e52799b3ec6ebe51611d6"


def detector(home):
    import requests, torch

    repo = home / "bitbots"
    if not repo.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                "https://github.com/bit-bots/YOEO.git",
                str(repo),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "checkout", "--detach", REVISION], check=True
        )
    if (
        subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        != REVISION
    ):
        raise ValueError("Version YOEO inattendue")
    weights = home / "yoeo.pth"
    if not weights.exists():
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != SHA:
            raise ValueError("Empreinte YOEO incorrecte")
        weights.write_bytes(response.content)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != SHA:
        raise ValueError("Empreinte YOEO incorrecte")
    names = yaml.safe_load((repo / "data/yoeo_names.yaml").read_bytes())["detection"]
    if names != ["ball", "goalpost", "robot"]:
        raise ValueError(names)
    sys.path.insert(0, str(repo))
    if not hasattr(np, "sctypes"):
        np.sctypes = {
            "int": [np.int8, np.int16, np.int32, np.int64],
            "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
            "float": [np.float16, np.float32, np.float64],
            "complex": [np.complex64, np.complex128],
            "others": [np.bool_, np.object_, np.bytes_, np.str_],
        }
    from yoeo import models, detect

    model = models.load_model(str(repo / "config/yoeo.cfg"), str(weights)).eval()

    def predict(bgr):
        import cv2

        h, w = bgr.shape[:2]
        with torch.inference_mode():
            boxes, _ = detect.detect_image(
                model,
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                img_size=416,
                conf_thres=0.001,
                nms_thres=0.5,
            )
        boxes = np.array(boxes, dtype=float).reshape(-1, 6)
        # Dans YOEO, le poteau vient avant le robot.
        boxes[:, 5] = np.array([0, 2, 1])[boxes[:, 5].astype(int)]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        if not np.isfinite(boxes).all():
            raise ValueError("YOEO: coordonnées invalides")
        return boxes

    return predict
