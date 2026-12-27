import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def notebook(stage=1, lang="fr"):
    files = {
        f: (ROOT / "src" / f).read_text(encoding="utf8")
        for f in [
            "common.py",
            "torso.py",
            "m0_split.tsv",
            "data_control/main.py",
            "data_cleaning/main.py",
            "data_preparation/main.py",
            "training/main.py",
            "evaluation/main.py",
        ]
    }
    code = (
        """from google.colab import drive
from pathlib import Path
import tempfile, subprocess, sys, shutil
from datetime import datetime
from IPython.display import HTML, display
stage="""
        + str(stage)
        + """
if stage==4:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU requis pour entraîner YOLO26s")
    subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics==8.4.218'])
drive.mount('/content/drive')
root = Path('/content/drive/MyDrive/TORSO_21_dataset')
if not (root/'data/reality/train/images').is_dir():
    root = Path('/content/drive/MyDrive/ETS/SYS819')
    if not (root/'DATASETS/TORSO_21/data').is_dir():
        raise FileNotFoundError('Expected MyDrive/TORSO_21_dataset/data/reality/train/images')
work=Path(tempfile.mkdtemp(dir='/content',prefix='sys819_'))
out=work/'results'
out.mkdir()
# Les images et labels exportés restent sur la machine Colab.
sources = """
        + repr(files)
        + """
for name,source in sources.items():
    path=work/name
    path.parent.mkdir(exist_ok=True)
    path.write_text(source,encoding='utf8')
steps=['data_control','data_cleaning','data_preparation']
stage="""
        + str(stage)
        + """
lang="""
        + repr(lang)
        + """
target=root/'SYS819_exports'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
target.mkdir(parents=True,exist_ok=False)
if stage>=3 and shutil.disk_usage(work).free<36_000_000_000:
    raise RuntimeError("36 GB free space required on Colab")
for step in steps[:stage]:
    print(step,flush=True)
    task=[sys.executable,'-u',str(work/step/'main.py'),'--full','--root',str(root),'--out',str(out),'--lang',lang]
    proc=subprocess.Popen(task,cwd=work,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in proc.stdout:
        print(line.rstrip(),flush=True)
    if proc.wait():
        raise RuntimeError(step)

    for path in out.iterdir():
        if path.is_file() and path.suffix in ('.html','.svg','.csv'):
            shutil.copyfile(path,target/path.name)
if stage==4:
    import runpy
    from ultralytics import YOLO
    training=runpy.run_path(str(work/'training/main.py'))
    evaluation=runpy.run_path(str(work/'evaluation/main.py'))
    dataset,=out.glob('yolo_*')
    cfg=training['validate'](dataset)
    run=target/'YOLO26s'
    run.mkdir(exist_ok=True)
    training['train'](cfg,run,lang,torch,YOLO,replay_m0=True)
    report=evaluation['evaluate'](run/'weights/best.pt',cfg,target/'test',lang)
    print('Test :',report)
print('Rapports :',target)
print('Données temporaires :',out)
display(HTML((out/'index.html').read_text(encoding='utf8')))
"""
    )
    compile(code, "colab", "exec")
    note = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            {
                "id": "guide",
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# SYS819 · TORSO-21\nSélectionner Colab → Auto Connect puis Exécuter tout. Le montage autorise le code à accéder à tout le Drive. Les rapports sont enregistrés dans SYS819_exports."
                ],
            },
            {
                "id": "analysis",
                "cell_type": "code",
                "metadata": {"collapsed": True},
                "outputs": [],
                "execution_count": None,
                "source": code.splitlines(True),
            },
        ],
    }
    if stage == 4:
        note["metadata"]["accelerator"] = "GPU"
        note["cells"][0]["source"] = [
            "# TORSO-21 · GPU · 36 époques sur 100 prévues\nContrôle, nettoyage, répartition M0, entraînement et test. Le montage donne accès au Drive. Chaque exécution crée une nouvelle expérience dans SYS819_exports."
        ]
    dest = ROOT / "results" / f"Colab_TORSO21_{stage}_{lang}.ipynb"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(note, ensure_ascii=False), encoding="utf8")
    return dest


def open_notebook(stage, lang):
    path = (
        evaluation_notebook(stage, lang)
        if stage in (5, 6, 7)
        else (
            training_notebook(lang)
            if stage == 4
            else notebook(4 if stage == 8 else stage, lang)
        )
    )
    exe = Path.home() / "AppData/Local/Programs/Microsoft VS Code/Code.exe"
    if exe.exists():
        subprocess.Popen([str(exe), "--reuse-window", str(path)])
    else:
        import os

        if shutil.which("code"):
            subprocess.Popen(["code", "--reuse-window", str(path)])
        elif hasattr(os, "startfile"):
            os.startfile(str(path))
        else:
            raise RuntimeError(f"Notebook créé. Ouvre ce fichier dans VS Code : {path}")
    return path


def training_notebook(lang):
    stage = 4
    source = (ROOT / "src/training/main.py").read_text(encoding="utf8")
    compile(source, "training", "exec")
    code = (
        """from pathlib import Path
import subprocess,sys,torch,tempfile,runpy
from IPython.display import HTML,display
if not torch.cuda.is_available():
    raise RuntimeError("GPU Colab requis. Attendre la fin du contrôle CPU avant de changer de session.")
print(torch.cuda.get_device_name(0))
subprocess.check_call([sys.executable,"-m","pip","install","-q","ultralytics==8.4.218"])
drive_home=Path('/content')
"""
        + (ROOT / "src/inputs.py").read_text(encoding="utf8")
        + """
root=fetch("""
        + str(stage)
        + """,drive_home/'vision_inputs')
script=Path(tempfile.mkdtemp(dir='/content'))/'training.py'
script.write_text("""
        + repr(source)
        + """,encoding="utf8")
report=runpy.run_path(str(script))["start"](root,"""
        + repr(lang)
        + """)
print(report)
display(HTML(report.read_text(encoding="utf8").split("<img ")[0]+"</main>"))
"""
    )
    compile(code, "runner", "exec")
    doc = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
        "cells": [
            {
                "id": "guide",
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# SYS819 · YOLO26s · GPU\n100 epochs · batch 8 · 640 px. Les trois archives sont extraites sur Colab. Relancer pour reprendre la même expérience. Utiliser uniquement tes propres checkpoints. Fichiers requis dans /content/vision_inputs. Sauvegarder les poids avant de quitter Colab."
                ],
            },
            {
                "id": "training",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(True),
            },
        ],
    }
    dest = ROOT / "results" / f"Colab_training_M0_{lang}.ipynb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf8")
    return dest


def evaluation_notebook(stage, lang):
    files = {
        f: (ROOT / "src" / f).read_text(encoding="utf8")
        for f in [
            "evaluation/main.py",
            "comparison/main.py",
            "comparison/bitbots.py",
            "training/main.py",
        ]
    }
    code = (
        """import sys,torch,tempfile,subprocess,shutil
from pathlib import Path
from datetime import datetime
from IPython.display import display,HTML
if not torch.cuda.is_available():
    raise RuntimeError("Choisir un GPU Colab")
drive_home=Path('/content')
"""
        + (ROOT / "src/inputs.py").read_text(encoding="utf8")
        + """
root=fetch("""
        + str(stage)
        + """,drive_home/'vision_inputs')
weights=root/'MODELE/M0_SUPERVISE/ENTRAINEMENTS/YOLO26_SMALL_01/weights/best.pt'
if root.name=='vision_inputs': weights=root/'best.pt'
if not weights.is_file():
    raise FileNotFoundError(weights)
subprocess.check_call([sys.executable,'-m','pip','install','-q','ultralytics==8.4.218'])
work=Path(tempfile.mkdtemp(dir='/content'))
files="""
        + repr(files)
        + """
for name,source in files.items():
    path=work/name
    path.parent.mkdir(exist_ok=True)
    (path.parent/'__init__.py').touch()
    path.write_text(source,encoding='utf8')
sys.path.insert(0,str(work))
out=work/'reports'
out.mkdir()
lang="""
        + repr(lang)
        + """
stage="""
        + str(stage)
        + """
if stage in (6,7):
    subprocess.check_call([sys.executable,'-m','pip','install','-q','pycocotools'])
if stage==5:
    from training.main import unpack
    from evaluation.main import evaluate
    dataset=unpack(root if root.name=='vision_inputs' else root/'DATASETS_PREPARES/TORSO_21/YOLO_FINAL_ZIPPE',Path('/content/sys819_m0'))
    result=evaluate(weights,dataset/'dataset_colab.yaml',out,lang)
elif stage==7:
    subprocess.check_call([sys.executable,'-m','pip','install','-q','imgaug==0.4.0','shapely','terminaltables','--no-deps'])
    from comparison.main import live_compare
    result=live_compare(weights,root/'dataset_1015_annotees_YOLO.zip',work,out,lang)
else:
    from comparison.main import compare
    result=compare(root,work,out,lang,weights)
target=(drive_home if root.name=='vision_inputs' else root)/'SYS819_exports'/('evaluation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
shutil.copytree(out,target)
print(target/result.name)
display(HTML(result.read_text(encoding='utf8').split('<img ')[0]))
"""
    )
    compile(code, "eval", "exec")
    title = "M0 · TORSO-21" if stage == 5 else "M0 / YOEO · 1 015 images"
    info = (
        "Les trois archives sont extraites sur Colab."
        if stage == 5
        else (
            "Nouvelle inférence M0 et YOEO Bit-Bots."
            if stage == 7
            else "Nouvelle inférence M0. Les détections YOEO enregistrées sont réutilisées."
        )
    )
    doc = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
        "cells": [
            {
                "id": "guide",
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# {title}\n{info} Utiliser les poids M0 de confiance uniquement. Fichiers requis dans /content/vision_inputs."
                ],
            },
            {
                "id": "evaluation",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(True),
            },
        ],
    }
    dest = ROOT / "results" / f"Colab_evaluation_{stage}_{lang}.ipynb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf8")
    return dest
