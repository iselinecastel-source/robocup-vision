import hashlib
import sys
import webbrowser
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import options, report, table, load
from data_control.main import main as control
from data_cleaning.main import main as clean
from data_preparation.main import main as prepare

SOURCES = [
    "Démo TORSO-21 · 30 images tirées parmi 120",
    "Dossier d’images · sans analyse des annotations",
    "TORSO-21 complet · 15 464 images brutes · Drive + Colab",
    "TORSO-21 · analyse des empreintes Drive",
    "TORSO-21 préparé · entraînement via archives privées · Colab GPU",
    "Test TORSO-21 · M0 · 1 539 images",
    "Comparaison · M0 et YOEO · 1 015 images",
]
ACTIONS = [
    "Contrôler les données",
    "Nettoyer la sélection",
    "Préparer le dataset YOLO",
    "Entraîner et tester YOLO26s · CPU · 1 époque",
]


def run(source, folder, stage, lang="fr", output=None, weights=None):
    if source == 0:
        if weights is not None:
            from m0_test_sample import run as test_m0

            return test_m0(weights, lang)
        from torso_demo import run as run_torso_demo

        return run_torso_demo(output=output, lang=lang, stage=stage)
    if source == 1 and stage == 3:
        raise ValueError("La préparation YOLO nécessite les annotations TORSO-21.")
    args = ["--lang", lang]
    if source:
        if not folder or not Path(folder).is_dir():
            raise ValueError("Choisis un dossier accessible.")
        root = Path(folder).resolve()
        if source == 1 and stage == 0 and weights is not None:
            from predict_m0 import predict_folder

            return predict_folder(root, weights, lang)
        tag = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        if source == 2:
            args += ["--full", "--root", str(root)]
            if stage == 3 and output is None:
                raise ValueError("Choisis une destination pour les 15 464 images.")
        if output is None:
            output = ROOT / "results" / (("images_" if source == 1 else "torso_") + tag)
        if source == 1 and Path(output).resolve().is_relative_to(root):
            raise ValueError(
                "Sélectionne uniquement le dossier des images, hors du dossier des résultats."
            )
    if output:
        args += ["--out", str(output)]
    a = options(1, args, image_folder=root if source == 1 else None)
    a.generic = source == 1
    control(a)
    if stage > 1:
        a.stage = 2
        if a.generic:
            # Je conserve les fichiers d’origine. La sélection reste dans un CSV.
            rows = load(a.out / "audit.json")["rows"]
            seen = {}
            for r in rows:
                seen.setdefault(r["sha"], r["image"])
            table(a.out / "selection.csv", "image", ([x] for x in seen.values()))
            report(
                a,
                {
                    "Images uniques|Unique images": len(seen),
                    "Copies écartées|Excluded copies": len(rows) - len(seen),
                },
                "Sélection des images lisibles par SHA-256. Les annotations ne sont pas comparées. Aucun fichier déplacé.|Readable files selected by SHA-256. Labels ignored. No files moved.",
                ["selection.csv", "duplicates.csv", "issues.csv"],
            )
        else:
            if load(a.out / "audit.json")["blocked"]:
                raise ValueError(
                    f"Vérifie le rapport de contrôle avant de poursuivre.\n{a.out/'1.html'}"
                )
            clean(a)
    if stage >= 3:
        a.stage = 3
        prepare(a)
    if source == 1 and weights is not None:
        from predict_m0 import predict_folder

        return predict_folder(root, weights, lang, audit_report=a.out / "index.html")
    return a.out / f"{stage}.html"


def window():
    app = tk.Tk()
    app.title("RoboCup Vision · Naova")
    app.resizable(False, False)
    panel = ttk.Frame(app, padding=24)
    panel.pack()

    def label(text):
        ttk.Label(panel, text=text).pack(anchor="w", pady=(12, 4))

    def choice(values):
        box = ttk.Combobox(panel, values=values, state="readonly", width=60)
        box.pack(fill="x")
        box.current(0)
        return box

    ttk.Label(panel, text="RoboCup Vision", font=("Segoe UI", 18, "bold")).pack(
        anchor="w"
    )
    label("Source des images")
    mode = tk.IntVar(value=0)
    for value, name in enumerate(("Démo TORSO-21", "Dossier d’images local", "Options avancées")):
        ttk.Radiobutton(
            panel, text=name, variable=mode, value=value,
            command=lambda: refresh(),
        ).pack(anchor="w", pady=2)

    source = choice(SOURCES[2:])
    line = ttk.Frame(panel)

    def source_kind():
        return source.current() + 2 if mode.get() == 2 else mode.get()

    folder = tk.StringVar()
    entry = ttk.Entry(line, textvariable=folder, width=46)
    entry.pack(side="left", fill="x", expand=True)

    def browse():
        path = filedialog.askdirectory(parent=app, title="Choisir un dossier")
        if path:
            folder.set(path)

    button = ttk.Button(line, text="Parcourir…", command=browse)
    button.pack(side="right")
    actions_heading = ttk.Label(panel, text="Actions", padding=(0, 12, 0, 4))
    actions_heading.pack(anchor="w")
    selected = [tk.BooleanVar(value=i == 0) for i in range(4)]

    def sync(i):
        # Une étape dépend des précédentes.
        if selected[i].get():
            for flag in selected[:i]:
                flag.set(True)
        else:
            for flag in selected[i + 1 :]:
                flag.set(False)

    checks = []
    for i, name in enumerate(ACTIONS):
        check = ttk.Checkbutton(
            panel, text=name, variable=selected[i], command=lambda i=i: sync(i)
        )
        check.pack(anchor="w", pady=2)
        checks.append(check)

    from predict_m0 import DEFAULT_WEIGHTS, MODEL_RELEASE

    detect = tk.BooleanVar()
    detect_check = ttk.Checkbutton(panel, text="Détecter avec M0", variable=detect)
    model_line = ttk.Frame(panel)
    weights_path = tk.StringVar(value=str(DEFAULT_WEIGHTS) if DEFAULT_WEIGHTS.is_file() else "")

    def choose_weights():
        path = filedialog.askopenfilename(
            parent=app, title="Sélectionner les poids M0",
            filetypes=[("Poids YOLO", "*.pt")],
        )
        if path:
            weights_path.set(path)

    ttk.Entry(model_line, textvariable=weights_path, width=28).pack(side="left", fill="x", expand=True)
    ttk.Button(model_line, text="Poids M0…", command=choose_weights).pack(side="left", padx=4)
    ttk.Button(model_line, text="Télécharger M0", command=lambda: webbrowser.open(MODEL_RELEASE)).pack(side="right")

    def show_model_options():
        if source_kind() == 0:
            testing = detect.get()
            for check, flag in zip(checks, selected):
                check.configure(state="disabled" if testing else "normal")
                flag.set(not testing)
        if detect.get():
            model_line.pack(fill="x", after=detect_check, pady=(4, 0))
        else:
            model_line.pack_forget()

    detect_check.configure(command=show_model_options)
    hint = tk.StringVar()
    ttk.Label(panel, textvariable=hint, wraplength=440).pack(anchor="w", pady=8)
    label("Langue du rapport")
    language = choice(["Français", "English"])

    def refresh(event=None):
        kind = source_kind()
        folder.set("")
        if mode.get() == 2:
            source.pack(fill="x", before=actions_heading, pady=(4, 0))
        else:
            source.pack_forget()
        if kind in (1, 3):
            line.pack(fill="x", before=actions_heading, pady=(6, 0))
        else:
            line.pack_forget()

        action_sets = {
            0: ACTIONS,
            1: [ACTIONS[0], "Sélectionner les images uniques (CSV)"],
            2: ACTIONS[:3] + ["Entraîner et tester sur Colab GPU"],
            3: ["Analyser les annotations, dHash et répartitions"],
            4: ["Entraîner YOLO26s ou reprendre M0"],
            5: ["Lire les CSV locaux (si disponibles)", "Relancer sur Colab GPU"],
            6: ["Lire les CSV locaux (si disponibles)", "Relancer sur Colab GPU",
                "Recalculer aussi YOEO Bit-Bots"],
        }
        hints = {
            0: "Chaque lancement tire 30 images et génère les rapports des étapes cochées.",
            1: "Le contrôle parcourt aussi les sous-dossiers. La sélection CSV écarte les doublons exacts sans déplacer les images.",
            2: "Le notebook utilise ton Drive sur Colab. La dernière étape lance l’entraînement sur GPU.",
            3: "L’analyse réutilise les empreintes déjà calculées et génère un rapport local.",
            4: "Sélectionne un GPU sur Colab et sauvegarde les poids avant de fermer la session.",
            5: "Le test complet utilise les archives sur Colab.",
            6: "Sur Colab, tu peux réutiliser les détections YOEO enregistrées ou les recalculer.",
        }
        for check in checks:
            check.pack_forget()
        previous = actions_heading
        for i, check in enumerate(checks):
            selected[i].set(i < len(action_sets[kind]) if kind == 0 else i == 0)
            if i < len(action_sets[kind]):
                check.configure(text=action_sets[kind][i], state="normal")
                check.pack(anchor="w", pady=2, after=previous)
                previous = check
        detect.set(False)
        detect_check.pack_forget()
        model_line.pack_forget()
        if kind in (0, 1):
            detect_check.configure(text=(
                "Tester M0 sur 30 images · sans entraînement"
                if kind == 0 else "Détecter avec M0"
            ))
            detect_check.pack(anchor="w", pady=2, after=previous)
        hint.set(hints[kind])

    source.bind("<<ComboboxSelected>>", refresh)
    refresh()
    pool = ThreadPoolExecutor(max_workers=1)

    def start():
        kind = source_kind()
        stage = sum(flag.get() for flag in selected)
        use_m0 = kind in (0, 1) and detect.get()
        if not stage and not use_m0:
            messagebox.showinfo("Actions", "Coche au moins une action.")
            return
        out = None
        if kind in (1, 3) and not folder.get().strip():
            browse()
            if not folder.get().strip():
                return
        weights = None
        if use_m0:
            if not Path(weights_path.get()).is_file():
                choose_weights()
            if not Path(weights_path.get()).is_file():
                return
            weights = Path(weights_path.get()).resolve()
        lang = ["fr", "en"][language.current()]
        if kind in (5, 6) and stage >= 2:
            from remote import open_notebook

            try:
                path = open_notebook(7 if kind == 6 and stage == 3 else kind, lang)
                status.set(f"{path.name} · GPU Colab")
            except Exception as exc:
                messagebox.showerror("Colab", str(exc))
            return
        if kind in (2, 4):
            from remote import open_notebook

            try:
                path = open_notebook(
                    4 if kind == 4 else (8 if stage == 4 else stage), lang
                )
                status.set(
                    f"{path.name} · Colab GPU"
                    if kind == 4 or stage == 4
                    else f"{path.name} · Sélectionne Colab puis Exécuter tout."
                )
            except Exception as exc:
                messagebox.showerror("Colab", str(exc))
            return
        launch.configure(state="disabled")
        status.set("Traitement en cours…")
        if kind in (5, 6):
            from evaluation.main import report

            job = pool.submit(
                report,
                ROOT / "results" / ("M0_test" if kind == 5 else "M0_YOEO"),
                lang,
                kind == 6,
            )
        elif kind == 3:
            from cached_analysis import analyze

            job = pool.submit(
                analyze, folder.get().strip(), ROOT / "results/torso_analysis", lang
            )
        else:
            job = pool.submit(run, kind, folder.get().strip(), stage, lang, out, weights)

        def check():
            if not job.done():
                app.after(200, check)
                return
            launch.configure(state="normal")
            try:
                path = job.result()
                status.set("Terminé. Le rapport s’ouvre dans le navigateur.")
                webbrowser.open(path.as_uri())
            except Exception as exc:
                status.set("Traitement interrompu")
                messagebox.showerror("RoboCup Vision", str(exc))

        check()

    launch = ttk.Button(panel, text="Lancer", command=start)
    launch.pack(fill="x", pady=16)
    status = tk.StringVar()
    ttk.Label(panel, textvariable=status, wraplength=440).pack(anchor="w")
    app.mainloop()
    pool.shutdown()


if __name__ == "__main__":
    window()
