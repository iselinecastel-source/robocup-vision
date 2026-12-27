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
    "Démo synthétique · 30 images + 1 copie · CPU",
    "Dossier d’images · sans analyse des annotations",
    "TORSO-21 complet · 15 464 images brutes · Drive + Colab",
    "TORSO-21 · analyse des empreintes Drive",
    "TORSO-21 préparé · entraînement via archives privées · Colab GPU",
    "Test TORSO-21 · M0 · 1 539 images",
    "Comparaison · M0 et YOEO · 1 015 images",
    "Démo · évaluer le mini-modèle sur 6 images",
]
ACTIONS = [
    "Contrôler les données",
    "Nettoyer la sélection",
    "Préparer le dataset YOLO",
    "Entraîner et tester YOLO26s · CPU · 1 époque",
]


def run(source, folder, stage, lang="fr", output=None):
    if source == 1 and stage == 3:
        raise ValueError("La préparation YOLO nécessite les annotations TORSO-21.")
    args = ["--lang", lang]
    if source:
        if not folder or not Path(folder).is_dir():
            raise ValueError("Choisis un dossier accessible.")
        root = Path(folder).resolve()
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
    a = options(1, args)
    a.generic = source == 1
    if a.generic:
        a.data = root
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
    if source == 0 and stage == 4:
        from training.mini import launch

        from evaluation.mini import launch as evaluate_mini
        launch(lang)
        return evaluate_mini(lang)
    return a.out / f"{stage}.html"


def window():
    from sample import generate
    generate()
    app = tk.Tk()
    app.title("SYS819 Vision · Naova")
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

    ttk.Label(panel, text="SYS819 Vision", font=("Segoe UI", 18, "bold")).pack(
        anchor="w"
    )
    label("Données")
    source = choice(SOURCES)
    line = ttk.Frame(panel)
    line.pack(fill="x", pady=6)
    folder = tk.StringVar()
    entry = ttk.Entry(line, textvariable=folder, width=46)
    entry.pack(side="left", fill="x", expand=True)

    def browse():
        path = filedialog.askdirectory(title="Choisir le dossier source")
        if path:
            folder.set(path)

    button = ttk.Button(line, text="Parcourir…", command=browse)
    button.pack(side="right")
    label("Actions à enchaîner")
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

    hint = tk.StringVar()
    ttk.Label(panel, textvariable=hint, wraplength=440).pack(anchor="w", pady=8)
    label("Langue du rapport")
    language = choice(["Français", "English"])

    def refresh(event=None):
        kind = source.current()
        folder.set("")
        for widget in (entry, button):
            widget.configure(state="normal" if kind in (1, 3) else "disabled")
        for i, flag in enumerate(selected):
            flag.set(i == 0)
        checks[0].configure(
            text=(
                "Analyser les annotations, dHash et répartitions"
                if kind == 3
                else ACTIONS[0]
            )
        )
        checks[1].configure(state="disabled" if kind in (3, 4) else "normal")
        checks[1].configure(
            text="Sélectionner les images uniques (CSV)" if kind == 1 else ACTIONS[1]
        )
        checks[2].configure(state="disabled" if kind in (1, 3, 4) else "normal")
        hint.set(
            "Les étapes nécessaires se cochent automatiquement. Chaque étape est exécutée une fois."
            if kind != 1
            else "Sous-dossiers inclus. Les images proches sont conservées. Les annotations ne sont pas lues."
        )

        if kind == 2:
            hint.set(
                "Le notebook s’ouvre dans VS Code. Sélectionne Colab puis Auto Connect et Exécuter tout. Le montage donne accès à tout le Drive."
            )
        if kind == 3:
            hint.set(
                "Utilise les empreintes enregistrées. Aucune lecture des pixels. Le rapport reste sur le PC."
            )

        checks[0].configure(state="normal")
        if kind >= 5:
            checks[0].configure(
                text=(
                    "Évaluer le mini-modèle sur CPU"
                    if kind == 7
                    else "Lire les CSV locaux (si disponibles)"
                )
            )
            checks[1].configure(text="Relancer sur Colab GPU", state="normal")
            checks[2].pack_forget()
            if kind == 7:
                checks[1].pack_forget()
            else:
                checks[1].pack(anchor="w", pady=2, after=checks[0])
            hint.set(
                [
                    "Test M0 à six classes. Déposer les trois archives sur Colab (30,5 Go).",
                    "Seuil 0,25. Le recalcul utilise M0 et les détections YOEO enregistrées. Fichiers privés requis dans Colab.",
                    "Les poids de la démo sont nécessaires. Lance d’abord le test CPU dans la démo synthétique.",
                ][kind - 5]
            )
        elif kind == 4:
            checks[0].configure(text="Entraîner YOLO26s ou reprendre M0")
            checks[1].pack_forget()
            checks[2].pack_forget()
            hint.set(
                "GPU Colab requis. Attends la fin du contrôle CPU avant de changer de session. Les poids dans Colab sont temporaires."
            )
        else:
            for i in [1, 2]:
                checks[i].pack(anchor="w", pady=2, after=checks[i - 1])

        checks[2].configure(text=ACTIONS[2])
        checks[3].configure(text=ACTIONS[3])
        if kind == 6:
            checks[2].configure(text="Recalculer aussi YOEO Bit-Bots", state="normal")
            checks[2].pack(anchor="w", pady=2, after=checks[1])
            hint.set(
                "GPU : M0 avec les détections YOEO sauvegardées, ou nouvelle inférence des deux modèles."
            )
        if kind == 2:
            checks[3].configure(
                text="Entraîner et tester sur les données préparées · GPU"
            )
            checks[3].pack(anchor="w", pady=2, after=checks[2])
            hint.set(
                "Données brutes sur Drive. Le montage donne accès à tout le Drive. La dernière case lance 100 époques sur GPU dans une nouvelle expérience."
            )
        elif kind == 0:
            checks[3].pack(anchor="w", pady=2, after=checks[2])
            hint.set(
                "18 images pour entraîner, 6 pour valider et 6 pour tester. Les poids déjà entraînés sont réutilisés. Voir results pour chaque rapport."
            )
        else:
            checks[3].pack_forget()

    source.bind("<<ComboboxSelected>>", refresh)
    refresh()
    pool = ThreadPoolExecutor(max_workers=1)

    def start():
        kind = source.current()
        stage = sum(flag.get() for flag in selected)
        if not stage:
            messagebox.showinfo("Actions", "Coche au moins une action.")
            return
        out = None
        if kind in (1, 3) and not folder.get().strip():
            browse()
            if not folder.get().strip():
                return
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
        status.set("En cours · " + " → ".join(c.cget("text") for c in checks[:stage]))
        if kind == 7 and not (ROOT / "results/mini_training/weights/best.pt").is_file():
            launch.configure(state="normal")
            status.set("Sélectionne Petit lot et coche Entraîner et tester pour créer les poids.")
            return
        if kind == 7:
            from evaluation.mini import launch as evaluate_mini

            job = pool.submit(evaluate_mini, lang)
        elif kind in (5, 6):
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
            job = pool.submit(run, kind, folder.get().strip(), stage, lang, out)

        def check():
            if not job.done():
                app.after(200, check)
                return
            launch.configure(state="normal")
            try:
                path = job.result()
                status.set(f"Terminé · {path}")
                webbrowser.open(path.as_uri())
            except Exception as exc:
                status.set("Traitement interrompu")
                messagebox.showerror("SYS819 Vision", str(exc))

        check()

    launch = ttk.Button(panel, text="Lancer", command=start)
    launch.pack(fill="x", pady=16)
    status = tk.StringVar()
    ttk.Label(panel, textvariable=status, wraplength=440).pack(anchor="w")
    app.mainloop()
    pool.shutdown()


if __name__ == "__main__":
    window()
