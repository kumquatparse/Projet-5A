"""Interface native Tk : aucun navigateur ni serveur HTTP au démarrage."""

from base64 import b64decode
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .catalogue import OUTILS
from .serveur import Studio, commande_powershell


class Application(ttk.Frame):
    def __init__(self, fenetre, racine):
        super().__init__(fenetre, padding=16)
        self.fenetre = fenetre
        self.studio = Studio(racine)
        self.analyse = None
        self.positions = {}
        self.saisies = {}
        self.formulaires = {}
        self.retours = Queue()
        self.apercu_en_cours = False
        self.image = None
        self.pack(fill="both", expand=True)
        fenetre.title("Studio Tablette — Projet 5A")
        fenetre.geometry("1280x850")
        fenetre.minsize(950, 650)
        fenetre.protocol("WM_DELETE_WINDOW", self.fermer)
        style = ttk.Style(fenetre)
        style.theme_use("clam")
        style.configure("TFrame", background="#f4f6fa")
        style.configure("TLabel", background="#f4f6fa", font=("Segoe UI", 10))
        style.configure("Titre.TLabel", font=("Segoe UI", 23, "bold"), foreground="#142a42")
        style.configure("TButton", padding=(12, 7), font=("Segoe UI", 10))
        style.configure("Treeview", rowheight=30, font=("Segoe UI", 10))
        style.configure("TNotebook.Tab", padding=(18, 8))
        ttk.Label(self, text="Studio Tablette", style="Titre.TLabel").pack(anchor="w")
        ttk.Label(self, text="Exploration tomographique · Segmentation · Validation scientifique").pack(anchor="w", pady=(0, 16))
        self.onglets = ttk.Notebook(self)
        self.onglets.pack(fill="both", expand=True)
        self.explorateur = ttk.Frame(self.onglets, padding=14)
        self.analyses = ttk.Frame(self.onglets, padding=14)
        self.resultats = ttk.Frame(self.onglets, padding=14)
        self.ressources = ttk.Frame(self.onglets, padding=14)
        for page, titre in ((self.explorateur, "Explorer le volume"), (self.analyses, "Analyses"),
                            (self.resultats, "Résultats et journal"), (self.ressources, "Ressources")):
            self.onglets.add(page, text=titre)
        self.etat = tk.StringVar(value="Prêt · Les données restent sur cet ordinateur")
        ttk.Label(self, textvariable=self.etat).pack(anchor="w", pady=(10, 0))
        self._explorateur()
        self._analyses()
        self._resultats()
        self._ressources()
        self.fenetre.after(120, self.actualiser)

    def choisir(self, variable, dossier=False, multiple=False):
        options = dict(parent=self.fenetre, initialdir=str(self.studio.racine))
        if dossier:
            chemin = filedialog.askdirectory(**options)
        elif multiple:
            chemin = ";".join(filedialog.askopenfilenames(**options))
        else:
            chemin = filedialog.askopenfilename(**options)
        if chemin:
            variable.set(chemin)

    def _explorateur(self):
        barre = ttk.Frame(self.explorateur)
        barre.pack(fill="x")
        source = self.studio.volume
        if not source.is_file():
            source = self.studio.racine / "exemples/raw_coupe_1324.tif"
        self.volume = tk.StringVar(value=str(source) if source.is_file() else "")
        ttk.Entry(barre, textvariable=self.volume).pack(side="left", fill="x", expand=True)
        ttk.Button(barre, text="Choisir un volume…", command=lambda: self.choisir(self.volume)).pack(side="left", padx=(8, 0))
        reglages = ttk.Frame(self.explorateur)
        reglages.pack(fill="x", pady=10)
        ttk.Label(reglages, text="Coupe Fiji").pack(side="left")
        self.coupe = tk.StringVar(value="1801" if source.suffix == ".raw" else "1")
        self.numero = ttk.Spinbox(reglages, from_=1, to=1000000, width=9, textvariable=self.coupe)
        self.numero.pack(side="left", padx=8)
        ttk.Label(reglages, text="Ordre des octets").pack(side="left")
        self.ordre = tk.StringVar(value="little")
        ttk.Combobox(reglages, textvariable=self.ordre, values=("little", "big", "auto"), state="readonly", width=8).pack(side="left", padx=8)
        self.bouton_apercu = ttk.Button(reglages, text="Afficher la coupe", command=self.afficher_coupe)
        self.bouton_apercu.pack(side="left")
        ttk.Button(reglages, text="◀", command=lambda: self.deplacer(-1)).pack(side="left", padx=(12, 4))
        ttk.Button(reglages, text="▶", command=lambda: self.deplacer(1)).pack(side="left")
        self.infos = tk.StringVar(value="Choisir un RAW accompagné de son .raw.info, un TIFF ou une image.")
        ttk.Label(self.explorateur, textvariable=self.infos).pack(anchor="w", pady=(0, 8))
        self.vue = tk.Canvas(self.explorateur, background="#14202e", highlightthickness=0)
        self.vue.pack(fill="both", expand=True)
        self.vue.bind("<Configure>", lambda e: self.dessiner())

    def deplacer(self, pas):
        try:
            self.coupe.set(str(max(1, int(self.coupe.get()) + pas)))
            self.afficher_coupe()
        except ValueError:
            messagebox.showerror("Coupe", "Saisir un numéro de coupe entier.", parent=self.fenetre)

    def afficher_coupe(self):
        if self.apercu_en_cours:
            return
        donnees = {"fichier": self.volume.get(), "numero": self.coupe.get(), "ordre": self.ordre.get()}
        self.apercu_en_cours = True
        self.bouton_apercu.state(["disabled"])
        self.infos.set("Lecture de la coupe…")

        def lire():
            try:
                self.retours.put(("coupe", self.studio.choisir_coupe(donnees)))
            except Exception as erreur:
                self.retours.put(("erreur_coupe", str(erreur)))

        Thread(target=lire, daemon=True).start()

    def dessiner(self):
        if self.image is None:
            return
        from PIL import Image, ImageTk
        image = self.image.copy()
        image.thumbnail((max(1, self.vue.winfo_width()-24), max(1, self.vue.winfo_height()-24)), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image, master=self.fenetre)
        self.vue.delete("all")
        self.vue.create_image(self.vue.winfo_width()/2, self.vue.winfo_height()/2, image=self.photo)

    def _analyses(self):
        panneaux = ttk.Panedwindow(self.analyses, orient="horizontal")
        panneaux.pack(fill="both", expand=True)
        gauche = ttk.Frame(panneaux)
        droite = ttk.Frame(panneaux, padding=(16, 0, 0, 0))
        panneaux.add(gauche, weight=1)
        panneaux.add(droite, weight=3)
        self.arbre = ttk.Treeview(gauche, show="tree", selectmode="browse")
        self.arbre.pack(fill="both", expand=True)
        for outil in OUTILS:
            if not self.arbre.exists(outil.categorie):
                self.arbre.insert("", "end", iid=outil.categorie, text=outil.categorie, open=True)
            self.arbre.insert(outil.categorie, "end", iid=outil.identifiant, text=outil.titre)
        self.arbre.bind("<<TreeviewSelect>>", self.selectionner)
        self.titre_outil = ttk.Label(droite, font=("Segoe UI", 16, "bold"))
        self.titre_outil.pack(anchor="w")
        self.description = ttk.Label(droite, wraplength=650)
        self.description.pack(anchor="w", pady=(6, 12))
        actions = ttk.Frame(droite)
        actions.pack(fill="x", side="bottom", pady=(12, 0))
        self.lancement = ttk.Button(actions, text="Lancer l’analyse", command=self.lancer)
        self.lancement.pack(side="left")
        ttk.Button(actions, text="Copier la commande", command=self.copier_commande).pack(side="left", padx=8)
        self.zone_formulaire = tk.Canvas(droite, highlightthickness=0, background="#f4f6fa")
        defilement = ttk.Scrollbar(droite, orient="vertical", command=self.zone_formulaire.yview)
        defilement.pack(side="right", fill="y")
        self.zone_formulaire.pack(fill="both", expand=True)
        self.zone_formulaire.configure(yscrollcommand=defilement.set)
        self.formulaire = ttk.Frame(self.zone_formulaire)
        self.fenetre_formulaire = self.zone_formulaire.create_window(0, 0, anchor="nw", window=self.formulaire)
        self.formulaire.bind("<Configure>", lambda e: self.zone_formulaire.configure(scrollregion=self.zone_formulaire.bbox("all")))
        self.zone_formulaire.bind("<Configure>", lambda e: self.zone_formulaire.itemconfigure(self.fenetre_formulaire, width=e.width))
        self.arbre.selection_set(OUTILS[0].identifiant)
        self.selectionner()

    def selectionner(self, evenement=None):
        selection = self.arbre.selection()
        if not selection or selection[0] not in self.studio.outils:
            return
        if hasattr(self, "outil"):
            self.formulaires[self.outil.identifiant] = self.valeurs()
        self.outil = self.studio.outils[selection[0]]
        self.titre_outil.configure(text=self.outil.titre)
        self.description.configure(text=self.outil.description)
        for widget in self.formulaire.winfo_children():
            widget.destroy()
        self.saisies = {}
        self.lignes_champs = {}
        sauvegarde = self.formulaires.get(self.outil.identifiant, {})
        for champ in self.outil.champs:
            ligne = ttk.Frame(self.formulaire)
            ligne.pack(fill="x", pady=5)
            self.lignes_champs[champ.nom] = ligne
            ttk.Label(ligne, text=champ.libelle).pack(anchor="w")
            valeur = sauvegarde.get(champ.nom, champ.defaut)
            if champ.nom == "sortie" and not sauvegarde:
                valeur = ""
            if champ.nom == "raw" and self.volume.get():
                valeur = sauvegarde.get(champ.nom, self.volume.get())
            variable = tk.BooleanVar(value=valeur) if champ.type == "booleen" else tk.StringVar(value=valeur)
            self.saisies[champ.nom] = variable
            entree = ttk.Frame(ligne)
            entree.pack(fill="x")
            if champ.type == "booleen":
                widget = ttk.Checkbutton(entree, variable=variable, text="Activer")
            elif champ.type == "choix":
                widget = ttk.Combobox(entree, textvariable=variable, values=champ.options, state="readonly")
            else:
                widget = ttk.Entry(entree, textvariable=variable)
            widget.pack(side="left", fill="x", expand=True)
            if champ.type in ("chemin", "dossier"):
                ttk.Button(entree, text="Parcourir…", command=lambda v=variable, c=champ: self.choisir(v, c.type == "dossier", c.multiple)).pack(side="left", padx=(6, 0))
            aide = champ.aide
            if champ.nom == "sortie":
                aide = "Laisser vide pour créer automatiquement un dossier par essai."
            if aide:
                ttk.Label(ligne, text=aide, wraplength=620, foreground="#536578").pack(anchor="w")
            variable.trace_add("write", lambda *args: self.conditions())
        self.conditions()
        self.zone_formulaire.yview_moveto(0)

    def conditions(self):
        for champ in self.outil.champs:
            if champ.actif_si:
                cle, attendu = champ.actif_si
                actif = self.saisies[cle].get() == attendu
                ligne = self.lignes_champs[champ.nom]
                # Garder l’ordre original lors du réaffichage.
                if actif and not ligne.winfo_manager():
                    suivantes = [self.lignes_champs[c.nom] for c in self.outil.champs[self.outil.champs.index(champ)+1:]
                                 if c.nom in self.lignes_champs and self.lignes_champs[c.nom].winfo_manager()]
                    ligne.pack(fill="x", pady=5, **({"before": suivantes[0]} if suivantes else {}))
                elif not actif:
                    ligne.pack_forget()

    def valeurs(self):
        return {nom: variable.get() for nom, variable in self.saisies.items()}

    def copier_commande(self):
        try:
            _, commande, _ = self.studio.preparer({"outil": self.outil.identifiant, "valeurs": self.valeurs()})
            self.fenetre.clipboard_clear()
            self.fenetre.clipboard_append(commande_powershell(commande))
            self.etat.set("Commande PowerShell copiée")
        except (ValueError, OSError) as erreur:
            messagebox.showerror("Paramètres", str(erreur), parent=self.fenetre)

    def _resultats(self):
        actions = ttk.Frame(self.resultats)
        actions.pack(fill="x", pady=(0, 10))
        self.arret = ttk.Button(actions, text="Arrêter le calcul", command=self.arreter, state="disabled")
        self.arret.pack(side="left")
        ttk.Button(actions, text="Ouvrir le dossier", command=self.ouvrir_sortie).pack(side="left", padx=8)
        ttk.Button(actions, text="Charger des résultats…", command=self.charger_resultats).pack(side="left")
        self.progression = ttk.Progressbar(actions, mode="indeterminate", length=180)
        self.progression.pack(side="right")
        self.sortie_courante = self.studio.dossier / "resultats"
        self.liste_fichiers = ttk.Treeview(self.resultats, columns=("chemin",), show="headings", height=7)
        self.liste_fichiers.heading("chemin", text="Fichiers produits · Double-cliquer pour ouvrir")
        self.liste_fichiers.pack(fill="x", pady=(0, 10))
        self.liste_fichiers.bind("<Double-1>", self.ouvrir_resultat)
        journal_cadre = ttk.Frame(self.resultats)
        journal_cadre.pack(fill="both", expand=True)
        self.journal = tk.Text(journal_cadre, background="#14202e", foreground="#e1eaf5", font=("Consolas", 10), wrap="word", state="disabled")
        barre = ttk.Scrollbar(journal_cadre, command=self.journal.yview)
        barre.pack(side="right", fill="y")
        self.journal.configure(yscrollcommand=barre.set)
        self.journal.pack(fill="both", expand=True)

    def ecrire(self, texte):
        self.journal.configure(state="normal")
        self.journal.insert("end", texte + "\n")
        if int(self.journal.index("end-1c").split(".")[0]) > 3000:
            self.journal.delete("1.0", "500.0")
        self.journal.see("end")
        self.journal.configure(state="disabled")

    def lancer(self, diagnostic=False):
        try:
            donnees = {"outil": "diagnostic"} if diagnostic else {"outil": self.outil.identifiant, "valeurs": self.valeurs()}
            resultat = self.studio.lancer(donnees)
            self.analyse = self.studio.analyses[resultat["id"]]
            self.positions[self.analyse.identifiant] = 0
            if self.analyse.sortie:
                self.sortie_courante = self.analyse.sortie
            self.liste_fichiers.delete(*self.liste_fichiers.get_children())
            self.ecrire(f"\n{self.analyse.titre}\n{resultat['commande']}\nJournal : {resultat['journal']}")
            self.arret.state(["!disabled"])
            self.lancement.state(["disabled"])
            self.progression.start()
            self.etat.set("Calcul en cours : " + self.analyse.titre)
            self.onglets.select(self.resultats)
        except (ValueError, OSError) as erreur:
            messagebox.showerror("Analyse", str(erreur), parent=self.fenetre)

    def arreter(self):
        if self.analyse:
            self.analyse.execution.annuler()
            self.etat.set("Arrêt du calcul en cours…")

    def remplir_resultats(self):
        from .serveur import fichiers_resultat
        self.liste_fichiers.delete(*self.liste_fichiers.get_children())
        for chemin in fichiers_resultat(self.sortie_courante, ()):
            self.liste_fichiers.insert("", "end", values=(str(chemin.relative_to(self.sortie_courante)),))

    def charger_resultats(self):
        dossier = filedialog.askdirectory(parent=self.fenetre, initialdir=str(self.studio.racine))
        if dossier:
            self.sortie_courante = Path(dossier)
            self.remplir_resultats()

    def ouvrir_sortie(self):
        dossier = self.sortie_courante
        dossier.mkdir(parents=True, exist_ok=True)
        self.ouvrir_fichier(dossier)

    def ouvrir_resultat(self, evenement=None):
        selection = self.liste_fichiers.selection()
        if not selection:
            return
        chemin = self.sortie_courante / self.liste_fichiers.item(selection[0], "values")[0]
        if chemin.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            self.volume.set(str(chemin))
            self.coupe.set("1")
            self.onglets.select(self.explorateur)
            self.afficher_coupe()
        elif chemin.suffix.lower() in (".csv", ".json", ".txt", ".log"):
            try:
                with chemin.open(encoding="utf-8", errors="replace") as fichier:
                    self.ecrire(f"\n{chemin}\n" + fichier.read(100000))
            except OSError as erreur:
                messagebox.showerror("Lecture", str(erreur), parent=self.fenetre)
        else:
            self.ouvrir_fichier(chemin)

    def ouvrir_fichier(self, chemin):
        import os
        import subprocess
        import sys
        try:
            if sys.platform == "win32":
                os.startfile(chemin)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(chemin)])
        except OSError as erreur:
            messagebox.showerror("Ouverture", str(erreur), parent=self.fenetre)

    def _ressources(self):
        ttk.Label(self.ressources, text="Projet 5A · Outils scientifiques", font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(0, 14))
        ttk.Label(self.ressources, text="Le RAW et son fichier .raw.info doivent rester côte à côte.\n"
                  "Les calculs s’exécutent en arrière-plan et leurs journaux sont conservés sur disque.\n"
                  "Le U-Net nécessite les dépendances optionnelles de requirements_deeplearning.txt.", wraplength=850).pack(anchor="w", pady=(0, 15))
        ttk.Button(self.ressources, text="Tester les dépendances", command=lambda: self.lancer(diagnostic=True)).pack(anchor="w", pady=5)
        ttk.Button(self.ressources, text="Ouvrir les journaux", command=lambda: self.ouvrir_dossier(self.studio.dossier / "journaux")).pack(anchor="w", pady=5)
        ttk.Button(self.ressources, text="Ouvrir les ressources CDR", command=lambda: self.ouvrir_dossier(self.studio.cdr)).pack(anchor="w", pady=5)
        for nom in ("README.md", "GUIDE_SEGMENTATION_AUTOMATIQUE.md", "GUIDE_ANNOTATION_FIJI.md"):
            ttk.Button(self.ressources, text=nom, command=lambda n=nom: self.lire_guide(n)).pack(anchor="w", pady=5)

    def lire_guide(self, nom):
        try:
            self.ecrire((self.studio.racine / nom).read_text(encoding="utf-8"))
            self.onglets.select(self.resultats)
        except OSError as erreur:
            messagebox.showerror("Guide", str(erreur), parent=self.fenetre)

    def ouvrir_dossier(self, dossier):
        if dossier.is_dir():
            self.ouvrir_fichier(dossier)
        else:
            messagebox.showinfo("Ressource", "Ce dossier n’est pas présent sur ce poste.", parent=self.fenetre)

    def actualiser(self):
        self.studio.actualiser()
        if self.analyse:
            cle = self.analyse.identifiant
            for ligne in self.analyse.serialize(self.positions[cle])["lignes"]:
                self.ecrire(ligne["texte"])
                self.positions[cle] = ligne["id"]
            if self.analyse.statut != "en_cours":
                self.progression.stop()
                self.arret.state(["disabled"])
                self.lancement.state(["!disabled"])
                statut = {"termine": "Analyse terminée", "annule": "Analyse arrêtée", "echec": "Échec — consulter le journal"}[self.analyse.statut]
                self.etat.set(statut)
                self.ecrire(f"{statut} · code : {self.analyse.code}")
                self.remplir_resultats()
                self.analyse = None
        try:
            while True:
                type_retour, contenu = self.retours.get_nowait()
                self.apercu_en_cours = False
                self.bouton_apercu.state(["!disabled"])
                if type_retour == "erreur_coupe":
                    self.infos.set("Lecture impossible")
                    messagebox.showerror("Aperçu", contenu, parent=self.fenetre)
                else:
                    from PIL import Image
                    self.image = Image.open(BytesIO(b64decode(contenu["image"].split(",", 1)[1]))).copy()
                    self.infos.set(f"{contenu['source']} · Coupe {contenu['fiji']} / {contenu['total']} · {contenu['largeur']} × {contenu['hauteur']} · {contenu['type_pixels']}")
                    self.numero.configure(to=contenu["total"])
                    self.dessiner()
        except Empty:
            pass
        self.fenetre.after(120, self.actualiser)

    def fermer(self):
        if self.analyse and self.analyse.execution.actif:
            if not messagebox.askyesno("Fermer Studio Tablette", "Arrêter le calcul en cours et fermer l’application ?", parent=self.fenetre):
                return
            self.arreter()
            self._attendre_fermeture()
        else:
            self.fenetre.destroy()

    def _attendre_fermeture(self):
        if self.analyse and self.analyse.execution.actif:
            self.fenetre.after(100, self._attendre_fermeture)
        else:
            self.fenetre.destroy()


def lancer(racine):
    if __import__("sys").platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    fenetre = tk.Tk()
    Application(fenetre, Path(racine))
    fenetre.mainloop()
