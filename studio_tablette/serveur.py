"""Serveur local du studio. Il relie des formulaires aux scripts du projet."""

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from logging.handlers import RotatingFileHandler
import mimetypes
import os
from pathlib import Path
from queue import Empty
from shutil import copyfileobj
import subprocess
import sys
from threading import Lock, Thread, Timer
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.request import urlopen
import uuid
import webbrowser

from . import __version__
from .apercus import coupe_apercu
from .catalogue import OUTILS, chemin_absolu
from .execution import Execution


WEB = Path(__file__).with_name("web")
FICHIERS_WEB = {"/": "index.html", "/styles.css": "styles.css", "/app.js": "app.js"}
EXTENSIONS_RESULTATS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".csv", ".json", ".txt", ".pdf"}
DOCUMENTS_CDR = {".html", ".png", ".jpg", ".jpeg", ".txt", ".css"}


def python_console():
    exe = Path(sys.executable)
    # Le lanceur utilise pythonw. Les moteurs, eux, écrivent sur stdout et stderr.
    console = exe.with_name("python.exe")
    return console if exe.name.casefold() == "pythonw.exe" and console.is_file() else exe


def horodatage():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def commande_powershell(arguments):
    """Restitue la commande pour la console. Le moteur reçoit la liste brute."""
    return "& " + " ".join("'" + argument.replace("'", "''") + "'" for argument in arguments)


def fichiers_resultat(dossier, motifs):
    """Classe d’abord les images annoncées par le catalogue, puis les autres fichiers."""
    if not dossier or not dossier.is_dir():
        return []
    fichiers = []
    vus = set()

    def ajouter(chemin):
        if (chemin.suffix.lower() in EXTENSIONS_RESULTATS and chemin.is_file()
                and chemin.resolve().is_relative_to(dossier) and chemin not in vus):
            vus.add(chemin)
            fichiers.append(chemin)

    for motif in motifs:
        for chemin in sorted(dossier.glob(motif))[:100]:
            ajouter(chemin)
    for emplacement, sous_dossiers, noms in os.walk(dossier):
        sous_dossiers.sort()
        for nom in sorted(noms):
            ajouter(Path(emplacement)/nom)
            if len(fichiers) >= 250:
                return fichiers[:250]
    return fichiers


@dataclass
class Analyse:
    identifiant: str
    titre: str
    outil: str
    commande: list[str]
    sortie: Path | None
    motifs: tuple
    execution: Execution
    statut: str = "en_cours"
    code: int | None = None
    lignes: deque = field(default_factory=lambda: deque(maxlen=1600))
    numero_ligne: int = 0
    fichiers: list[Path] = field(default_factory=list)

    def actualiser(self):
        """Le thread de calcul écrit des évènements. Le serveur les lit dans l’ordre."""
        while True:
            try:
                evenement = self.execution.evenements.get_nowait()
            except Empty:
                return
            if evenement.type == "fin":
                self.code = evenement.code
                self.statut = "annule" if evenement.annule else "termine" if self.code == 0 else "echec"
                self.fichiers = fichiers_resultat(self.sortie, self.motifs)
            else:
                self.numero_ligne += 1
                self.lignes.append({"id": self.numero_ligne, "type": evenement.type, "texte": evenement.texte})

    def serialize(self, apres=0):
        return {
            "id": self.identifiant, "outil": self.outil, "titre": self.titre, "statut": self.statut,
            "code": self.code, "commande": commande_powershell(self.commande),
            "sortie": str(self.sortie) if self.sortie else None, "journal": str(self.execution.journal),
            "lignes": [ligne for ligne in self.lignes if ligne["id"] > apres],
            "fichiers": [{"id": i, "nom": p.relative_to(self.sortie).as_posix(),
                          "extension": p.suffix.lower()} for i, p in enumerate(self.fichiers)],
        }


class Studio:
    def __init__(self, racine):
        self.racine = Path(racine).resolve()
        self.python = python_console()
        self.dossier = self.racine/"output/studio_tablette"
        self.cdr = self.racine/"output/CDR_banque_images"
        self.volume = self.racine/"0030_9-0569/0030_9-0569.raw"
        self.outils = {outil.identifiant: outil for outil in OUTILS}
        self.analyses = {}
        self.active = None
        self.verrou = Lock()
        self.jeton = uuid.uuid4().hex
        self.interface = None
        self.journal_interface = None

    def actualiser(self):
        """À appeler avec le verrou au lieu de démarrer un deuxième moteur."""
        if self.active:
            analyse = self.analyses[self.active]
            analyse.actualiser()
            if analyse.statut != "en_cours":
                self.active = None

    def catalogue(self):
        return {"outils": [asdict(outil) for outil in OUTILS], "racine": str(self.racine),
                "python": str(self.python), "volume": str(self.volume) if self.volume.is_file() else "",
                "cdr": (self.cdr/"index.html").is_file(), "jeton": self.jeton, "version": __version__}

    def preparer(self, donnees):
        outil = self.outils.get(str(donnees.get("outil", "")))
        if outil is None:
            raise ValueError("Choisir une analyse du catalogue.")
        champs = donnees.get("valeurs", {})
        if not isinstance(champs, dict) or any(not isinstance(x, (str, int, float, bool)) for x in champs.values()):
            raise ValueError("Valeurs du formulaire invalides.")
        champs = champs.copy()
        if not str(champs.get("sortie", "")).strip():
            champs["sortie"] = str(self.dossier/"resultats"/f"{outil.identifiant}_{horodatage()}")
        sortie = chemin_absolu(champs["sortie"], self.racine)
        champs["sortie"] = str(sortie)
        return outil, outil.commande(self.python, self.racine, champs), sortie

    def lancer(self, donnees):
        if donnees.get("outil") == "diagnostic":
            identifiant, titre, motifs, sortie = "diagnostic", "Diagnostic Python", (), None
            commande = [str(self.python), "-X", "utf8", "-u", "-m", "studio_tablette", "--diagnostic"]
        else:
            outil, commande, sortie = self.preparer(donnees)
            identifiant, titre, motifs = outil.identifiant, outil.titre, outil.apercus
        with self.verrou:
            self.actualiser()
            if self.active is not None:
                raise ValueError("Une analyse est en cours. Attendre sa fin ou l’arrêter.")
            if sortie is not None:
                # Les scripts créent le dossier final eux-mêmes, souvent en mode exclusif.
                sortie.parent.mkdir(parents=True, exist_ok=True)
            cle = horodatage()
            journal = self.dossier/"journaux"/f"{identifiant}_{cle}.log"
            execution = Execution(commande, self.racine, journal=journal)
            analyse = Analyse(cle, titre, identifiant, commande, sortie, motifs, execution)
            self.analyses[cle] = analyse
            self.active = cle
            execution.demarrer()
            # L’historique de cette session est borné. Les journaux et les sorties restent sur disque.
            if len(self.analyses) > 24:
                del self.analyses[next(iter(self.analyses))]
            return analyse.serialize()

    def choisir_coupe(self, donnees):
        fichier = chemin_absolu(str(donnees.get("fichier", "")), self.racine)
        try:
            numero = int(str(donnees.get("numero", "")))
        except ValueError as erreur:
            raise ValueError("Le numéro Fiji doit être un entier positif.") from erreur
        ordre = donnees.get("ordre", "little")
        if ordre not in ("auto", "little", "big"):
            raise ValueError("Ordre des octets attendu : auto, little ou big.")
        return coupe_apercu(fichier, numero, ordre, vue_poster=donnees.get("vue_poster") is True)

    def ouvrir_guidage(self, donnees):
        fichier = chemin_absolu(str(donnees.get("fichier") or self.volume), self.racine)
        if not fichier.is_file():
            raise ValueError("Choisir d’abord une image ou un volume dans l’explorateur.")
        ordre = donnees.get("ordre", "little")
        numero = int(str(donnees.get("numero", 1801)))
        if ordre not in ("auto", "little", "big") or numero < 1:
            raise ValueError("Numéro Fiji ou ordre des octets incorrect.")
        with self.verrou:
            if self.interface and self.interface.poll() is None:
                webbrowser.open("http://127.0.0.1:8765")
                return {"message": "L’interface guidée déjà ouverte a été ramenée au premier plan.",
                        "journal": str(self.journal_interface)}
            journal = self.dossier/"journaux"/f"interface_{horodatage()}.log"
            journal.parent.mkdir(parents=True, exist_ok=True)
            argv = [str(self.python), "-X", "utf8", "-u", str(self.racine/"interface_segmentation.py"),
                    "--entree", str(fichier), "--coupe", str(numero), "--ouvrir"]
            if ordre != "auto" and fichier.suffix.lower() == ".raw":
                argv.extend(("--raw-order", ordre))
            with journal.open("w", encoding="utf-8") as flux:
                self.interface = subprocess.Popen(argv, cwd=self.racine, stdout=flux, stderr=subprocess.STDOUT,
                                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.journal_interface = journal
            processus = self.interface
        try:
            # Détecte par exemple une dépendance bloquée avant l’ouverture du navigateur.
            code = processus.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            code = None
        if code not in (None, 0):
            derniere_ligne = journal.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            detail = f" · {derniere_ligne[-1]}" if derniere_ligne else ""
            raise ValueError(f"L’interface guidée s’est arrêtée ({code}){detail}. Journal : {journal}")
        return {"message": "Démarrage de l’interface guidée dans le navigateur.", "journal": str(journal)}

    def arreter_guidage(self):
        with self.verrou:
            if self.interface and self.interface.poll() is None:
                self.interface.terminate()
                return {"message": "Arrêt demandé pour l’interface guidée lancée par ce studio."}
        return {"message": "Le studio ne gère actuellement aucun serveur de guidage actif."}


def choisir_chemin(mode):
    """Dialogue natif parcourant les disques sans envoyer le RAW au navigateur."""
    if sys.platform != "win32":
        raise ValueError("Saisir le chemin dans le formulaire sur ce système.")
    if mode == "dossier":
        dialogue = "$d = New-Object System.Windows.Forms.FolderBrowserDialog; $resultat = { $d.SelectedPath }"
    else:
        filtre = ("Volumes et images (*.raw;*.tif;*.tiff;*.png;*.jpg)|*.raw;*.tif;*.tiff;*.png;*.jpg|Tous (*.*)|*.*"
                  if mode == "volume" else "Tous les fichiers (*.*)|*.*")
        dialogue = ("$d = New-Object System.Windows.Forms.OpenFileDialog; "
                    f"$d.Filter = '{filtre}'; $resultat = {{ $d.FileName }}")
    # Le script est constant. Les valeurs saisies dans les formulaires n’entrent pas dans PowerShell.
    script = ("Add-Type -AssemblyName System.Windows.Forms; "
              "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
              + dialogue + "; if ($d.ShowDialog() -eq 'OK') { & $resultat }")
    resultat = subprocess.run(["powershell.exe", "-NoProfile", "-STA", "-Command", script],
                              capture_output=True, encoding="utf-8", errors="replace", timeout=240,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if resultat.returncode:
        raise ValueError("Le dialogue Windows n’a pas abouti. Saisir le chemin directement.")
    return {"chemin": resultat.stdout.strip()}


def handler(studio):
    """Limite les routes aux ressources livrées et aux analyses de cette session."""
    class Requete(BaseHTTPRequestHandler):
        def repondre(self, donnees, status=200):
            blob = json.dumps(donnees, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(blob)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(blob)

        def fichier(self, chemin):
            if not chemin.is_file():
                return self.repondre({"erreur": "Fichier introuvable."}, 404)
            self.send_response(200)
            type_mime = {".js": "text/javascript", ".css": "text/css", ".html": "text/html",
                         ".csv": "text/plain", ".json": "text/plain", ".png": "image/png"}.get(
                chemin.suffix.lower(), mimetypes.guess_type(chemin.name)[0] or "application/octet-stream")
            if type_mime.startswith("text/"):
                type_mime += "; charset=utf-8"
            self.send_header("Content-Type", type_mime)
            self.send_header("Content-Length", str(chemin.stat().st_size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            with chemin.open("rb") as flux:
                copyfileobj(flux, self.wfile)

        def local(self):
            bases = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            origine = self.headers.get("Origin")
            return self.headers.get("Host") in bases and (origine is None or origine in {f"http://{b}" for b in bases})

        def do_GET(self):
            if not self.local():
                return self.repondre({"erreur": "L’interface est disponible sur localhost."}, 403)
            try:
                self.lire_route()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (ValueError, OSError) as erreur:
                self.repondre({"erreur": str(erreur)}, 400)
            except Exception:
                logging.exception("Route GET %s", self.path)
                self.repondre({"erreur": "Erreur du studio. Consulter le journal du serveur."}, 500)

        def lire_route(self):
            url = urlsplit(self.path)
            args = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path in FICHIERS_WEB:
                return self.fichier(WEB/FICHIERS_WEB[url.path])
            if url.path == "/api/sante":
                return self.repondre({"application": "studio_tablette", "racine": str(studio.racine)})
            if url.path == "/api/catalogue":
                return self.repondre(studio.catalogue())
            if url.path.startswith("/cdr/"):
                cible = (studio.cdr/unquote(url.path.removeprefix("/cdr/"))).resolve()
                if cible.is_relative_to(studio.cdr) and cible.suffix.lower() in DOCUMENTS_CDR:
                    return self.fichier(cible)
            if url.path in ("/api/analyse", "/api/resultat", "/api/journal"):
                with studio.verrou:
                    studio.actualiser()
                    analyse = studio.analyses.get(args.get("id"))
                    if analyse is None and url.path == "/api/analyse" and not args.get("id"):
                        analyse = studio.analyses.get(studio.active)
                        return self.repondre({"analyse": analyse.serialize() if analyse else None})
                    if analyse is None:
                        return self.repondre({"erreur": "Analyse introuvable dans cette session."}, 404)
                    if url.path == "/api/analyse":
                        return self.repondre({"analyse": analyse.serialize(int(args.get("apres", 0)))})
                    elif url.path == "/api/journal":
                        cible = analyse.execution.journal
                    else:
                        index = int(args.get("numero", -1))
                        if not 0 <= index < len(analyse.fichiers):
                            return self.repondre({"erreur": "Résultat introuvable."}, 404)
                        cible = analyse.fichiers[index]
                        if not cible.resolve().is_relative_to(analyse.sortie):
                            return self.repondre({"erreur": "Le fichier sort du dossier de résultats."}, 403)
                return self.fichier(cible)
            self.repondre({"erreur": "Page introuvable."}, 404)

        def do_POST(self):
            if not self.local() or self.headers.get("X-Studio-Session") != studio.jeton:
                return self.repondre({"erreur": "Recharger la page du studio pour retrouver la session locale."}, 403)
            try:
                taille = int(self.headers.get("Content-Length", "0"))
                if not 0 <= taille <= 128*1024 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Requête JSON de taille incorrecte.")
                donnees = json.loads(self.rfile.read(taille) or b"{}")
                if not isinstance(donnees, dict):
                    raise ValueError("Objet JSON attendu.")
                self.ecrire_route(urlsplit(self.path).path, donnees)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (ValueError, OSError, ImportError, subprocess.TimeoutExpired) as erreur:
                self.repondre({"erreur": str(erreur)}, 400)
            except Exception:
                logging.exception("Route POST %s", self.path)
                self.repondre({"erreur": "Erreur du studio. Consulter le journal du serveur."}, 500)

        def ecrire_route(self, route, donnees):
            if route == "/api/coupe":
                return self.repondre(studio.choisir_coupe(donnees))
            if route == "/api/chemin":
                return self.repondre(choisir_chemin(donnees.get("mode")))
            if route == "/api/commande":
                _, argv, sortie = studio.preparer(donnees)
                return self.repondre({"commande": commande_powershell(argv), "sortie": str(sortie)})
            if route == "/api/lancer":
                return self.repondre(studio.lancer(donnees))
            if route == "/api/guidage":
                return self.repondre(studio.ouvrir_guidage(donnees))
            if route == "/api/arreter-guidage":
                return self.repondre(studio.arreter_guidage())
            if route == "/api/ouvrir":
                analyse = studio.analyses.get(str(donnees.get("id", "")))
                dossier = analyse.sortie if analyse else studio.dossier
                if not dossier or not dossier.is_dir():
                    raise ValueError("Le dossier de résultats n’a pas encore été créé.")
                if sys.platform != "win32":
                    raise ValueError(str(dossier))
                os.startfile(dossier)
                return self.repondre({"chemin": str(dossier)})
            if route in ("/api/annuler", "/api/quitter"):
                with studio.verrou:
                    studio.actualiser()
                    if route == "/api/annuler" and studio.active:
                        studio.analyses[studio.active].execution.annuler()
                        return self.repondre({"message": "Arrêt demandé."})
                    if route == "/api/quitter" and not studio.active:
                        self.repondre({"message": "Le studio est arrêté."})
                        Thread(target=self.server.shutdown, daemon=True).start()
                        return
                raise ValueError("Arrêter le calcul actif avant de quitter." if route == "/api/quitter"
                                 else "Il n’y a aucun calcul actif.")
            self.repondre({"erreur": "Action inconnue."}, 404)

        def log_message(self, format, *args):
            # Les consultations répétées du journal ne saturent pas le fichier serveur.
            if len(args) > 1 and str(args[1]).startswith(("4", "5")):
                logging.info(format, *args)

    return Requete


def servir(racine, port, *, ouvrir):
    studio = Studio(racine)
    studio.dossier.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[
        RotatingFileHandler(studio.dossier/"serveur.log", maxBytes=256_000, backupCount=2, encoding="utf-8")
    ], format="%(asctime)s %(levelname)s %(message)s")
    url = f"http://127.0.0.1:{port}"
    try:
        serveur = ThreadingHTTPServer(("127.0.0.1", port), handler(studio))
    except OSError:
        # Un second double-clic réutilise uniquement le serveur de ce projet.
        try:
            with urlopen(f"{url}/api/sante", timeout=1) as reponse:
                sante = json.load(reponse)
        except (OSError, ValueError):
            sante = {}
        if sante != {"application": "studio_tablette", "racine": str(studio.racine)}:
            raise RuntimeError(f"Le port {port} est occupé. Relancer avec --port et un autre numéro.")
        if ouvrir:
            webbrowser.open(url)
        return
    if sys.stdout is not None:
        print(f"Studio Tablette disponible sur {url}", flush=True)
    if ouvrir:
        Timer(.3, webbrowser.open, args=(url,)).start()
    with serveur:
        try:
            serveur.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if studio.active:
                execution = studio.analyses[studio.active].execution
                execution.annuler()
                execution.attendre(8)
