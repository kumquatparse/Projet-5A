"""Lancer un script du projet hors du fil d’affichage et journaliser son exécution.

Tkinter ne doit être manipulé que depuis le fil principal. Le contrôleur
récupère les événements de ce module depuis un rappel périodique de Tkinter.
Les scripts d’analyse restent des programmes autonomes, utilisables aussi
depuis PowerShell.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time
import traceback
from typing import Literal, TextIO
from uuid import uuid4


TypeEvenement = Literal["stdout", "stderr", "information", "erreur", "fin"]


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _LimitesWindows(ctypes.Structure):
        """Structure JOBOBJECT_EXTENDED_LIMIT_INFORMATION de Windows."""

        class _LimitesDeBase(ctypes.Structure):
            _fields_ = [
                ("temps_processus", ctypes.c_int64), ("temps_groupe", ctypes.c_int64),
                ("options", wintypes.DWORD),
                ("jeu_travail_min", ctypes.c_size_t), ("jeu_travail_max", ctypes.c_size_t),
                ("nombre_processus", wintypes.DWORD), ("affinite", ctypes.c_size_t),
                ("priorite", wintypes.DWORD), ("ordonnancement", wintypes.DWORD),
            ]

        _fields_ = [
            ("base", _LimitesDeBase), ("compteurs_entrees_sorties", ctypes.c_uint64 * 6),
            ("memoire_processus", ctypes.c_size_t), ("memoire_groupe", ctypes.c_size_t),
            ("pic_processus", ctypes.c_size_t), ("pic_groupe", ctypes.c_size_t),
        ]

    _win32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _win32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _win32.CreateJobObjectW.restype = wintypes.HANDLE
    _win32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _win32.SetInformationJobObject.restype = wintypes.BOOL
    _win32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _win32.OpenProcess.restype = wintypes.HANDLE
    _win32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _win32.AssignProcessToJobObject.restype = wintypes.BOOL
    _win32.CloseHandle.argtypes = [wintypes.HANDLE]
    _win32.CloseHandle.restype = wintypes.BOOL
    _win32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _win32.TerminateJobObject.restype = wintypes.BOOL
    _win32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                 wintypes.DWORD, ctypes.c_void_p]
    _win32.QueryInformationJobObject.restype = wintypes.BOOL

    class _ComptabiliteWindows(ctypes.Structure):
        _fields_ = [("temps", ctypes.c_int64 * 4), ("defauts_page", wintypes.DWORD),
                    ("total", wintypes.DWORD), ("actifs", wintypes.DWORD),
                    ("termines", wintypes.DWORD)]


class _GroupeWindows:
    """Job Object privé dont la fermeture arrête les membres et descendants."""

    def __init__(self, pid: int) -> None:
        self._groupe = _win32.CreateJobObjectW(None, None)
        if not self._groupe:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limites = _LimitesWindows()
            limites.base.options = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not _win32.SetInformationJobObject(self._groupe, 9, ctypes.byref(limites), ctypes.sizeof(limites)):
                raise ctypes.WinError(ctypes.get_last_error())
            # PROCESS_SET_QUOTA et PROCESS_TERMINATE sont les seuls droits
            # nécessaires pour affecter à notre groupe le PID que nous lançons.
            processus = _win32.OpenProcess(0x100 | 0x001, False, pid)
            if not processus:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if not _win32.AssignProcessToJobObject(self._groupe, processus):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                _win32.CloseHandle(processus)
        except OSError:
            self.fermer()
            raise

    def fermer(self) -> None:
        if self._groupe:
            try:
                # CloseHandle seul demande l’arrêt de façon asynchrone. Attendre
                # les descendants évite de signaler la fin alors qu’un travailleur
                # conserve encore un verrou sur son dossier ou ses sorties.
                _win32.TerminateJobObject(self._groupe, 1)
                limite = time.monotonic() + 4
                while time.monotonic() < limite:
                    compteurs = _ComptabiliteWindows()
                    if not _win32.QueryInformationJobObject(self._groupe, 1, ctypes.byref(compteurs),
                                                           ctypes.sizeof(compteurs), None):
                        break
                    if compteurs.actifs == 0:
                        break
                    time.sleep(0.02)
            finally:
                _win32.CloseHandle(self._groupe)
                self._groupe = None


@dataclass(frozen=True)
class Evenement:
    """Message destiné à l’interface. L’événement final porte l’état du calcul."""

    type: TypeEvenement
    texte: str = ""
    code: int | None = None
    annule: bool = False


class Execution:
    """Une exécution, une file de messages et un journal UTF-8."""

    def __init__(
        self,
        commande: Sequence[str],
        cwd: Path,
        journal: Path | None = None,
        *,
        environnement: Mapping[str, str] | None = None,
    ) -> None:
        if isinstance(commande, str) or not commande:
            raise ValueError("Fournir une liste d’arguments avec le programme à lancer.")
        self.commande = tuple(os.fspath(argument) for argument in commande)
        self.cwd = Path(cwd).resolve()
        if journal is None:
            horodatage = datetime.now().strftime("%Y%m%d-%H%M%S")
            journal = Path("output/studio_tablette/journaux") / f"{horodatage}-{uuid4().hex[:8]}.log"
        self.journal = (self.cwd / journal).resolve()
        self.evenements: queue.Queue[Evenement] = queue.Queue()
        self._environnement = os.environ.copy()
        self._environnement.update({"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
        if environnement:
            self._environnement.update(environnement)

        self._demande_annulation = threading.Event()
        self._verrou_journal = threading.Lock()
        self._journal_indisponible = False
        self._terminee = False
        self._fil: threading.Thread | None = None

    @property
    def actif(self) -> bool:
        return self._fil is not None and self._fil.is_alive()

    def demarrer(self) -> None:
        """Appeler une fois depuis l’interface. La création du processus est asynchrone."""
        if self._fil is not None:
            raise RuntimeError("Créer une nouvelle exécution pour relancer ce calcul.")
        self._fil = threading.Thread(target=self._executer, name="analyse-studio", daemon=True)
        self._fil.start()

    def annuler(self) -> None:
        """Demander l’arrêt sans bloquer l’interface pendant la fermeture du processus."""
        self._demande_annulation.set()

    def attendre(self, delai: float | None = None) -> bool:
        """Attendre la fin depuis un test ou un autre fil de travail."""
        if self._fil is not None:
            self._fil.join(delai)
        return not self.actif

    def _emettre(self, evenement: Evenement, journal: TextIO | None) -> None:
        # Les deux lecteurs peuvent écrire simultanément. Le verrou garde
        # l’ordre du journal et de la file cohérent avec les messages reçus.
        with self._verrou_journal:
            if self._terminee:
                return
            if journal is not None and not self._journal_indisponible:
                try:
                    journal.write(f"[{evenement.type}] {evenement.texte}\n")
                    journal.flush()
                except OSError as exc:
                    self._journal_indisponible = True
                    self.evenements.put(Evenement("erreur", f"Écriture du journal interrompue : {exc}"))
            self.evenements.put(evenement)
            self._terminee = evenement.type == "fin"

    def _lire_sortie(self, flux: TextIO, type_message: TypeEvenement, journal: TextIO) -> None:
        # Un lecteur par flux évite qu’un script bloqué sur stderr attende
        # pendant que le processus parent tente de lire uniquement stdout.
        try:
            with flux:
                for ligne in flux:
                    self._emettre(Evenement(type_message, ligne.rstrip("\r\n")), journal)
        except (OSError, ValueError) as exc:
            self._emettre(Evenement("erreur", f"Lecture de {type_message} interrompue : {exc}"), journal)

    def _arreter(
        self, processus: subprocess.Popen[str], journal: TextIO, groupe: _GroupeWindows | None,
    ) -> None:
        try:
            if groupe is not None:
                groupe.fermer()
            elif processus.poll() is None and os.name == "nt":
                # Repli si Windows refuse le groupe dédié. /T inclut les
                # descendants du PID, sans recherche dans le PATH du projet.
                racine_windows = Path(os.environ.get("SystemRoot", r"C:\Windows"))
                resultat = subprocess.run(
                    [str(racine_windows / "System32/taskkill.exe"), "/PID", str(processus.pid), "/T", "/F"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=4,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    check=False,
                )
                if resultat.returncode and processus.poll() is None:
                    self._emettre(Evenement("erreur", "Arrêt de l’arbre refusé. Arrêt du processus principal."), journal)
            elif processus.poll() is None:
                # Hors Windows, la session créée au lancement isole le groupe
                # de processus de l’interface et des autres calculs.
                os.killpg(processus.pid, signal.SIGKILL)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self._emettre(Evenement("erreur", f"Arrêt de l’arbre interrompu : {exc}"), journal)

        try:
            if processus.poll() is None:
                processus.kill()
            processus.wait(timeout=4)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self._emettre(Evenement("erreur", f"Arrêt du processus principal interrompu : {exc}"), journal)

    def _lancer(self, journal: TextIO) -> tuple[int | None, bool]:
        if self._demande_annulation.is_set():
            return None, True
        options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        processus = subprocess.Popen(
            self.commande,
            cwd=self.cwd,
            env=self._environnement,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            **options,
        )
        groupe = None
        if os.name == "nt":
            try:
                groupe = _GroupeWindows(processus.pid)
            except OSError as exc:
                if processus.poll() is None:
                    self._emettre(Evenement("information", f"Groupe Windows indisponible : {exc}"), journal)

        assert processus.stdout is not None and processus.stderr is not None
        lecteurs = [
            threading.Thread(target=self._lire_sortie, args=(flux, type_message, journal), daemon=True)
            for flux, type_message in ((processus.stdout, "stdout"), (processus.stderr, "stderr"))
        ]
        annule = False
        try:
            for lecteur in lecteurs:
                lecteur.start()
            while processus.poll() is None:
                if self._demande_annulation.wait(0.1):
                    annule = True
                    self._emettre(Evenement("information", "Arrêt demandé."), journal)
                    self._arreter(processus, journal, groupe)
                    break
        finally:
            if not annule and processus.poll() is None:
                self._arreter(processus, journal, groupe)
            if groupe is not None:
                # Libère le groupe et ferme les éventuels travailleurs
                # encore rattachés avant d’attendre la fin des lecteurs.
                groupe.fermer()

        # Normalement, les lecteurs sortent dès la fermeture des pipes du
        # processus. Un descendant qui garde un pipe ouvert ne doit pas
        # empêcher l’interface de retrouver ses commandes.
        limite = time.monotonic() + 2
        for lecteur in lecteurs:
            lecteur.join(max(0, limite - time.monotonic()))
        if any(lecteur.is_alive() for lecteur in lecteurs):
            self._emettre(Evenement("erreur", "Un flux reste ouvert. Lecture du journal arrêtée après le délai."), journal)
        return processus.poll(), annule

    def _executer(self) -> None:
        try:
            self.journal.parent.mkdir(parents=True, exist_ok=True)
            # Un journal existant peut être le résultat d’un autre calcul.
            with self.journal.open("x", encoding="utf-8", buffering=1) as journal:
                self._emettre(Evenement("information", f"Début {datetime.now().astimezone().isoformat(timespec='seconds')}"), journal)
                self._emettre(Evenement("information", f"Dossier de travail {self.cwd}"), journal)
                self._emettre(Evenement("information", f"Arguments JSON {json.dumps(self.commande, ensure_ascii=False)}"), journal)
                try:
                    code, annule = self._lancer(journal)
                except Exception as exc:
                    # À la frontière du thread, garder la trace complète dans
                    # le journal et toujours signaler la fin au contrôleur.
                    journal.write(traceback.format_exc())
                    self._emettre(Evenement("erreur", f"Exécution interrompue : {exc}"), journal)
                    self._emettre(Evenement("fin", "Échec de l’exécution."), journal)
                else:
                    texte = "Analyse annulée." if annule else f"Analyse terminée avec le code {code}."
                    self._emettre(Evenement("fin", texte, code=code, annule=annule), journal)
        except OSError as exc:
            self._emettre(Evenement("erreur", f"Journal indisponible ({self.journal}) : {exc}"), None)
            self._emettre(Evenement("fin", "Impossible de produire le journal de calcul."), None)
