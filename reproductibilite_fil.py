"""Trace la provenance des campagnes et protège leur reprise."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile


def empreinte_fichier(chemin):
    with Path(chemin).open("rb") as fichier:
        return file_digest(fichier, "sha256").hexdigest()


def identifiant(configuration):
    contenu = json.dumps(configuration, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(contenu.encode("utf-8")).hexdigest()


VERSIONS = ("numpy", "scipy", "scikit-image", "Pillow", "tifffile", "imageio",
            "networkx", "lazy-loader", "packaging")
MODULES = ("continuite_contours.py", "detection_tablette.py", "essai_comparaison_andrew.py",
           "comparer_pretraitements.py", "fil_unique.py", "profil_spirale.py", "reproductibilite_fil.py",
           "segmentation_guidee.py", "suivi_couches.py", "suivi_intercoupes.py",
           "tester_fil_unique_volume.py", "volume_raw.py")


def provenance_campagne(raw):
    source = Path(raw).resolve()
    info = Path(str(source)+".info")
    racine = Path(__file__).resolve().parent
    stat = source.stat()
    empreinte = empreinte_fichier(source)
    apres = source.stat()
    if (stat.st_mtime_ns, stat.st_size) != (apres.st_mtime_ns, apres.st_size):
        raise ValueError("Le RAW a changé pendant le calcul de son empreinte.")
    return {"source": {"octets": stat.st_size, "sha256": empreinte,
                       "info_sha256": empreinte_fichier(info) if info.is_file() else None},
            "code_sha256": {nom: empreinte_fichier(racine/nom) for nom in MODULES},
            "environnement": {"python": platform.python_version(), "plateforme": platform.platform(),
                              "architecture": platform.machine(),
                              "dependances": {paquet: version(paquet) for paquet in VERSIONS}}}


@contextmanager
def ecriture_atomique(destination, newline=None):
    """Publie un fichier complet en un renommage sur le même volume."""
    destination = Path(destination)
    temporaire = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline=newline, delete=False,
                                dir=destination.parent, prefix=f".{destination.name}.") as fichier:
            temporaire = Path(fichier.name)
            yield fichier
        temporaire.replace(destination)
    finally:
        if temporaire is not None:
            temporaire.unlink(missing_ok=True)


def enregistrer_json(destination, donnees):
    with ecriture_atomique(destination) as fichier:
        json.dump(donnees, fichier, ensure_ascii=False, indent=2)
        fichier.write("\n")


@contextmanager
def verrou_campagne(racine):
    """Un calcul par dossier. Le système libère le verrou même après un arrêt."""
    with (Path(racine)/".campagne.lock").open("a+b") as fichier:
        if platform.system() == "Windows":
            import msvcrt
            fichier.seek(0)
            try:
                msvcrt.locking(fichier.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as erreur:
                raise ValueError("Une campagne utilise déjà ce dossier.") from erreur
        else:
            import fcntl
            try:
                fcntl.flock(fichier.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as erreur:
                raise ValueError("Une campagne utilise déjà ce dossier.") from erreur
        yield
