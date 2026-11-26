"""Point d’entrée commun au lanceur Windows et au débogage en console."""

from argparse import ArgumentParser
import importlib
from pathlib import Path
import platform
import sys
import traceback

from . import __version__


RACINE = Path(__file__).resolve().parents[1]


def diagnostic():
    """Teste les imports réels, y compris les extensions natives utilisées."""
    print(f"Studio Tablette {__version__}")
    print(f"Projet : {RACINE}")
    print(f"Python : {sys.executable} ({platform.python_version()})")
    modules = ("tkinter", "numpy", "PIL.Image", "scipy.ndimage", "skimage.morphology", "tifffile", "matplotlib")
    erreurs = []
    for nom in modules:
        try:
            importlib.import_module(nom)
        except Exception as erreur:
            erreurs.append(nom)
            print(f"ÉCHEC {nom} : {type(erreur).__name__} — {erreur}")
        else:
            print(f"OK    {nom}")
    try:
        importlib.import_module("torch")
    except Exception as erreur:
        print(f"OPTION U-Net indisponible : {type(erreur).__name__} — {erreur}")
    else:
        print("OK    torch (option U-Net)")
    return int(bool(erreurs))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8775, help="Port de l’interface locale")
    parser.add_argument("--sans-navigateur", action="store_true", help="Démarrer le serveur seul")
    parser.add_argument("--web", action="store_true", help="Utiliser l’ancienne interface navigateur")
    parser.add_argument("--diagnostic", action="store_true", help="Tester les dépendances scientifiques")
    options = parser.parse_args()
    if options.diagnostic:
        return diagnostic()
    if not 1 <= options.port <= 65535:
        parser.error("Le port doit être compris entre 1 et 65535.")

    if options.web or options.sans_navigateur:
        from .serveur import servir
        servir(RACINE, options.port, ouvrir=not options.sans_navigateur)
    else:
        from .bureau import lancer
        lancer(RACINE)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        # pythonw n’a pas de console. Conserver la trace et afficher le chemin
        # du journal aide à diagnostiquer un échec dès le double-clic.
        if sys.stderr is not None:
            raise
        dossier = RACINE/"output/studio_tablette"
        dossier.mkdir(parents=True, exist_ok=True)
        rapport = dossier/"demarrage_erreur.log"
        rapport.write_text(traceback.format_exc(), encoding="utf-8")
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, f"Studio Tablette n’a pas démarré.\n\nJournal : {rapport}",
                                             "Studio Tablette", 0x10)
        raise SystemExit(1)
