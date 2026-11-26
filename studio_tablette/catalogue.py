"""Décrit les formulaires du studio et prépare les commandes des moteurs Python.

Pour ajouter une analyse, déclarer un Outil à la fin de ce fichier. Champ indique
ce que le formulaire affiche et comment chaque valeur devient un argument de la
commande. Le moteur doit accepter ces arguments en ligne de commande. Le
catalogue n'importe pas les bibliothèques scientifiques des moteurs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
from pathlib import Path
import re


@dataclass(frozen=True)
class Champ:
    nom: str
    libelle: str
    defaut: str | bool = ""
    type: str = "texte"
    options: tuple[str, ...] = ()
    aide: str = ""
    obligatoire: bool = True
    multiple: bool = False
    argument: str | None = None  # None correspond à un argument positionnel.
    minimum: float | None = None
    maximum: float | None = None
    actif_si: tuple[str, str] | None = None
    extensions: tuple[str, ...] = ()
    virtuel: bool = False  # Pilote le formulaire, sans équivalent dans la commande.

    def convertir(self, valeur: object, racine: Path) -> list[str]:
        """Valide une saisie et rend les arguments en gardant les chemins intacts."""
        if self.type == "booleen":
            # StringVar Tk et BooleanVar ne renvoient pas le même type.
            simple = str(valeur).strip().lower()
            if simple in ("true", "1", "oui"):
                return [self.argument] if self.argument else []
            if simple in ("false", "0", "non", "", "none"):
                return []
            raise ValueError(f"{self.libelle} : valeur oui ou non attendue.")

        saisie = "" if valeur is None else str(valeur).strip()
        if not saisie:
            if self.obligatoire:
                raise ValueError(f"{self.libelle} : renseigner ce champ.")
            return []

        if self.multiple and self.type in ("dossier", "chemin"):
            # Les espaces font partie d'un chemin. Une ligne par chemin autorise
            # également un point-virgule dans un nom de fichier.
            morceaux = saisie.splitlines() if "\n" in saisie else saisie.split(";")
            valeurs = [partie.strip() for partie in morceaux if partie.strip()]
        elif self.multiple and self.type == "flottant":
            valeurs = re.findall(r"[^;\s]+", saisie)
        elif self.multiple:
            valeurs = re.findall(r"[^,;\s]+", saisie)
        else:
            valeurs = [saisie]
        if not valeurs:
            raise ValueError(f"{self.libelle} : renseigner au moins une valeur.")
        arguments = [self._convertir_une_valeur(partie, racine) for partie in valeurs]
        if self.virtuel:
            return []
        return [self.argument, *arguments] if self.argument else arguments

    def _convertir_une_valeur(self, valeur: str, racine: Path) -> str:
        if self.type in ("chemin", "dossier"):
            return self._convertir_chemin(valeur, racine)
        if self.type == "choix" and valeur not in self.options:
            raise ValueError(f"{self.libelle} : choisir parmi {', '.join(self.options)}.")
        if self.type in ("entier", "flottant"):
            try:
                texte = valeur.replace(",", ".")
                nombre = int(texte) if self.type == "entier" else float(texte)
                if not math.isfinite(nombre):
                    raise ValueError
            except (ValueError, OverflowError) as erreur:
                attendu = "un entier" if self.type == "entier" else "un nombre fini"
                raise ValueError(f"{self.libelle} : {attendu} attendu.") from erreur
            if self.minimum is not None and nombre < self.minimum:
                raise ValueError(f"{self.libelle} : valeur minimale {self.minimum:g}.")
            if self.maximum is not None and nombre > self.maximum:
                raise ValueError(f"{self.libelle} : valeur maximale {self.maximum:g}.")
            return str(nombre)
        return valeur

    def _convertir_chemin(self, valeur: str, racine: Path) -> str:
        chemin = chemin_absolu(valeur, racine)
        if self.nom == "sortie":
            if chemin.exists() and not chemin.is_dir():
                raise ValueError(f"{self.libelle} : un fichier occupe ce chemin.")
            return str(chemin)
        if self.type == "dossier":
            if not chemin.is_dir():
                raise ValueError(f"{self.libelle} : dossier introuvable ({chemin}).")
            return str(chemin)
        if not chemin.is_file():
            raise ValueError(f"{self.libelle} : fichier introuvable ({chemin}).")
        if self.extensions and chemin.suffix.lower() not in self.extensions:
            raise ValueError(f"{self.libelle} : extensions acceptées {', '.join(self.extensions)}.")
        if chemin.suffix.lower() == ".raw" and not Path(str(chemin) + ".info").is_file():
            raise ValueError(f"{self.libelle} : le fichier descriptif {chemin.name}.info doit accompagner le RAW.")
        return str(chemin)


def chemin_absolu(valeur: str | Path, racine: Path) -> Path:
    """Les chemins relatifs sont toujours interprétés depuis la racine du projet."""
    try:
        chemin = Path(str(valeur).strip().strip('"')).expanduser()
        return (Path(racine) / chemin).resolve()
    except (OSError, RuntimeError, ValueError) as erreur:
        raise ValueError(f"Chemin illisible : {valeur}.") from erreur


@dataclass(frozen=True)
class Outil:
    identifiant: str
    titre: str
    categorie: str
    description: str
    script: str
    champs: tuple[Champ, ...]
    arguments: tuple[str, ...] = ()
    apercus: tuple[str, ...] = ()
    apprentissage: bool = False
    fichier_sortie: str | None = None

    def commande(self, python: Path, racine: Path, valeurs: Mapping[str, object]) -> list[str]:
        """Produit une liste d'arguments à passer directement à subprocess."""
        script = chemin_absolu(self.script, racine)
        if not script.is_file():
            raise ValueError(f"Script du projet introuvable : {script}.")
        options = {champ.nom: valeurs.get(champ.nom, champ.defaut) for champ in self.champs}
        arguments = [str(python), "-X", "utf8", "-u", str(script), *self.arguments]
        parametres = {}
        for champ in self.champs:
            if champ.actif_si:
                cle, attendu = champ.actif_si
                if options.get(cle) != attendu:
                    continue
            convertis = champ.convertir(options[champ.nom], racine)
            parametres[champ.nom] = convertis[1:] if champ.argument else convertis
            if champ.nom == "sortie" and self.fichier_sortie:
                # L'application ouvre toujours un dossier de résultats. Ce moteur
                # prend directement le chemin de son TIFF dans ce dossier.
                convertis[-1] = str(Path(convertis[-1]) / self.fichier_sortie)
            arguments.extend(convertis)
        self._verifier_reglages(parametres, options)
        return arguments

    def _verifier_reglages(self, args: dict[str, list[str]], options: Mapping[str, object]) -> None:
        """Contrôles combinés de l'interface. Chaque moteur valide ensuite ses entrées."""
        sortie = Path(args["sortie"][0])
        reprise = self.identifiant == "campagne" and (
            str(options.get("reprendre")).strip().lower() in ("true", "1", "oui"))
        if sortie.exists() and not reprise:
            raise ValueError("Le dossier des résultats existe déjà. Choisir un nouveau nom pour cet essai.")
        if self.identifiant == "fil_unique":
            echelles = [float(valeur) for valeur in args["echelles"]]
            if min(echelles) <= 0 or len(echelles) != len(set(echelles)):
                raise ValueError("Indiquer des échelles positives et distinctes.")
            if options["filtre"] == "frangi":
                if any(not valeur.is_integer() for valeur in echelles):
                    raise ValueError("Frangi attend des échelles entières, par exemple 2 5.")
                if min(float(args["beta"][0]), float(args["c"][0])) <= 0:
                    raise ValueError("Les paramètres bêta et c doivent être strictement positifs.")
            if int(args["moyenne_z"][0]) and Path(args["raw"][0]).suffix.lower() != ".raw":
                raise ValueError("La moyenne en Z nécessite un volume RAW.")
        if self.identifiant == "suivre_z" and args["ancre"][0] in args["coupes"]:
            raise ValueError("Retirer la coupe d’ancrage de la liste des cibles.")
        if self.identifiant == "mesurer_fils":
            noms = [Path(dossier).name for dossier in args["fils"]]
            if len(noms) != len(set(noms)):
                raise ValueError("Les dossiers de fil doivent avoir des noms distincts.")
        if self.identifiant == "extraire_substack" and int(args["debut"][0]) > int(args["fin"][0]):
            raise ValueError("La coupe de fin doit être supérieure ou égale à celle de début.")


RAW = Champ("raw", "Volume RAW", "0030_9-0569/0030_9-0569.raw", "chemin",
            aide="Le fichier .raw.info doit être dans le même dossier.", extensions=(".raw",))
ORDRE = Champ("ordre", "Ordre des octets", "little", "choix", ("little", "big"), argument="--ordre")
SORTIE = Champ("sortie", "Dossier des résultats", type="dossier", argument="--sortie",
               aide="Un nouveau dossier permet de conserver les essais précédents.")
ROI_KING = "resultats_protocole/king/coordonnees_reference_xy_raw.csv"
TRAVAILLEURS = Champ("travailleurs", "Calculs parallèles", "1", "choix", ("1", "2", "3"),
                     argument="--travailleurs")
MOYENNE_Z = Champ("moyenne_z", "Rayon de moyenne en Z", "0", "entier", minimum=0,
                  argument="--moyenne-z", aide="Nombre de coupes voisines de chaque côté.")
MOYENNE_TANGENTE = Champ("moyenne_tangente", "Rayon tangent en pixels", "0", "flottant",
                         minimum=0, maximum=100, argument="--moyenne-tangente")
STRATEGIE = Champ("strategie", "Géométrie du fil", "robuste", "choix",
                 ("historique", "robuste", "multifenetre"), argument="--strategie-fil")


def coupes(defaut: str, *, obligatoire: bool = True, libelle: str = "Coupes Fiji") -> Champ:
    return Champ("coupes", libelle, defaut, "entier", minimum=1, multiple=True,
                 obligatoire=obligatoire, argument="--coupes",
                 aide="Écrire les numéros Fiji séparés par des espaces.")


def reference_king(argument: str, libelle: str = "Profil de King recalé") -> Champ:
    return Champ("profil", libelle, ROI_KING, "chemin", argument=argument,
                 aide="Points ordonnés dans le repère RAW.", extensions=(".csv",))


OUTILS = (
    Outil("fil_unique", "Reconstruire un fil unique", "Segmentation",
          "Calcule une polyligne ouverte par coupe et produit un squelette, une image de contrôle et les mesures.",
          "segmentation_automatique.py", (
              replace(RAW, libelle="Volume RAW ou image",
                      extensions=(".raw", ".tif", ".tiff", ".png", ".jpg", ".jpeg")),
              replace(ORDRE, argument="--raw-order"), coupes("1801"),
              Champ("filtre", "Filtre", "sato", "choix", ("sato", "frangi"), argument="--filtre"),
              Champ("echelles", "Échelles en pixels", "2 5", "flottant", multiple=True, minimum=0,
                    argument="--echelles", aide="Une valeur par échelle. Pour Frangi, utiliser des entiers."),
              Champ("beta", "Bêta de Frangi", "0.5", "flottant", minimum=0, argument="--beta-frangi",
                    actif_si=("filtre", "frangi")),
              Champ("c", "Paramètre c de Frangi", "0.01", "flottant", minimum=0, argument="--c-frangi",
                    actif_si=("filtre", "frangi")),
              STRATEGIE, MOYENNE_Z, MOYENNE_TANGENTE,
              Champ("controle", "Contrôler les plis et les coupes voisines", True, "booleen",
                    argument="--controle-plis"),
              Champ("modele", "Poids U-Net facultatifs", type="chemin", obligatoire=False,
                    argument="--modele-unet", aide="Le guidage par réseau est expérimental."),
              SORTIE,
          ), arguments=("--protocole-commun",),
          apercus=("**/fiabilite_fil_unique.png", "**/squelette_fil_unique.png")),
    Outil("parametres_frangi", "Explorer les paramètres de Frangi", "Filtres",
          "Teste les groupes d’échelles, bêta et c, puis exporte la grille de sensibilité.",
          "protocole_filtres.py", (RAW, ORDRE,
              Champ("coupe", "Coupe Fiji", "1324", "entier", minimum=1, argument="--coupe"), SORTIE)),
    Outil("morphologie", "Observer l’effet de la morphologie", "Filtres",
          "Compare les masques et les squelettes avant et après ouverture et remplissage.",
          "evaluer_morphologie_protocole.py", (RAW, ORDRE, coupes("1324 400 1000 1600 2200"), SORTIE),
          apercus=("**/avant_apres.png",)),
    Outil("comparer_filtres", "Comparer Sato et Frangi", "Filtres",
          "Les deux filtres reçoivent la même image préparée. Le banc mesure la géométrie et les temps de calcul.",
          "evaluer_configurations_fil_projet.py", (
              RAW, ORDRE, coupes("400 1000 1324 1600 1801 2200"),
              reference_king("--reference-poster-raw"), TRAVAILLEURS, SORTIE,
          ), apercus=("*.png",)),
    Outil("comparer_geometries", "Comparer les géométries du fil", "Segmentation",
          "Compare le suivi robuste à la méthode multifenêtre sur les mêmes coupes.",
          "evaluer_fil_multifenetre.py", (
              RAW, ORDRE, coupes("1577 1578 1579 1599 1600 1601 1801 2200"),
              reference_king("--reference-king"), replace(MOYENNE_Z, argument="--rayon-z"),
              replace(MOYENNE_TANGENTE, argument="--rayon-tangente"),
              replace(TRAVAILLEURS, argument="--processus"), SORTIE,
          ), apercus=("*.png",)),
    Outil("mesurer_king", "Mesurer les squelettes contre King", "Validation",
          "Numérise le poster ou utilise un fichier de points fourni, puis mesure la proximité des squelettes.",
          "evaluer_profils_king.py", (
              RAW, ORDRE,
              Champ("origine", "Source du profil", "poster", "choix", ("poster", "coordonnées"), virtuel=True),
              Champ("poster", "Image du poster", "resultats_andrew_1800/reference_andrew_fig19.jpg",
                    "chemin", argument="--poster", actif_si=("origine", "poster")),
              Champ("profils", "Fichier des profils", ROI_KING, "chemin", extensions=(".csv", ".npz"),
                    argument="--profils", actif_si=("origine", "coordonnées")),
              Champ("repere", "Repère des points", "raw", "choix", ("raw", "vue_king"),
                    argument="--repere", actif_si=("origine", "coordonnées")),
              Champ("complements", "Inclure les variantes complémentaires", True, "booleen",
                    argument="--analyses-complementaires"), SORTIE,
          )),
    Outil("mesurer_fils", "Mesurer les fils exportés", "Validation",
          "Compare des squelettes PNG produits par le suivi automatique à des profils de référence.",
          "evaluer_fils_exportes.py", (
              RAW, ORDRE,
              Champ("profils", "Fichier des profils", ROI_KING, "chemin", argument="--profils",
                    extensions=(".csv", ".npz")),
              Champ("fils", "Dossiers des fils", type="dossier", argument="--fils", multiple=True,
                    aide="Racines des calculs contenant les sous-dossiers coupe_XXXXX. Séparer les chemins par ;"),
              Champ("origine", "Origine du profil", "poster_king", "choix", ("poster_king", "manuelle"),
                    argument="--origine-reference"), SORTIE,
          )),
    Outil("suivre_z", "Propager un fil en Z", "Segmentation",
          "Propage un profil d’ancrage entre coupes et vérifie le retour vers l’ancre.",
          "suivre_fil_en_z.py", (
              RAW, ORDRE, reference_king("--profil", "CSV du profil d’ancrage"),
              Champ("ancre", "Coupe Fiji d’ancrage", "1801", "entier", minimum=1, argument="--ancre"),
              coupes("1795 1807 1817", libelle="Coupes Fiji à atteindre"),
              Champ("pas_z", "Pas entre coupes", "2", "entier", minimum=1, argument="--pas-z"),
              Champ("lissage", "Rayon de lissage de l’ancre", "2", "flottant", minimum=0, maximum=100,
                    argument="--rayon-lissage-ancre"), SORTIE,
          ), apercus=("**/fiabilite_fil_unique.png",)),
    Outil("campagne", "Lancer une campagne sur le volume", "Segmentation",
          "Mesure la qualité géométrique sur un lot de coupes. Les coupes explicites remplacent l’échantillonnage.",
          "tester_fil_unique_volume.py", (
              RAW, ORDRE, coupes("", obligatoire=False, libelle="Coupes Fiji explicites"),
              Champ("nombre", "Nombre de coupes espacées", "60", "entier", minimum=1, argument="--nombre"),
              TRAVAILLEURS, replace(MOYENNE_Z, defaut="3"), replace(MOYENNE_TANGENTE, defaut="18"),
              replace(STRATEGIE, defaut="historique", options=("historique", "robuste")),
              Champ("reprendre", "Reprendre la campagne choisie", False, "booleen", argument="--reprendre"),
              SORTIE,
          ), apercus=("*.png",)),
    Outil("chronometrer", "Chronométrer les filtres", "Filtres",
          "Mesure la durée de filtrage et les temps du protocole commun.",
          "mesurer_temps_protocole.py", (RAW, ORDRE,
              Champ("repetitions", "Répétitions", "3", "entier", minimum=1, argument="--repetitions"), SORTIE)),
    Outil("extraire_substack", "Extraire un sous-volume TIFF", "Validation",
          "Exporte un intervalle inclusif de coupes en TIFF ImageJ 16 bits et vérifie les pixels relus.",
          "extraire_substack.py", (RAW, replace(ORDRE, argument="--raw-order"),
              Champ("debut", "Première coupe Fiji", "2190", "entier", minimum=1, argument="--debut"),
              Champ("fin", "Dernière coupe Fiji", "2210", "entier", minimum=1, argument="--fin"), SORTIE),
          fichier_sortie="sous_volume.tif"),
    Outil("exporter_annotations", "Préparer les coupes pour Fiji", "Validation",
          "Exporte les TIFF d’annotation manuelle et le manifeste des coupes à vérifier.",
          "preparer_references_profils.py", (RAW, ORDRE, coupes("400 1000 1324 1578 1600 1801 2200"), SORTIE),
          arguments=("exporter",)),
    Outil("assembler_annotations", "Assembler les tracés validés", "Validation",
          "Assemble les contours corrigés dans un CSV de référence.",
          "preparer_references_profils.py", (Champ("paquet", "Dossier des annotations", type="dossier"), SORTIE),
          arguments=("assembler",)),
    Outil("entrainer_unet", "Entraîner le U-Net synthétique", "Apprentissage",
          "Entraîne un prototype sur des feuilles synthétiques. Les résultats de test portent sur le synthétique.",
          "unet_plis.py", (
              Champ("iterations", "Itérations", "240", "entier", minimum=1, argument="--iterations"),
              Champ("graine", "Graine", "413", "entier", minimum=0, argument="--graine"),
              Champ("spirales", "Générer seulement des spirales", False, "booleen",
                    argument="--spirales-seules"), SORTIE,
          ), arguments=("synthetique",), apercus=("*.png",), apprentissage=True),
    Outil("predire_unet", "Appliquer les poids U-Net", "Apprentissage",
          "Visualise les réponses d’un modèle sur des coupes issues d’une campagne.",
          "unet_plis.py", (
              Champ("modele", "Poids du modèle", type="chemin"),
              Champ("campagne", "Dossier de la campagne", type="dossier"),
              Champ("nombre", "Nombre de coupes", "8", "entier", minimum=1, argument="--nombre"), SORTIE,
          ), arguments=("predire",), apercus=("*.png",), apprentissage=True),
)
