"""Lecture seule d'un volume RAW, coupe par coupe, avec description .raw.info."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np


def lire_description(chemin: Path) -> dict:
    chemin = Path(chemin)
    info = Path(str(chemin)+".info")
    if not info.is_file():
        return {}
    texte = info.read_text(encoding="utf-8", errors="replace")
    dimensions = {axe.upper(): int(valeur) for axe, valeur in re.findall(
        r"\bNUM_([XYZ])\s*=\s*(\d+)", texte, flags=re.IGNORECASE
    )}
    resultat = {"fichier_description": str(info.resolve())}
    if all(axe in dimensions for axe in "XYZ"):
        resultat["forme_z_y_x"] = tuple(dimensions[axe] for axe in "ZYX")
    format_trouve = re.search(r"DATA\s+FORMAT\s*:\s*(U?INT(?:8|16|32|64)|FLOAT(?:32|64))\b",
                             texte, flags=re.IGNORECASE)
    if format_trouve:
        resultat["type_pixels"] = format_trouve[1].lower()
    ordre = re.search(r"BYTEORDER\s*=\s*(\w+)", texte, flags=re.IGNORECASE)
    if ordre:
        valeur = ordre[1].upper()
        if valeur in ("LOWBYTEFIRST", "LITTLE", "LITTLE_ENDIAN"):
            resultat["ordre_octets"] = "little"
        elif valeur in ("HIGHBYTEFIRST", "BIG", "BIG_ENDIAN"):
            resultat["ordre_octets"] = "big"
        else:
            raise ValueError(f"Ordre des octets non reconnu dans {info} : {valeur}")
    return resultat


class VolumeRaw:
    """Carte mémoire privée en lecture seule ; les coupes rendues sont des copies.

    En l'absence d'ordre dans le .info, préciser ordre='little' ou ordre='big'.
    Aucun type, en-tête ou ordre des axes n'est deviné à partir de la seule taille.
    """

    def __init__(self, chemin, forme=None, type_pixels=None, ordre=None, decalage=0):
        self.chemin = Path(chemin)
        description = lire_description(self.chemin)
        forme = forme if forme is not None else description.get("forme_z_y_x")
        type_pixels = type_pixels or description.get("type_pixels")
        ordre = ordre or description.get("ordre_octets")
        if forme is None or type_pixels is None:
            raise ValueError("RAW sans description complète : préciser --raw-shape Z Y X et --raw-dtype.")
        if len(forme) != 3 or any(int(v) != v or v <= 0 for v in forme):
            raise ValueError("La forme RAW doit contenir trois entiers positifs Z Y X.")
        if ordre not in ("little", "big"):
            raise ValueError("Préciser --raw-order little ou big : le .info ne donne pas l'ordre des octets.")
        if int(decalage) != decalage or decalage < 0:
            raise ValueError("Le décalage RAW doit être un entier positif ou nul.")
        try:
            dtype = np.dtype(type_pixels)
        except TypeError as erreur:
            raise ValueError(f"Type de pixels RAW non reconnu : {type_pixels}") from erreur
        if dtype.kind not in "uif" or dtype.itemsize not in (1, 2, 4, 8):
            raise ValueError("Type RAW attendu : entier signé/non signé ou flottant de 8 à 64 bits.")
        dtype = dtype.newbyteorder("<" if ordre == "little" else ">")
        self.forme = tuple(int(v) for v in forme)
        taille_attendue = int(decalage) + int(np.prod(self.forme, dtype=np.int64))*dtype.itemsize
        taille = self.chemin.stat().st_size
        if taille != taille_attendue:
            raise ValueError(f"Taille RAW incohérente : {taille} octets, {taille_attendue} attendus.")
        self.metadonnees = {
            **description, "source": str(self.chemin.resolve()),
            "forme_z_y_x": list(self.forme), "type_pixels": dtype.name,
            "ordre_octets": ordre, "decalage_octets": int(decalage),
            "taille_octets": taille, "lecture_seule": True,
            "taille_voxel_physique": None,
        }
        self._donnees = np.memmap(self.chemin, dtype=dtype, mode="r",
                                  offset=int(decalage), shape=self.forme)

    def coupe(self, index: int, voisinage: int = 0) -> np.ndarray:
        """Coupe d'indice Python z ; voisinage > 0 = moyenne gaussienne selon z.

        Le lissage utilise au plus 2*voisinage+1 coupes, sans filtre dans x/y.
        Il réduit le bruit, mais ne réalise pas un suivi de surfaces 3D.
        """
        if not 0 <= index < self.forme[0]:
            raise ValueError(f"Coupe hors volume : numéro FIJI {index+1}, maximum {self.forme[0]}.")
        if not isinstance(voisinage, (int, np.integer)) or voisinage < 0:
            raise ValueError("Le voisinage z doit être un entier positif ou nul.")
        if voisinage == 0:
            return np.array(self._donnees[index], copy=True)
        debut, fin = max(0, index-voisinage), min(self.forme[0], index+voisinage+1)
        indices = np.arange(debut, fin)
        poids = np.exp(-0.5*((indices-index)/max(voisinage/2, 0.5))**2)
        poids /= poids.sum()
        resultat = np.zeros(self.forme[1:], dtype=np.float32)
        for k, poids_coupe in zip(indices, poids):
            resultat += self._donnees[k].astype(np.float32)*np.float32(poids_coupe)
        return resultat

    def fermer(self):
        if self._donnees is not None:
            self._donnees._mmap.close()
            self._donnees = None

    def moyenne_coupes(self, index: int, rayon: int):
        """Moyenne arithmétique flottante et indices FIJI des coupes utilisées."""
        if not 0 <= index < self.forme[0] or not isinstance(rayon, int) or rayon < 0:
            raise ValueError("Index RAW valide et rayon entier positif ou nul attendus.")
        debut = max(0, index-rayon)
        fin = min(self.forme[0], index+rayon+1)
        moyenne = np.zeros(self.forme[1:], np.float32)
        for voisin in range(debut, fin):
            moyenne += self.coupe(voisin).astype(np.float32)/(fin-debut)
        return moyenne, list(range(debut+1, fin+1))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.fermer()
