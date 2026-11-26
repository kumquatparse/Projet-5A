"""Extraire des coupes RAW en TIFF ImageJ 16 bits, sans modifier leurs pixels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from volume_raw import VolumeRaw


def extraire(source: Path, sortie: Path, debut: int, fin: int, ordre: str) -> dict:
    """Numéros FIJI inclusifs : 1 = première coupe du RAW."""
    source, sortie = Path(source), Path(sortie)
    manifeste = sortie.with_suffix(".json")
    if sortie.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("La sortie doit être un fichier .tif ou .tiff.")
    if sortie.exists() or manifeste.exists():
        raise FileExistsError("La sortie ou son manifeste existe déjà ; choisir un autre nom.")
    with VolumeRaw(source, ordre=ordre) as volume:
        if not 1 <= debut <= fin <= volume.forme[0]:
            raise ValueError(f"Intervalle attendu : 1 <= début <= fin <= {volume.forme[0]}.")
        if volume.metadonnees["type_pixels"] != "uint16":
            raise ValueError("Cet export préserve les volumes uint16 sur 16 bits.")
        pile = np.stack([volume.coupe(z) for z in range(debut - 1, fin)])
        pile = pile.astype(np.uint16, copy=False)
        sortie.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(
            sortie, pile, imagej=True, photometric="minisblack",
            metadata={
                "axes": "ZYX",
                "Info": (
                    f"Source: {source.name}; FIJI slices {debut}-{fin} inclusive. "
                    "Original uint16 pixels, no normalization or filtering. "
                    "Physical voxel size unknown."
                ),
            },
        )
        # Relire toutes les coupes, et pas seulement la première page du TIFF.
        with tifffile.TiffFile(sortie) as fichier:
            relu = fichier.asarray()
            if len(pile) == 1:
                relu = relu[np.newaxis] if relu.ndim == 2 else relu
            if not fichier.is_imagej or relu.dtype != np.uint16:
                raise RuntimeError("L'export n'est pas un TIFF ImageJ uint16 valide.")
            if not np.array_equal(relu, pile):
                raise RuntimeError("Les pixels relus diffèrent des coupes RAW.")
        bilan = {
            "source_raw": volume.metadonnees,
            "sortie_tiff": str(sortie.resolve()),
            "format": "TIFF ImageJ, uint16, sans compression",
            "forme_z_y_x": list(pile.shape),
            "axes": "ZYX",
            "coupes_FIJI_inclusives": [debut, fin],
            "taille_voxel_physique": None,
            "traitement_pixels": "aucun : ni normalisation, ni filtre, ni détection",
            "verification": "égalité exacte des pixels sur toutes les coupes relues",
            "sha256_tiff": hashlib.sha256(sortie.read_bytes()).hexdigest(),
            "correspondance_coupes": [
                {"coupe_substack_FIJI": z - debut + 1, "coupe_source_FIJI": z,
                 "index_source_python": z - 1}
                for z in range(debut, fin + 1)
            ],
        }
    manifeste.write_text(json.dumps(bilan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return bilan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--debut", type=int, required=True, help="Première coupe FIJI, incluse")
    parser.add_argument("--fin", type=int, required=True, help="Dernière coupe FIJI, incluse")
    parser.add_argument("--raw-order", choices=("little", "big"), required=True)
    parser.add_argument("--sortie", type=Path, required=True)
    args = parser.parse_args()
    try:
        bilan = extraire(args.source, args.sortie, args.debut, args.fin, args.raw_order)
    except (ValueError, FileExistsError) as erreur:
        parser.error(str(erreur))
    print(f"Substack vérifié : {bilan['sortie_tiff']}")
    print(f"{bilan['forme_z_y_x']} (Z, Y, X), uint16, pixels d'origine conservés.")


if __name__ == "__main__":
    main()
