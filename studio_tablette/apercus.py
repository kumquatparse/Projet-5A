"""Aperçus pour le navigateur. Le prétraitement scientifique reste dans les scripts."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path


def coupe_apercu(fichier, numero, ordre, *, vue_poster=False):
    """Lit une image ou une coupe à la demande et conserve son numéro Fiji."""
    import numpy as np
    from PIL import Image
    from volume_raw import VolumeRaw

    chemin = Path(fichier)
    if not chemin.is_file():
        raise ValueError("Choisir un fichier RAW, TIFF ou image existant.")
    if numero < 1:
        raise ValueError("La numérotation Fiji commence à 1.")

    if chemin.suffix.lower() == ".raw":
        with VolumeRaw(chemin, ordre=None if ordre == "auto" else ordre) as volume:
            total = volume.forme[0]
            pixels = volume.coupe(numero-1)
            type_pixels = volume.metadonnees["type_pixels"]
    else:
        with Image.open(chemin) as image:
            total = getattr(image, "n_frames", 1)
            if numero > total:
                raise ValueError(f"Image ou pile de {total} pages. Choisir une page entre 1 et {total}.")
            image.seek(numero-1)
            pixels = np.array(image)
            type_pixels = str(pixels.dtype)
    hauteur, largeur = pixels.shape[:2]
    if pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
        pixels = pixels[..., :3] @ np.array([.2126, .7152, .0722])
    if pixels.ndim != 2 or not np.isfinite(pixels).all():
        raise ValueError("L’aperçu attend des intensités 2D finies.")

    if vue_poster:
        pixels = pixels.T[120:720] if (hauteur, largeur) == (900, 900) else pixels.T
    bas, haut = np.percentile(pixels, (1, 99.5))
    if haut <= bas:
        bas, haut = float(pixels.min()), float(pixels.max())
    diviseur = haut-bas if haut > bas else 1.
    affichage = np.uint8(np.rint(255*np.clip((pixels.astype(np.float32)-bas)/diviseur, 0, 1)))
    image = Image.fromarray(affichage)
    image.thumbnail((900, 900), Image.Resampling.LANCZOS)
    with BytesIO() as flux:
        image.save(flux, format="PNG")
        png = b64encode(flux.getvalue()).decode("ascii")

    return {"fiji": numero, "index_raw": numero-1, "total": total, "largeur": largeur,
            "hauteur": hauteur, "type_pixels": type_pixels, "source": chemin.name,
            "image": "data:image/png;base64,"+png}
