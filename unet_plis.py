"""Prototype U-Net local : synthétique annoté, puis cartes sur le RAW.

Un score synthétique n'est pas une validation du vrai volume. Les annotations
automatiques de la campagne ne sont jamais prises pour des labels humains.
PyTorch est une dépendance optionnelle de ce module seulement.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
import scipy
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import torch
from torch import nn
from torch.nn import functional as F
import tifffile

from detection_tablette import normaliser
from suivi_couches import voisins_graphe


class Bloc(nn.Sequential):
    def __init__(self, entree, sortie):
        super().__init__(nn.Conv2d(entree, sortie, 3, padding=1), nn.GroupNorm(4, sortie), nn.ReLU(),
                         nn.Conv2d(sortie, sortie, 3, padding=1), nn.GroupNorm(4, sortie), nn.ReLU())


class PetitUNet(nn.Module):
    def __init__(self, largeur=8):
        super().__init__()
        self.largeur = largeur
        self.e1, self.e2, self.e3 = Bloc(1, largeur), Bloc(largeur, 2*largeur), Bloc(2*largeur, 4*largeur)
        self.fond = Bloc(4*largeur, 8*largeur)
        self.d3, self.d2, self.d1 = Bloc(12*largeur, 4*largeur), Bloc(6*largeur, 2*largeur), Bloc(3*largeur, largeur)
        self.sortie = nn.Conv2d(largeur, 1, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        z = self.fond(F.max_pool2d(c, 2))
        z = self.d3(torch.cat([F.interpolate(z, size=c.shape[-2:], mode="bilinear", align_corners=False), c], 1))
        z = self.d2(torch.cat([F.interpolate(z, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1))
        z = self.d1(torch.cat([F.interpolate(z, size=a.shape[-2:], mode="bilinear", align_corners=False), a], 1))
        return self.sortie(z)


def image_synthetique(graine, taille=128, spirales_seules=False):
    """Courbes et intensités distinctes : la cible est le centre géométrique connu."""
    rng = np.random.default_rng(graine)
    yy, xx = np.mgrid[:taille, :taille]
    tirage = rng.random()
    if tirage < .55 or spirales_seules:
        theta = np.linspace(rng.uniform(-np.pi, np.pi), rng.uniform(5, 8)*np.pi, 2400)
        rayon = rng.uniform(4, 8)+rng.uniform(.8, 1.3)*(theta-theta[0])
        pts = np.column_stack([(rng.uniform(24, 40)+rayon)*np.cos(theta), rayon*np.sin(theta)])
    else:
        x = np.linspace(-taille*.8, taille*.8, 800)
        pente, phase = rng.uniform(-.2, .2), rng.uniform(-np.pi, np.pi)
        plis = np.arange(-taille*.6, taille*.6, rng.uniform(12, 22))
        pts = np.vstack([np.column_stack([x, niveau+pente*x+5*np.sin(x/25+phase)]) for niveau in plis])
    angle = rng.uniform(0, 2*np.pi)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    pts = pts@rotation.T
    if spirales_seules:
        pts -= .5*(pts.max(axis=0)+pts.min(axis=0))
        pts *= min(1., .40*taille/float(np.abs(pts).max()))
        pts += taille/2+rng.uniform(-.04*taille, .04*taille, (1, 2))
    else:
        pts += taille/2+rng.uniform(-15, 15, (1, 2))
    distance = cKDTree(pts).query(np.column_stack([xx.ravel(), yy.ravel()]))[0].reshape(xx.shape)
    cible = distance <= rng.uniform(1.1, 1.8)
    fond = ndi.gaussian_filter(rng.normal(0, 1, xx.shape), 12)
    fond /= max(float(fond.std()), 1e-6)
    image = rng.uniform(.15, .35)+.035*fond+rng.uniform(-.12, .12)*(xx/taille-.5)
    bande = np.exp(-.5*(distance/rng.uniform(1.8, 4.5))**2)
    image += rng.uniform(.35, .65)*bande*(.85+.15*np.cos(xx/17+yy/23))
    if rng.random() < .35:
        x, y = rng.integers(10, taille-25, 2)
        image[y:y+15, x:x+8] -= .3*bande[y:y+15, x:x+8]
    image = ndi.gaussian_filter(image, rng.uniform(.3, .9))
    image += rng.normal(0, rng.uniform(.015, .065), xx.shape)
    image = np.clip(image, 0, 1)**rng.uniform(.8, 1.3)
    return image.astype(np.float32), cible.astype(np.float32)


def _erosion(x):
    return torch.minimum(-F.max_pool2d(-x, (3, 1), stride=1, padding=(1, 0)),
                         -F.max_pool2d(-x, (1, 3), stride=1, padding=(0, 1)))


def squelette_souple(x, iterations=6):
    ouvert = F.max_pool2d(_erosion(x), 3, stride=1, padding=1)
    skel = F.relu(x-ouvert)
    for _ in range(iterations):
        x = _erosion(x)
        ouvert = F.max_pool2d(_erosion(x), 3, stride=1, padding=1)
        delta = F.relu(x-ouvert)
        skel = skel+F.relu(delta-skel*delta)
    return skel


def perte_segmentation(logits, cible):
    proba = logits.sigmoid()
    axes = (1, 2, 3)
    poids = ((1-cible).sum()/cible.sum().clamp_min(1)).clamp(1, 12).detach()
    bce = F.binary_cross_entropy_with_logits(logits, cible, pos_weight=poids)
    dice = (2*(proba*cible).sum(axes)+1)/(proba.sum(axes)+cible.sum(axes)+1)
    skel_pred, skel_vrai = squelette_souple(proba), squelette_souple(cible)
    precision = ((skel_pred*cible).sum(axes)+1)/(skel_pred.sum(axes)+1)
    rappel = ((skel_vrai*proba).sum(axes)+1)/(skel_vrai.sum(axes)+1)
    cldice = 2*precision*rappel/(precision+rappel).clamp_min(1e-6)
    return bce+.7*(1-dice.mean())+.2*(1-cldice.mean())


@dataclass(frozen=True)
class Annotation:
    image: Path
    masque: Path
    volume: str
    coupe_fiji: int | None


def _lire_annotations(manifeste, exiger_position=False, ecart_z=7):
    """Valide le découpage sur les numéros de coupe avant tout apprentissage."""
    manifeste = Path(manifeste)
    resultats = {"train": [], "validation": [], "test": []}
    deja_vues = set()
    with manifeste.open(encoding="utf-8-sig", newline="") as f:
        table = csv.DictReader(f)
        champs = {"image", "masque_corrige", "validation_humaine", "split_z"}
        if not champs.issubset(table.fieldnames or []):
            raise ValueError("Colonnes manquantes dans le manifeste d'annotations.")
        for numero, ligne in enumerate(table, start=2):
            if (ligne.get("validation_humaine") or "").strip().casefold() not in ("oui", "true", "1"):
                continue
            split = (ligne.get("split_z") or "").strip().lower()
            if split == "garde":
                continue
            if split not in resultats:
                raise ValueError(f"Ligne {numero} : bloc inconnu {split!r}.")
            nom_image = (ligne.get("image") or "").strip()
            nom_masque = (ligne.get("masque_corrige") or "").strip()
            if not nom_image or not nom_masque:
                raise ValueError(f"Ligne {numero} : préciser l'image et le masque corrigé.")
            image = (manifeste.parent/nom_image).resolve()
            masque = (manifeste.parent/nom_masque).resolve()
            propose = (ligne.get("masque_propose") or "").strip()
            if propose and masque == (manifeste.parent/propose).resolve():
                raise ValueError(f"Ligne {numero} : enregistrer le masque vérifié séparément de la préannotation.")
            if not image.is_file() or not masque.is_file():
                raise FileNotFoundError(f"Ligne {numero} : image ou masque corrigé introuvable.")
            if image in deja_vues:
                raise ValueError("Une même image ne peut pas apparaître plusieurs fois dans les blocs d'apprentissage.")
            deja_vues.add(image)
            coupe = (ligne.get("coupe_fiji") or "").strip()
            if (exiger_position or coupe) and (not coupe.isdecimal() or int(coupe) < 1):
                raise ValueError(f"Ligne {numero} : numéro coupe_fiji positif attendu.")
            volume = (ligne.get("volume") or "").strip() or "volume_principal"
            resultats[split].append(Annotation(image, masque, volume, int(coupe) if coupe else None))
    if not resultats["train"] or not resultats["validation"]:
        raise ValueError("Il faut des contours corrigés et validés dans les blocs train et validation.")
    positions = {}
    for split, annotations in resultats.items():
        annotations.sort(key=lambda a: (a.volume, a.coupe_fiji or 0, str(a.image)))
        for annotation in annotations:
            if annotation.coupe_fiji is not None:
                positions.setdefault(annotation.volume, []).append((annotation.coupe_fiji, split))
    for volume, coupes in positions.items():
        coupes.sort()
        for (a, bloc_a), (b, bloc_b) in zip(coupes, coupes[1:]):
            if a == b or (bloc_a != bloc_b and b-a < ecart_z):
                raise ValueError(f"Volume {volume} : coupes {a} et {b} dupliquées ou trop proches entre blocs ({ecart_z} coupes minimum).")
    return resultats


def lire_annotations_validees(manifeste):
    """Lit les paires corrigées et leurs blocs préétablis."""
    return {bloc: [(a.image, a.masque) for a in annotations]
            for bloc, annotations in _lire_annotations(manifeste).items()}


def _sha256(chemin):
    with Path(chemin).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _sha256_tableau(tableau):
    tableau = np.ascontiguousarray(tableau.astype(tableau.dtype.newbyteorder("<"), copy=False))
    empreinte = sha256(repr((tableau.shape, tableau.dtype.str)).encode())
    empreinte.update(tableau.tobytes())
    return empreinte.hexdigest()


def _charger_annotations(manifeste, ecart_z):
    groupes = _lire_annotations(manifeste, exiger_position=True, ecart_z=ecart_z)
    donnees, provenance, originaux = {}, [], {}
    for bloc, annotations in groupes.items():
        donnees[bloc] = []
        for annotation in annotations:
            fichier_image = annotation.image.read_bytes()
            fichier_masque = annotation.masque.read_bytes()
            if annotation.image.suffix.lower() in (".tif", ".tiff"):
                image = tifffile.imread(BytesIO(fichier_image))
            else:
                with Image.open(BytesIO(fichier_image)) as fichier:
                    image = np.asarray(fichier)
            if image.ndim != 2 or min(image.shape) < 8 or not np.isfinite(image).all():
                raise ValueError(f"Image 2D finie d'au moins 8 × 8 px attendue : {annotation.image}.")
            with Image.open(BytesIO(fichier_masque)) as fichier:
                masque = np.asarray(fichier)
            if masque.shape != image.shape or len(np.unique(masque)) > 2 or masque.min() != 0:
                raise ValueError(f"Masque binaire sur fond nul et de mêmes dimensions attendu : {annotation.masque}.")
            pixels = _sha256_tableau(image.astype(np.float64))
            if pixels in originaux and originaux[pixels] != bloc:
                raise ValueError("Des images aux pixels identiques figurent dans plusieurs blocs.")
            originaux[pixels] = bloc
            donnees[bloc].append((normaliser(image), masque > 0))
            provenance.append({"bloc": bloc, "volume": annotation.volume, "coupe_fiji": annotation.coupe_fiji,
                               "image": str(annotation.image), "image_sha256": sha256(fichier_image).hexdigest(),
                               "masque": str(annotation.masque), "masque_sha256": sha256(fichier_masque).hexdigest()})
    for bloc in ("train", "validation"):
        if not any(masque.any() for _, masque in donnees[bloc]):
            raise ValueError(f"Au moins un contour positif doit figurer dans le bloc {bloc}.")
    return donnees, provenance


@contextmanager
def _torch_deterministe(graine):
    precedent = torch.are_deterministic_algorithms_enabled()
    avertir = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(graine)
        torch.use_deterministic_algorithms(True)
        try:
            yield
        finally:
            torch.use_deterministic_algorithms(precedent, warn_only=avertir)


@torch.inference_mode()
def predire_carte(modele, gris, taille=0, recouvrement=48, deja_normalisee=False):
    gris = np.asarray(gris, dtype=np.float32) if deja_normalisee else normaliser(gris)
    modele.eval()
    if taille == 0:
        if gris.size <= 1_000_000 and min(gris.shape) >= 8:
            # Le RAW 900 x 900 tient en mémoire sur CPU : aucun raccord de tuiles.
            return modele(torch.from_numpy(gris.copy())[None, None]).sigmoid()[0, 0].numpy()
        taille, recouvrement = 256, 128
    if taille < 32 or not 0 <= recouvrement < taille:
        raise ValueError("Taille >= 32 px et recouvrement inférieur à la taille attendus.")
    h, w = gris.shape
    pad_h, pad_w = max(0, taille-h), max(0, taille-w)
    source = np.pad(gris, ((0, pad_h), (0, pad_w)), mode="reflect")
    total, poids = np.zeros(source.shape, np.float32), np.zeros(source.shape, np.float32)
    def debuts(longueur):
        return sorted(set(range(0, max(1, longueur-taille+1), taille-recouvrement)) | {longueur-taille})
    fenetre = np.maximum(.05, np.outer(np.hanning(taille), np.hanning(taille))).astype(np.float32)
    for y in debuts(source.shape[0]):
        for x in debuts(source.shape[1]):
            entree = torch.from_numpy(source[y:y+taille, x:x+taille].copy())[None, None]
            carte = modele(entree).sigmoid()[0, 0].numpy()
            total[y:y+taille, x:x+taille] += carte*fenetre
            poids[y:y+taille, x:x+taille] += fenetre
    return (total/poids.clip(1e-6))[:h, :w]


def charger_modele(chemin):
    checkpoint = torch.load(chemin, map_location="cpu", weights_only=True)
    modele = PetitUNet(checkpoint["largeur"])
    modele.load_state_dict(checkpoint["state_dict"])
    modele.eval()
    return modele, checkpoint["provenance"]


def _empreinte_poids(modele):
    empreinte = sha256()
    for nom, parametre in sorted(modele.state_dict().items()):
        empreinte.update(nom.encode())
        empreinte.update(_sha256_tableau(parametre.detach().cpu().numpy()).encode())
    return empreinte.hexdigest()


def _secteurs_fil(squelette):
    """Échantillonne les deux secteurs des retours aussi souvent que le milieu."""
    points = np.argwhere(squelette)
    if len(points) < 3:
        return (points,)
    centre = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points-centre, full_matrices=False)
    position = (points-centre) @ axes[0]
    bas, haut = np.quantile(position, [.25, .75])
    groupes = (points[position < bas], points[(position >= bas) & (position <= haut)], points[position > haut])
    return tuple(g for g in groupes if len(g))


def _echantillons_apprentissage(donnees):
    return [(image, masque, _secteurs_fil(skeletonize(masque))) for image, masque in donnees]


def _echantillon(image, masque, secteurs, taille, rng):
    pad_y, pad_x = max(0, taille-image.shape[0]), max(0, taille-image.shape[1])
    if pad_y or pad_x:
        image = np.pad(image, ((0, pad_y), (0, pad_x)), mode="reflect")
        masque = np.pad(masque, ((0, pad_y), (0, pad_x)), mode="constant")
    hauteur, largeur = image.shape
    if len(secteurs[0]) and rng.random() < .8:
        secteur = secteurs[int(rng.integers(len(secteurs)))]
        centre = secteur[int(rng.integers(len(secteur)))]
        y, x = np.clip(centre-taille//2+rng.integers(-taille//4, taille//4+1, 2),
                       [0, 0], [hauteur-taille, largeur-taille])
    else:
        y, x = rng.integers([0, 0], [hauteur-taille+1, largeur-taille+1])
    zone = (slice(y, y+taille), slice(x, x+taille))
    rotation = int(rng.integers(4))
    contenu, cible = np.rot90(image[zone], rotation), np.rot90(masque[zone], rotation)
    if rng.random() < .5:
        contenu, cible = np.fliplr(contenu), np.fliplr(cible)
    contenu = np.clip(contenu*rng.uniform(.9, 1.1)+rng.uniform(-.04, .04), 0, 1)
    return contenu.astype(np.float32), cible.astype(np.float32)


def _rapport_masque(prediction, cible, tolerance):
    centre_pred = skeletonize(prediction)
    centre_vrai = skeletonize(cible)
    aire_pred, aire_vraie = prediction.sum(), cible.sum()
    denominateur = aire_pred+aire_vraie
    dice = 2*np.count_nonzero(prediction & cible)/denominateur if denominateur else 1.
    p, r = 0., 0.
    if centre_pred.any() and centre_vrai.any():
        p = float(np.mean(ndi.distance_transform_edt(~centre_vrai)[centre_pred] <= tolerance))
        r = float(np.mean(ndi.distance_transform_edt(~centre_pred)[centre_vrai] <= tolerance))
    elif not centre_pred.any() and not centre_vrai.any():
        p, r = 1., 1.
    graphe = voisins_graphe(centre_pred)
    composantes = int(ndi.label(centre_pred, np.ones((3, 3)))[1])
    extremites = sum(len(v) == 1 for v in graphe.values())
    branches = sum(len(v) > 2 for v in graphe.values())
    return {"dice": float(dice), "precision_centre": p, "rappel_centre": r,
            "f1_centre": float(2*p*r/(p+r)) if p+r else 0.,
            "composantes": composantes, "extremites": extremites, "branches": branches,
            "un_fil_ouvert": (composantes, extremites, branches) == (1, 2, 0)}


def _evaluer_annotations(modele, donnees, tolerance=2, seuil=.5):
    if not donnees:
        return None
    scores = [_rapport_masque(predire_carte(modele, image, deja_normalisee=True) >= seuil, masque, tolerance)
              for image, masque in donnees]
    moyennes = {k: float(np.mean([s[k] for s in scores]))
                for k in ("dice", "precision_centre", "rappel_centre", "f1_centre")}
    return {"images": len(scores), **moyennes, "nombre_un_fil_ouvert": sum(s["un_fil_ouvert"] for s in scores),
            "par_image": scores}


def entrainer_reel(manifeste, sortie, iterations=240, taille=128, graine=413, ecart_z=7, lot=4,
                   initialisation=None):
    """Affinage CPU avec masques validés, choix du modèle sur validation et test final."""
    if iterations < 1 or taille < 32 or taille % 8 or graine < 0 or ecart_z < 1 or lot < 1:
        raise ValueError("Itérations, lot et écart positifs, graine >= 0, taille >= 32 multiple de 8 attendus.")
    manifeste, sortie = Path(manifeste), Path(sortie)
    if sortie.exists():
        raise FileExistsError(f"Le dossier de sortie existe déjà : {sortie}.")
    manifeste_sha = _sha256(manifeste)
    donnees, annotations = _charger_annotations(manifeste, ecart_z)
    if _sha256(manifeste) != manifeste_sha:
        raise ValueError("Le manifeste a changé pendant sa lecture. Relancer avec sa version finale.")
    train = _echantillons_apprentissage(donnees["train"])
    provenance = "masques_corriges_declares_valides"
    initialisation_sha = _sha256(initialisation) if initialisation else None
    code_sha = _sha256(__file__)
    duree = perf_counter()
    with _torch_deterministe(graine):
        modele = charger_modele(initialisation)[0] if initialisation else PetitUNet()
        optimiseur = torch.optim.Adam(modele.parameters(), lr=.001)
        rng = np.random.default_rng(graine)
        meilleur, poids, historique = (-1., -1.), None, []
        for iteration in range(1, iterations+1):
            indices = rng.integers(len(train), size=lot)
            images, cibles = zip(*(_echantillon(*train[i], taille, rng) for i in indices))
            x, y = torch.from_numpy(np.stack(images))[:, None], torch.from_numpy(np.stack(cibles))[:, None]
            modele.train()
            optimiseur.zero_grad(set_to_none=True)
            perte = perte_segmentation(modele(x), y)
            perte.backward()
            optimiseur.step()
            if iteration == 1 or iteration % 30 == 0 or iteration == iterations:
                validation = _evaluer_annotations(modele, donnees["validation"])
                historique.append({"iteration": iteration, "perte": float(perte.detach()),
                                   "f1_centre_validation": validation["f1_centre"],
                                   "dice_validation": validation["dice"]})
                score = validation["f1_centre"], validation["dice"]
                if score > meilleur:
                    meilleur = score
                    poids = {k: v.detach().clone() for k, v in modele.state_dict().items()}
                    iteration_retenue = iteration
                    validation_retenue = validation
                print(f"U-Net {iteration}/{iterations} | F1 centre validation {score[0]:.3f}", flush=True)
        modele.load_state_dict(poids)
        test = _evaluer_annotations(modele, donnees["test"])
    rapport = {"type": provenance, "manifeste": str(manifeste.resolve()), "manifeste_sha256": manifeste_sha,
               "annotations": annotations, "poids_sha256": _empreinte_poids(modele),
               "code_sha256": code_sha, "initialisation_sha256": initialisation_sha,
               "torch": str(torch.__version__), "numpy": np.__version__, "scipy": scipy.__version__,
               "python": platform.python_version(), "plateforme": platform.platform(), "device": "cpu",
               "algorithmes_deterministes": True, "threads": torch.get_num_threads(),
               "graine": graine, "iterations": iterations, "taille_patch_px": taille, "lot": lot,
               "ecart_z_minimal": ecart_z, "seuil": .5, "tolerance_centre_px": 2,
               "echantillonnage": "80% sur le centre annoté avec deux secteurs de retours et un secteur médian, 20% contexte",
               "nombre_images_par_bloc": {k: len(v) for k, v in donnees.items()},
               "selection_checkpoint": "F1 centre, puis Dice de validation", "iteration_retenue": iteration_retenue,
               "validation": validation_retenue, "test_final": test,
               "historique": historique, "temps_s": perf_counter()-duree}
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=sortie.parent, prefix=f".{sortie.name}_") as temp:
        dossier = Path(temp)/"entrainement"
        dossier.mkdir()
        poids_path = dossier/"unet_reel.pt"
        torch.save({"state_dict": modele.state_dict(), "largeur": modele.largeur, "provenance": provenance}, poids_path)
        rapport["fichier_poids_sha256"] = _sha256(poids_path)
        (dossier/"bilan_apprentissage.json").write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")
        if sortie.exists():
            raise FileExistsError(f"Le dossier de sortie existe déjà : {sortie}.")
        dossier.rename(sortie)
    return rapport


@torch.inference_mode()
def evaluer_synthetique(modele, donnees):
    modele.eval()
    scores = []
    for image, cible in donnees:
        proba = modele(torch.from_numpy(image)[None, None]).sigmoid()[0, 0].numpy()
        prediction = proba >= .5
        scores.append(float((2*(prediction*cible).sum()+1)/(prediction.sum()+cible.sum()+1)))
    return float(np.mean(scores))


def entrainer_synthetique(sortie, iterations=240, taille=128, seed=413, spirales_seules=False):
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=False)
    code_sha = _sha256(__file__)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = [image_synthetique(seed+i, taille, spirales_seules) for i in range(192)]
    validation = [image_synthetique(seed+10000+i, taille, spirales_seules) for i in range(32)]
    test = [image_synthetique(seed+20000+i, taille, spirales_seules) for i in range(32)]
    modele = PetitUNet()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=.001)
    initial = evaluer_synthetique(modele, validation)
    historique, meilleur, debut = [], -1., perf_counter()
    for iteration in range(1, iterations+1):
        indices = rng.integers(0, len(train), 4)
        x = torch.from_numpy(np.stack([train[i][0] for i in indices]))[:, None]
        y = torch.from_numpy(np.stack([train[i][1] for i in indices]))[:, None]
        modele.train()
        optimiseur.zero_grad(set_to_none=True)
        perte = perte_segmentation(modele(x), y)
        perte.backward()
        optimiseur.step()
        if iteration % 30 == 0 or iteration == iterations:
            dice = evaluer_synthetique(modele, validation)
            ligne = {"iteration": iteration, "perte": float(perte.detach()), "dice_validation_synthetique": dice}
            historique.append(ligne)
            if dice > meilleur:
                meilleur = dice
                torch.save({"state_dict": modele.state_dict(), "largeur": 8,
                            "provenance": "synthetique_uniquement_non_valide_sur_RAW"}, sortie/"unet_synthetique.pt")
            print(f"U-Net {iteration}/{iterations} : Dice validation synthétique {dice:.3f}", flush=True)
    modele, provenance = charger_modele(sortie/"unet_synthetique.pt")
    test_dice = evaluer_synthetique(modele, test)
    rapport = {"type": provenance, "torch": torch.__version__, "device": "cpu", "seed": seed,
               "code_sha256": code_sha, "numpy": np.__version__, "scipy": scipy.__version__,
               "python": platform.python_version(), "threads": torch.get_num_threads(),
               "algorithmes_deterministes": torch.are_deterministic_algorithms_enabled(),
               "nombre_parametres": sum(p.numel() for p in modele.parameters()), "iterations": iterations,
               "spirales_seules": spirales_seules, "poids_sha256": _empreinte_poids(modele),
               "images_train": len(train), "images_validation": len(validation), "images_test": len(test),
               "dice_validation_initial": initial, "dice_validation_meilleur": meilleur,
               "dice_test_synthetique": test_dice, "precision_volume_reel": None,
               "temps_s": perf_counter()-debut, "historique": historique,
               "limite": "Démonstrateur synthétique ; aucun contour humain du RAW utilisé, aucune précision réelle établie."}
    (sortie/"bilan_apprentissage.json").write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")
    for i in range(6):
        image, cible = test[i]
        with torch.inference_mode():
            p = modele(torch.from_numpy(image)[None, None]).sigmoid()[0, 0].numpy()
        canvas = np.hstack([image, cible, p])
        Image.fromarray(np.uint8(np.clip(canvas, 0, 1)*255)).save(sortie/f"test_synthetique_{i+1:02d}.png")
    return rapport


def comparer_synthetique(poids, graine=20413, nombre=32):
    graines = list(range(graine, graine+nombre))
    images = [image_synthetique(g, taille=128, spirales_seules=True) for g in graines]
    cibles = [(image, masque.astype(bool)) for image, masque in images]
    resultats = []
    for fichier in poids:
        modele, provenance = charger_modele(fichier)
        diagnostic = _evaluer_annotations(modele, cibles)
        diagnostic.pop("par_image")
        resultats.append({"modele": str(Path(fichier).resolve()), "sha256": _sha256(fichier),
                          "provenance": provenance, "dice_protocole_synthetique": evaluer_synthetique(modele, images),
                          "metriques_sur_images_synthetiques": diagnostic})
    return {"test": "Feuilles roulées synthétiques", "graines": graines, "taille": 128, "seuil": .5,
            "tolerance_centre_px": 2, "applicable_au_raw": False, "poids": resultats}


def appliquer_campagne(modele_path, campagne, sortie, nombre=8):
    modele, provenance = charger_modele(modele_path)
    campagne, sortie = Path(campagne), Path(sortie)
    sortie.mkdir(parents=True, exist_ok=False)
    dossiers = sorted(p for p in campagne.glob("coupe_*") if (p/"original_uint16.tif").is_file())
    if not dossiers:
        raise ValueError("Aucune image de campagne disponible.")
    configuration = json.loads((campagne/"bilan_campagne.json").read_text(encoding="utf-8"))["configuration"]
    essais = []
    selection = sorted(set(np.rint(np.linspace(0, len(dossiers)-1, min(nombre, len(dossiers)))).astype(int)))
    for indice in selection:
        dossier = dossiers[indice]
        image = tifffile.imread(dossier/"original_uint16.tif")
        proba = predire_carte(modele, image)
        tifffile.imwrite(sortie/f"{dossier.name}_probabilite.tif", proba, compression="zlib")
        fond = normaliser(image)
        # Affichage horizontal propre à ce volume ; les TIFF restent dans le repère natif.
        panneaux = np.hstack([fond.T[120:720], proba.T[120:720]])
        Image.fromarray(np.uint8(np.clip(panneaux, 0, 1)*255)).save(sortie/f"{dossier.name}_comparaison.png")
        essai = {"coupe_fiji": int(dossier.name.split("_")[-1]), "statut": "rejete_par_modele"}
        try:
            from fil_unique import construire_fil_unique, enregistrer_fil_unique
            from volume_raw import VolumeRaw
            numero = essai["coupe_fiji"]
            with VolumeRaw(configuration["raw"], ordre=configuration["ordre"]) as volume:
                debut = max(0, numero-1-configuration["moyenne_z"])
                fin = min(volume.forme[0], numero+configuration["moyenne_z"])
                moyenne = sum(volume.coupe(z).astype(np.float32)/(fin-debut) for z in range(debut, fin))
            carte_classique = tifffile.imread(dossier/"reponse_filtre.tif")
            fil = construire_fil_unique(carte_classique, normaliser(moyenne), carte_apprise=proba)
            enregistrer_fil_unique(fil, fond, sortie/dossier.name,
                                   {"modele": str(Path(modele_path).resolve()), "provenance": provenance})
            essai.update(statut="proposition_experimentale", nombre_traversees=fil["nombre_traversees"],
                         longueur_px=fil["longueur_px"], fraction_estimee=fil["fraction_longueur_estimee"])
        except ValueError as erreur:
            essai["erreur"] = str(erreur)
        essais.append(essai)
        print(f"U-Net : carte expérimentale {dossier.name}", flush=True)
    (sortie/"provenance.json").write_text(json.dumps({"modele": str(Path(modele_path).resolve()),
        "provenance": provenance, "modele_sha256": _sha256(modele_path), "nombre_images": len(selection),
        "annotations_humaines": 0 if provenance == "synthetique_uniquement_non_valide_sur_RAW" else None,
        "inference": "image entière jusqu'à un million de pixels ; tuiles avec recouvrement au-delà",
        "essais_fil_unique": essais,
        "limite": "Cartes et fils expérimentaux, aucun gain sur le RAW démontré."}, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commandes = parser.add_subparsers(dest="commande", required=True)
    train = commandes.add_parser("synthetique")
    train.add_argument("--sortie", type=Path, default=Path("resultats_deeplearning/synthetique"))
    train.add_argument("--iterations", type=int, default=240)
    train.add_argument("--graine", type=int, default=413)
    train.add_argument("--spirales-seules", action="store_true", help="Génère une feuille roulée par image synthétique")
    reel = commandes.add_parser("reel", help="Entraîner à partir des contours réels corrigés et validés")
    reel.add_argument("manifeste", type=Path)
    reel.add_argument("--sortie", type=Path, default=Path("resultats_deeplearning/reel"))
    reel.add_argument("--iterations", type=int, default=240)
    reel.add_argument("--taille-patch", type=int, default=128)
    reel.add_argument("--lot", type=int, default=4)
    reel.add_argument("--graine", type=int, default=413)
    reel.add_argument("--ecart-z", type=int, default=7, help="Distance minimale entre blocs d'un même volume")
    reel.add_argument("--initialisation", type=Path, help="Poids préentraînés optionnels")
    comparer = commandes.add_parser("comparer-synthetique", help="Comparer des poids sur la même série de feuilles roulées")
    comparer.add_argument("poids", type=Path, nargs="+")
    comparer.add_argument("--graine", type=int, default=20413)
    comparer.add_argument("--nombre", type=int, default=32)
    comparer.add_argument("--sortie", type=Path, help="Nouveau fichier JSON de résultats")
    appliquer = commandes.add_parser("predire")
    appliquer.add_argument("modele", type=Path)
    appliquer.add_argument("campagne", type=Path)
    appliquer.add_argument("--sortie", type=Path, default=Path("resultats_deeplearning/cartes_raw"))
    appliquer.add_argument("--nombre", type=int, default=8)
    for p in (train, reel, comparer, appliquer):
        p.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Au moins un thread est nécessaire.")
    torch.set_num_threads(args.threads)
    if args.commande == "synthetique":
        if args.iterations < 1 or args.graine < 0:
            parser.error("Au moins une itération et une graine positive ou nulle sont nécessaires.")
        with _torch_deterministe(args.graine):
            print(json.dumps(entrainer_synthetique(args.sortie, args.iterations, seed=args.graine,
                                                 spirales_seules=args.spirales_seules), ensure_ascii=False, indent=2))
    elif args.commande == "reel":
        try:
            rapport = entrainer_reel(args.manifeste, args.sortie, args.iterations, args.taille_patch,
                                    args.graine, args.ecart_z, args.lot, args.initialisation)
        except (ValueError, FileNotFoundError, FileExistsError) as erreur:
            parser.error(str(erreur))
        print(json.dumps({k: rapport[k] for k in ("iteration_retenue", "validation", "test_final", "poids_sha256")},
                         ensure_ascii=False, indent=2))
    elif args.commande == "comparer-synthetique":
        if args.nombre < 1 or args.graine < 0:
            parser.error("Au moins une image et une graine positive ou nulle sont nécessaires.")
        with _torch_deterministe(args.graine):
            texte = json.dumps(comparer_synthetique(args.poids, args.graine, args.nombre), ensure_ascii=False, indent=2)
        if args.sortie:
            with args.sortie.open("x", encoding="utf-8") as fichier:
                fichier.write(texte)
        print(texte)
    else:
        if args.nombre < 1:
            parser.error("Au moins une image est nécessaire.")
        appliquer_campagne(args.modele, args.campagne, args.sortie, args.nombre)


if __name__ == "__main__":
    main()
