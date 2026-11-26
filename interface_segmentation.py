r"""Interface locale : cliquer sur une image filtrée pour suivre une couche.

Exemple : .\.venv\Scripts\python.exe interface_segmentation.py --ouvrir
Ou : python interface_segmentation.py --image-filtree reponse_filtre_normalisee.tif
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import fields
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import csv
import hashlib
import json
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlparse
import uuid
import webbrowser
import zipfile

import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
import tifffile

from detection_tablette import detecter_couches, normaliser
from segmentation_guidee import ChampSegmentation, ParametresSegmentation
from volume_raw import VolumeRaw

ROOT = Path(__file__).resolve().parent
RAW_DEFAUT = ROOT/"0030_9-0569/0030_9-0569.raw"
COULEURS = [(255, 209, 102), (64, 224, 160), (255, 125, 152), (112, 178, 255), (210, 161, 255)]


class ServeurSegmentation(ThreadingHTTPServer):
    # Sous Windows, éviter deux serveurs concurrents sur le même port.
    allow_reuse_address = False


def png(tableau):
    flux = BytesIO()
    Image.fromarray(tableau).save(flux, format="PNG")
    return flux.getvalue()


def image_uri(tableau):
    import base64
    return "data:image/png;base64,"+base64.b64encode(png(tableau)).decode("ascii")


class ApplicationSegmentation:
    def __init__(self, entree=RAW_DEFAUT, sortie=ROOT/"resultats_semiautomatiques",
                 image_filtree=False, fond=None, ordre=None, coupe=None):
        self.entree, self.sortie = Path(entree).resolve(), Path(sortie).resolve()
        self.importee = bool(image_filtree)
        self.fond = Path(fond).resolve() if fond else None
        attributs = [(str(p), p.stat().st_size, p.stat().st_mtime_ns)
                     for p in (self.entree, self.fond) if p is not None]
        self.source_identifiant = hashlib.sha256(
            json.dumps([attributs, self.importee], ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
        self.volume = None
        if self.entree.suffix.lower() == ".raw":
            if self.importee:
                raise ValueError("Importer une réponse filtrée en TIFF ou PNG, pas en RAW sans conversion.")
            ordre = ordre or ("little" if self.entree == RAW_DEFAUT.resolve() else None)
            self.volume = VolumeRaw(self.entree, ordre=ordre)
            self.nombre, self.h, self.w = self.volume.forme
        else:
            with Image.open(self.entree) as im:
                self.nombre = getattr(im, "n_frames", 1)
                self.w, self.h = im.size
        self.coupe_initiale = coupe if coupe is not None else (1000 if self.nombre >= 1000 else 1)
        if not 1 <= self.coupe_initiale <= self.nombre:
            raise ValueError(f"Numéro de coupe attendu : 1 à {self.nombre}.")
        self.cache, self.selections, self.exports = OrderedDict(), OrderedDict(), {}
        self.verrou = threading.RLock()

    def fermer(self):
        if self.volume:
            self.volume.fermer()

    def infos(self):
        return {"application": "segmentation-guidee-v1", "source": self.entree.name,
                "source_identifiant": self.source_identifiant,
                "nombre_coupes": self.nombre, "largeur": self.w, "hauteur": self.h,
                "coupe_initiale": self.coupe_initiale, "image_filtree_importee": self.importee,
                "numerotation_FIJI_volume": self.volume is not None}

    def charger(self, numero, filtre):
        if isinstance(numero, bool) or int(numero) != numero or not 1 <= numero <= self.nombre:
            raise ValueError(f"Numéro FIJI attendu : 1 à {self.nombre}.")
        if filtre not in ("sato", "frangi", "importe"):
            raise ValueError("Filtre inconnu.")
        filtre = "importe" if self.importee else filtre
        if not self.importee and filtre == "importe":
            raise ValueError("Cette source n'est pas une image filtrée importée.")
        cle = (int(numero), filtre)
        with self.verrou:
            if cle in self.cache:
                self.cache.move_to_end(cle)
                return self.cache[cle]
            if self.volume:
                image = self.volume.coupe(int(numero)-1)
            else:
                with Image.open(self.entree) as im:
                    im.seek(int(numero)-1)
                    image = np.asarray(im).copy()
            if self.importee:
                reponse = np.asarray(image, np.float32)
                if reponse.ndim != 2:
                    raise ValueError("La réponse importée doit être une image 2D en niveaux de gris.")
                if self.fond:
                    with Image.open(self.fond) as im:
                        if getattr(im, "n_frames", 1) > 1: im.seek(int(numero)-1)
                        originale = np.asarray(im).copy()
                    if originale.shape[:2] != reponse.shape:
                        raise ValueError("L'image originale et la carte filtrée doivent avoir la même taille.")
                else:
                    originale = image
                configuration = {"filtre": "importe", "refiltrage": False}
            else:
                r = detecter_couches(image, filtre=filtre)
                reponse, originale = r["reponse"], image
                configuration = r.get("configuration_filtre") or {"filtre": "sato", "sigmas": [1, 2, 3, 4, 6]}
            champ = ChampSegmentation(reponse)
            vue = {"cle": cle, "numero": int(numero), "filtre": filtre, "champ": champ,
                   "fond": normaliser(originale), "configuration": configuration}
            self.cache[cle] = vue
            while len(self.cache) > 3:
                self.cache.popitem(last=False)
            return vue

    def vue_json(self, numero, filtre):
        v = self.charger(numero, filtre)
        return {"numero": v["numero"], "filtre": v["filtre"],
                "largeur": self.w, "hauteur": self.h,
                "filtre_png": image_uri(np.uint8(np.rint(v["champ"].reponse*255))),
                "original_png": image_uri(np.uint8(np.rint(v["fond"]*255))),
                "configuration_filtre": v["configuration"],
                "fond_est_original": not self.importee or self.fond is not None}

    def segmenter(self, requete):
        v = self.charger(requete.get("numero", self.coupe_initiale), requete.get("filtre", "frangi"))
        identifiants = requete.get("obstacles", [])
        if (not isinstance(identifiants, list) or len(identifiants) > 40 or
                any(not isinstance(i, str) for i in identifiants) or
                len(set(identifiants)) != len(identifiants)):
            raise ValueError("La liste des lignes à éviter est invalide.")
        with self.verrou:
            if any(i not in self.selections for i in identifiants):
                raise ValueError("Une ligne sélectionnée n'est plus disponible. Recharger la coupe.")
            obstacles = [self.selections[i] for i in identifiants]
        if any(s["vue"]["cle"] != v["cle"] for s in obstacles):
            raise ValueError("Les lignes à éviter doivent appartenir à la coupe et au filtre affichés.")
        reglages = requete.get("reglages", {})
        if not isinstance(reglages, dict) or set(reglages)-{f.name for f in fields(ParametresSegmentation)}:
            raise ValueError("Réglages de segmentation inconnus.")
        params = ParametresSegmentation(**reglages)
        distance_min = 4.
        r = v["champ"].segmenter(requete.get("point"), params,
                                  obstacles=[s["resultat"]["points_xy"] for s in obstacles],
                                  distance_min=distance_min)
        if obstacles:
            interdits = np.logical_or.reduce([s["resultat"]["masque"] for s in obstacles])
            # Garde un pixel d'espace entre les masques pour qu'ils ne se soudent pas.
            r["masque"] &= ~ndi.binary_dilation(interdits, iterations=1)
            r["pixels_masque"] = int(r["masque"].sum())
        ident = uuid.uuid4().hex
        with self.verrou:
            self.selections[ident] = {"vue": v, "resultat": r}
            while len(self.selections) > 64:
                self.selections.popitem(last=False)
        rgba = np.zeros((*r["masque"].shape, 4), dtype=np.uint8)
        rgba[..., :3] = [36, 164, 224]
        rgba[..., 3] = np.uint8(r["masque"])*70
        valeurs = r["largeurs_px"][np.isfinite(r["largeurs_px"])]
        return {"id": ident, "numero": v["numero"], "filtre": v["filtre"],
                "clic": r["clic_xy"].tolist(), "germe": r["germe_xy"].tolist(),
                "points": r["points_xy"].round(3).tolist(), "observes": r["observes"].tolist(),
                "masque_png": image_uri(rgba), "longueur_px": round(r["longueur_px"], 1),
                "largeur_mediane_px": round(float(np.median(valeurs)), 1) if len(valeurs) else None,
                "pixels_masque": r["pixels_masque"], "ferme": r["ferme"],
                "arrets": r["arrets"], "jonctions": r["jonctions_squelette"],
                "distance_min_couches_px": distance_min,
                "points_predits": int((~r["observes"]).sum())}

    def exporter(self, identifiants):
        if not isinstance(identifiants, list) or not 1 <= len(identifiants) <= 40 or len(set(identifiants)) != len(identifiants):
            raise ValueError("Sélectionner entre 1 et 40 tracés distincts.")
        with self.verrou:
            if any(not isinstance(i, str) or i not in self.selections for i in identifiants):
                raise ValueError("Une sélection n'est plus disponible. La recalculer avant l'export.")
            selections = [self.selections[i] for i in identifiants]
        vue = selections[0]["vue"]
        if any(s["vue"]["cle"] != vue["cle"] for s in selections):
            raise ValueError("Exporter uniquement les tracés d'une même coupe et d'un même filtre.")
        ident = uuid.uuid4().hex
        dossier = self.sortie/f"coupe_{vue['numero']:04d}_{vue['filtre']}_{ident[:8]}"
        dossier.mkdir(parents=True, exist_ok=False)
        labels = np.zeros((self.h, self.w), np.uint16)
        image = np.repeat(np.uint8(np.rint(vue["fond"]*255))[..., None], 3, axis=2)
        dessin = Image.fromarray(image)
        traces = []
        for numero, selection in enumerate(selections, 1):
            r = selection["resultat"]
            masque = r["masque"]
            chevauchement = masque & (labels != 0)
            labels[masque & (labels == 0)] = numero
            labels[chevauchement] = 65535
            Image.fromarray(np.uint8(masque)*255).save(dossier/f"masque_couche_{numero:02d}.png")
            Image.fromarray(np.uint8(r["squelette"])*255).save(dossier/f"centre_couche_{numero:02d}.png")
            abscisse = np.r_[0., np.cumsum(np.linalg.norm(np.diff(r["points_xy"], axis=0), axis=1))]
            with (dossier/f"contour_couche_{numero:02d}.csv").open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(["abscisse_px", "x", "y", "observe", "signal_filtre", "largeur_apparente_px"])
                for s, point, obs, signal, largeur in zip(abscisse, r["points_xy"], r["observes"], r["signaux"], r["largeurs_px"]):
                    w.writerow([round(float(s), 4), *np.round(point, 4).tolist(), int(obs), round(float(signal), 6),
                                round(float(largeur), 3) if np.isfinite(largeur) else ""])
            d = ImageDraw.Draw(dessin)
            couleur = COULEURS[(numero-1)%len(COULEURS)]
            for k in range(len(r["points_xy"])-1):
                segment = [tuple(p) for p in r["points_xy"][k:k+2]]
                if r["observes"][k] and r["observes"][k+1]: d.line(segment, fill=couleur, width=2)
                elif k % 2 == 0: d.line(segment, fill=(255, 149, 75), width=2)
            x, y = r["germe_xy"]
            d.ellipse((x-4, y-4, x+4, y+4), fill=couleur)
            d.text((x+7, y-8), str(numero), fill=couleur)
            traces.append({"numero_selection": numero, "clic_xy": r["clic_xy"].tolist(),
                           "germe_xy": r["germe_xy"].tolist(), "longueur_px": r["longueur_px"],
                           "points_predits": int((~r["observes"]).sum()), "arrets": r["arrets"],
                           "ferme": r["ferme"], "jonctions_squelette": r["jonctions_squelette"],
                           "parametres": r["parametres"]})
        dessin.save(dossier/"superposition.png")
        tifffile.imwrite(dossier/"segmentation_labels.tif", labels, photometric="minisblack")
        tifffile.imwrite(dossier/"reponse_filtre_utilisee.tif", vue["champ"].reponse)
        Image.fromarray(np.uint8(np.rint(vue["champ"].reponse*255))).save(dossier/"image_filtree.png")
        bilan = {"source": str(self.entree), "numero_FIJI": vue["numero"] if self.volume else None,
                 "numero_image_dans_fichier": vue["numero"], "filtre": vue["filtre"],
                 "configuration_filtre": vue["configuration"], "cree_utc": datetime.now(timezone.utc).isoformat(),
                 "forme_y_x": [self.h, self.w], "selections": traces,
                 "pixels_chevauchement": int(np.sum(labels == 65535)),
                 "labels": "0=fond ; 1..N=sélection manuelle dans cette coupe ; 65535=chevauchement ambigu",
                 "note": "Les identifiants ne sont pas des identités de feuilles 3D. Largeur de la réponse filtrée, pas épaisseur physique. Les ruptures prédites ne sont pas incluses dans le masque."}
        (dossier/"session.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        archive = dossier.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(dossier.iterdir()): z.write(p, p.name)
        with self.verrou: self.exports[ident] = archive
        return {"id": ident, "dossier": str(dossier), "nombre_traces": len(selections),
                "telechargement": "/api/telecharger?id="+ident, "pixels_chevauchement": bilan["pixels_chevauchement"]}


def creer_gestionnaire(application):
    class Gestionnaire(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            if args and str(args[1] if len(args) > 1 else "") in ("400", "500"):
                super().log_message(format, *args)

        def envoyer(self, contenu, mime="application/json; charset=utf-8", statut=200, extra=None):
            if isinstance(contenu, dict): contenu = json.dumps(contenu, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(statut)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(contenu)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if extra:
                for cle, val in extra.items(): self.send_header(cle, val)
            self.end_headers()
            self.wfile.write(contenu)

        def origine_valide(self):
            port = self.server.server_address[1]
            h = self.headers.get("Host", "")
            origine = self.headers.get("Origin")
            return h in (f"127.0.0.1:{port}", f"localhost:{port}") and (
                origine is None or origine in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"))

        def do_GET(self):
            if not self.origine_valide():
                self.envoyer({"erreur": "Origine refusée."}, statut=403); return
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/api/info": self.envoyer(application.infos())
                elif u.path == "/api/coupe":
                    n = int(q.get("numero", [application.coupe_initiale])[0])
                    filtre = q.get("filtre", ["frangi"])[0]
                    self.envoyer(application.vue_json(n, filtre))
                elif u.path == "/api/telecharger":
                    p = application.exports.get(q.get("id", [""])[0])
                    if p is None: self.envoyer({"erreur": "Archive introuvable."}, statut=404); return
                    self.envoyer(p.read_bytes(), "application/zip", extra={"Content-Disposition": f'attachment; filename="{p.name}"'})
                else:
                    fichiers = {"/": ("index.html", "text/html; charset=utf-8"),
                                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                                "/style.css": ("style.css", "text/css; charset=utf-8")}
                    if u.path not in fichiers:
                        self.envoyer({"erreur": "Page introuvable."}, statut=404); return
                    nom, mime = fichiers[u.path]
                    self.envoyer((ROOT/"interface_segmentation_web"/nom).read_bytes(), mime)
            except (ValueError, OSError) as e:
                self.envoyer({"erreur": str(e)}, statut=400)

        def do_POST(self):
            if not self.origine_valide():
                self.envoyer({"erreur": "Origine refusée."}, statut=403); return
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Une requête JSON est nécessaire.")
                longueur = int(self.headers.get("Content-Length", "0"))
                if not 0 < longueur <= 16384: raise ValueError("Requête vide ou trop longue.")
                requete = json.loads(self.rfile.read(longueur))
                if not isinstance(requete, dict): raise ValueError("Objet JSON attendu.")
                if self.path == "/api/segmenter": self.envoyer(application.segmenter(requete))
                elif self.path == "/api/exporter": self.envoyer(application.exporter(requete.get("ids")))
                else: self.envoyer({"erreur": "Action inconnue."}, statut=404)
            except (ValueError, TypeError, KeyError, OSError) as e:
                self.envoyer({"erreur": str(e)}, statut=400)

    return Gestionnaire


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--entree", type=Path, help="RAW, image ou pile TIFF à filtrer")
    source.add_argument("--image-filtree", type=Path, help="Carte déjà filtrée : aucun nouveau Sato/Frangi")
    p.add_argument("--fond", type=Path, help="Original de même taille, pour contrôler une carte importée")
    p.add_argument("--raw-order", choices=("little", "big"))
    p.add_argument("--coupe", type=int, help="Numéro FIJI initial")
    p.add_argument("--sortie", type=Path, default=ROOT/"resultats_semiautomatiques")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--ouvrir", action="store_true", help="Ouvrir l'interface dans le navigateur")
    a = p.parse_args()
    app = None
    try:
        app = ApplicationSegmentation(a.image_filtree or a.entree or RAW_DEFAUT,
                                     a.sortie, bool(a.image_filtree), a.fond, a.raw_order, a.coupe)
        serveur = ServeurSegmentation(("127.0.0.1", a.port), creer_gestionnaire(app))
    except (OSError, ValueError) as e:
        # Un second double-clic retrouve uniquement notre interface et sa source.
        if app is not None and a.ouvrir and a.port:
            from urllib.request import urlopen
            url_existante = f"http://127.0.0.1:{a.port}"
            try:
                with urlopen(url_existante+"/api/info", timeout=1) as r:
                    info = json.load(r)
                meme_source = (info.get("application") == "segmentation-guidee-v1" and
                               info.get("source_identifiant") == app.source_identifiant)
            except (OSError, ValueError):
                meme_source = False
            if meme_source:
                app.fermer()
                print(f"Interface déjà active : {url_existante}", flush=True)
                webbrowser.open(url_existante)
                return
        if app is not None:
            app.fermer()
        p.error(str(e))
    url = f"http://127.0.0.1:{serveur.server_address[1]}"
    print(f"Segmentation guidée : {url}\nSource : {app.entree.name}\nArrêt : Ctrl+C", flush=True)
    if a.ouvrir:
        threading.Timer(.4, lambda: webbrowser.open(url)).start()
    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        serveur.server_close(); app.fermer()


if __name__ == "__main__": main()
