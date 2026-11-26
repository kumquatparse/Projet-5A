"""Compose la revue de campagne et les figures du prototype U-Net."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tifffile


def police(taille=16):
    try:
        return ImageFont.truetype("arial.ttf", taille)
    except OSError:
        return ImageFont.load_default()


def vue(chemin, probabilite=False):
    if chemin.suffix.lower() in (".tif", ".tiff"):
        pixels = tifffile.imread(chemin)
    else:
        with Image.open(chemin) as im:
            pixels = np.asarray(im.convert("RGB"))
    if probabilite:
        pixels = np.uint8(matplotlib.colormaps["magma"](np.clip(pixels, 0, 1))[..., :3]*255)
    pixels = pixels.transpose(1, 0, 2)
    if pixels.shape[:2] == (900, 900):
        pixels = pixels[120:720]
    return Image.fromarray(pixels).resize((300, 200), Image.Resampling.LANCZOS)


def choisir_annotation(campagne, bilan):
    lignes = bilan["coupes"]
    retenus = {}
    def ajouter(ligne, raison):
        retenus.setdefault(ligne["coupe_fiji"], dict(ligne, raison_selection=raison))
    for ligne in lignes:
        if ligne["statut"] != "proposition_a_verifier":
            ajouter(ligne, "rejet du modèle")
        elif ligne["coupe_fiji"] in (400, 1000, 1600, 1801, 2200):
            ajouter(ligne, "coupe repère ; vérifier surtout les couches manquées")
    acceptes = [x for x in lignes if "fraction_estimee" in x]
    for ligne in sorted(acceptes, key=lambda x: -x["fraction_estimee"])[:5]:
        ajouter(ligne, "beaucoup de longueur peu soutenue")
    for indice in np.rint(np.linspace(0, len(lignes)-1, 12)).astype(int):
        ajouter(lignes[indice], "diversité de position dans le volume")
    with (campagne/"selection_annotation_prioritaire.csv").open("w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, fieldnames=["coupe_fiji", "raison_selection", "split_z", "statut"])
        table.writeheader()
        for ligne in sorted(retenus.values(), key=lambda x: x["coupe_fiji"]):
            table.writerow({k: ligne[k] for k in table.fieldnames})
    return len(retenus)


def vue_ensemble(campagne, bilan):
    from tester_fil_unique_volume import vignette
    lignes = bilan["coupes"]
    canvas = Image.new("RGB", (1728, 46+((len(lignes)+7)//8)*163), "white")
    d = ImageDraw.Draw(canvas)
    d.text((12, 8), f"{len(lignes)} coupes — fils proposés à vérifier ; aucune précision anatomique mesurée", font=police(), fill="#16354b")
    for i, entree in enumerate(lignes):
        x, y = 12+(i%8)*214, 42+(i//8)*163
        accepte = entree["statut"] == "proposition_a_verifier"
        canvas.paste(vignette(campagne/entree["dossier"], accepte, (200, 133)), (x, y))
        texte = f"Fiji {entree['coupe_fiji']} : "
        texte += f"{entree['nombre_traversees']} bandes" if accepte else "rejet"
        d.text((x, y+136), texte, font=police(13), fill="#16354b" if accepte else "#ad2929")
    canvas.save(campagne/f"vue_ensemble_{len(lignes)}.png")


def figures_synthetiques(dossier):
    bilan = json.loads((dossier/"bilan_apprentissage.json").read_text(encoding="utf-8"))
    historique = bilan["historique"]
    iterations = [x["iteration"] for x in historique]
    dice = [x["dice_validation_synthetique"] for x in historique]
    meilleur = historique[int(np.argmax(dice))]["iteration"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    axes[0].plot(iterations, [x["perte"] for x in historique], "o-", color="#266e9d")
    axes[0].set(xlabel="Itération", ylabel="Perte", title="Apprentissage synthétique")
    axes[1].plot([0]+iterations, [bilan["dice_validation_initial"]]+dice, "o-", label="Validation synthétique")
    axes[1].scatter([meilleur], [bilan["dice_test_synthetique"]], color="#d67524", marker="*", s=110,
                    label="Test synthétique final (32 images)")
    axes[1].set(xlabel="Itération", ylabel="Dice", ylim=(0, 1), title="Aucun score de précision sur le RAW")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(dossier/"courbe_apprentissage.png", dpi=160)
    plt.close(fig)
    canvas = Image.new("RGB", (800, 6*290+50), "white")
    d = ImageDraw.Draw(canvas)
    for j, titre in enumerate(("Image synthétique", "Centre géométrique vrai", "Probabilité U-Net")):
        d.text((12+j*264, 10), titre, font=police(), fill="#16354b")
    for i in range(6):
        with Image.open(dossier/f"test_synthetique_{i+1:02d}.png") as im:
            im = im.convert("RGB")
            largeur = im.width//3
            for j in range(3):
                panneau = im.crop((j*largeur, 0, (j+1)*largeur, im.height)).resize((256, 256))
                canvas.paste(panneau, (8+j*264, 40+i*290))
        d.text((12, 300+i*290), f"Test indépendant synthétique {i+1}", font=police(), fill="#53636e")
    canvas.save(dossier/"exemples_test.png")
    return bilan


def planches_reelles(campagne, dossier):
    provenance = json.loads((dossier/"provenance.json").read_text(encoding="utf-8"))
    essais = provenance["essais_fil_unique"]
    for page in range((len(essais)+3)//4):
        selection = essais[page*4:(page+1)*4]
        canvas = Image.new("RGB", (960, 1040), "white")
        d = ImageDraw.Draw(canvas)
        for j, texte in enumerate(("Modèle géométrique", "U-Net : probabilité (0 à 1)", "Guidage U-Net + fil unique")):
            d.text((12+j*320, 10), texte, font=police(), fill="#16354b")
        for i, essai in enumerate(selection):
            nom = f"coupe_{essai['coupe_fiji']:05d}"
            original = campagne/nom/"original.png"
            classique = campagne/nom/"fil/fiabilite_fil_unique.png"
            hybride = dossier/nom/"fiabilite_fil_unique.png"
            images = [vue(classique if classique.is_file() else original),
                      vue(dossier/f"{nom}_probabilite.tif", probabilite=True),
                      vue(hybride if hybride.is_file() else original)]
            for j, im in enumerate(images):
                canvas.paste(im, (10+j*320, 42+i*248))
            titre = f"Fiji {essai['coupe_fiji']} — "
            titre += "proposition expérimentale à vérifier" if hybride.is_file() else "parcours rejeté par le modèle"
            d.text((12, 248+i*248), titre, font=police(), fill="#16354b")
        canvas.save(dossier/f"revue_deeplearning_{page+1:02d}.png")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campagne", type=Path, default=Path("resultats_campagne_fil_unique"))
    parser.add_argument("--deeplearning", type=Path, default=Path("resultats_deeplearning"))
    parser.add_argument("--cartes-raw", type=Path)
    args = parser.parse_args()
    bilan = json.loads((args.campagne/"bilan_campagne.json").read_text(encoding="utf-8"))
    selection = choisir_annotation(args.campagne, bilan)
    vue_ensemble(args.campagne, bilan)
    apprentissage = figures_synthetiques(args.deeplearning/"synthetique")
    essais = planches_reelles(args.campagne, args.cartes_raw or args.deeplearning/"cartes_raw")
    synthese = {"coupes_testees": bilan["nombre_coupes"],
                "fils_topologie_valide": bilan["propositions_topologie_valide"],
                "rejets": bilan["rejets_modele"], "erreurs_techniques": bilan["erreurs_techniques"],
                "annotations_corrigees_validees": bilan["annotation_humaine_validee"],
                "coupes_selection_annotation": selection,
                "dice_test_synthetique": apprentissage["dice_test_synthetique"],
                "coupes_prediction_unet": essais["nombre_images"],
                "precision_raw_mesuree": None,
                "conclusion": "Un fil peut sauter des couches ; ni la topologie ni le score synthétique ne valident le RAW."}
    (args.campagne/"synthese_deeplearning.json").write_text(json.dumps(synthese, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(synthese, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
