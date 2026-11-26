// Exporte les sommets x,y d'un seul fil dessine sur le TIFF actif.
if (nImages == 0)
    exit("Ouvrir un TIFF du dossier coupes.");

titre = getTitle();
if (!startsWith(titre, "fiji_") || !endsWith(titre, ".tif"))
    exit("Ouvrir un TIFF du dossier coupes.");
getDimensions(largeur, hauteur, canaux, coupes, temps);
if (canaux != 1 || coupes != 1 || temps != 1 || bitDepth() != 16)
    exit("Le TIFF doit etre une coupe 16 bits.");

type = selectionType();
if (type != 6 && type != 7)
    exit("Tracer un fil avec Segmented Line ou Freehand Line.");
getSelectionCoordinates(xs, ys);
if (xs.length < 3)
    exit("Tracer une ligne d'au moins trois sommets.");

dossier = getDirectory("Choisir le dossier traces_fiji du paquet");
nom = substring(titre, 0, lengthOf(titre) - 4);
chemin = dossier + nom + "_points.csv";
if (File.exists(chemin)) {
    if (!getBoolean("Remplacer le trace existant de " + titre + " ?"))
        exit("Trace conserve.");
}

csv = "image,largeur,hauteur,ordre,x,y\n";
for (i = 0; i < xs.length; i++) {
    csv += titre + "," + largeur + "," + hauteur + "," + i + ",";
    csv += d2s(xs[i], 6) + "," + d2s(ys[i], 6) + "\n";
}
File.saveString(csv, chemin);
showMessage("Trace exporte", xs.length + " sommets sauvegardes dans\n" + chemin);
