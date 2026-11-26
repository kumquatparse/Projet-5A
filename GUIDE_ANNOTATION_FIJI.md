# Tracer un fil de référence indépendant dans Fiji

Le paquet contient les TIFF 16 bits repris directement du volume, sans lissage, recadrage ni rotation. Pour le volume du projet, Fiji 400, 1000, 1600 et 2200 couvrent quatre positions espacées de 600 coupes. Fiji 1324 correspond à la coupe de réglage, Fiji 1578 à un cas difficile de suivi, et Fiji 1801 à la coupe du poster de King. Le tableau `validation.csv` indique l'état du tracé pour chaque coupe.

## Tracer et exporter

1. Ouvrir **un seul TIFF** du dossier `coupes/` dans Fiji. Le zoom et le contraste d'affichage sont libres. Conserver le TIFF dans son repère d'origine et laisser de côté les résultats automatiques pendant le tracé.
2. Avec **Segmented Line** ou **Freehand Line**, tracer le milieu de la même feuille en suivant ses enroulements. Partir de l'extrémité extérieure identifiable, puis suivre la feuille vers l'intérieur. Poser plus de sommets aux demi-tours et éviter de sauter à la spire voisine. La ligne doit rester ouverte, sans branche. Dans une zone où le trajet est incertain, signaler le doute dans `validation.csv`. Garder la coupe en `a_revoir` ou `illisible` si le voisinage du trait et la continuité ne suffisent pas à définir le chemin.
3. Garder la sélection de ligne active puis lancer **Plugins → Macros → Run…** et ouvrir `exporter_fil_fiji.ijm`. Choisir le dossier `traces_fiji/` du paquet. La macro y écrit le fichier de sommets de la coupe. Chaque ligne garde la position dans le tracé et les coordonnées en pixels natifs. X croît vers la droite, Y vers le bas, avec l'origine `(0, 0)` en haut à gauche. Le numéro de coupe dans le nom du TIFF commence à 1, l'index RAW correspondant commence à 0. [Fonctions de macros ImageJ](https://imagej.net/ij/developer/macro/functions.html#getSelectionCoordinates).
4. Dans `validation.csv`, renseigner l'annotateur et passer la coupe à `valide` après relecture. Utiliser `a_tracer` pour une coupe en attente, `a_revoir` pour un tracé incertain et `illisible` si la coupe ne peut pas être tracée. Garder le fichier en UTF-8 avec le point-virgule comme séparateur. Une seule ligne par coupe est attendue.

## Assembler et lancer la comparaison

Depuis la racine du projet, les commandes ci-dessous assemblent les coupes `valide` du paquet fourni. Elles produisent le CSV au format de l'évaluateur et conservent les statuts et les empreintes des fichiers dans `provenance.json`. L'assemblage peut commencer dès qu'un premier tracé est validé.

```powershell
.\.venv\Scripts\python.exe preparer_references_profils.py assembler "resultats_avancee_projet/references_independantes" --sortie references_manuelles_validees
.\.venv\Scripts\python.exe evaluer_profils_king.py "0030_9-0569/0030_9-0569.raw" --ordre little --profils "references_manuelles_validees/profils_manuels_raw.csv" --repere raw --analyses-complementaires --sortie comparaison_references_manuelles
```

Dans le bilan, garder les distances aux tracés manuels séparées des distances au poster de King. Documenter les coupes illisibles ou en attente avec le nombre effectivement mesuré. Pour une expérience d'apprentissage, fixer à l'avance les coupes de test et les conserver à part des annotations servant à régler ou entraîner le modèle. Des coupes proches du même volume restent corrélées.

Pour préparer un autre paquet, modifier la liste après `--coupes`. Sans cette option, l'export prend les sept coupes du projet.

```powershell
.\.venv\Scripts\python.exe preparer_references_profils.py exporter "0030_9-0569/0030_9-0569.raw" --ordre little --coupes 400 1000 1324 1578 1600 1801 2200 --sortie nouveau_paquet_fiji
```
