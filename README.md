# Détection automatique des couches d'une tablette repliée

[Studio Tablette](studio_tablette/README.md) réunit les analyses, l’aperçu des
coupes et les ressources de la CDR. Son lanceur Windows est
`StudioTablette.exe` à la racine du projet.

## Application de bureau Windows

L’interface principale est une fenêtre native **Tkinter**, avec aperçu des
coupes RAW/TIFF, formulaires des analyses, journal en direct, annulation et
lecture des résultats. Le lancement standard n’ouvre aucun navigateur et ne
démarre aucun serveur HTTP.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements_reproductibilite.txt
powershell -ExecutionPolicy Bypass -File .\studio_tablette\windows\Compiler.ps1
.\StudioTablette.exe
```

On peut aussi lancer directement `.\.venv\Scripts\python.exe -m studio_tablette`.
Le double-clic sur `Lancer_Studio.cmd` ouvre la même fenêtre sans console,
y compris si la politique Windows bloque le lanceur `.exe` non signé.
Python 3.10 ou plus récent, avec Tcl/Tk, est nécessaire. L’exécutable est un
lanceur : il accompagne les sources et leur environnement Python.
L’apprentissage U-Net utilise les dépendances optionnelles de
`requirements_deeplearning.txt`.

Le dépôt contient les sources et quelques images d’exemple dans `exemples/`.
Les volumes RAW, les résultats de recherche et les ressources CDR restent
locaux et sont exclus de Git. Pour travailler sur un volume, choisir son RAW
et conserver son fichier `.raw.info` à côté. Les analyses avec référence King
demandent de sélectionner les CSV et images de référence disponibles localement.

L’ancienne interface navigateur reste disponible explicitement avec `--web`.
Le module historique de segmentation guidée par clic reste une interface web
séparée ; il n’est pas intégré à la nouvelle fenêtre native.

Consulter le [guide de l’application](studio_tablette/README.md).

Le [protocole révisé Sato et Frangi](resultats_protocole/README.md) compare les
deux filtres à entrée identique. Il contient le balayage des paramètres Frangi,
les essais morphologiques, les temps et la mesure quantitative sur le tracé
du poster de King recalé sur Fiji 1801.

La [mise en pratique des remarques](resultats_avancee_projet/README.md) compare
les filtres jusqu'au fil unique, teste la détection de plis faibles et fournit
les commandes pour comparer les fils exportés à des tracés Fiji.

## Campagne sur le volume et prototype U-Net

La [comparaison reproductible des deux méthodes](BILAN_CAMPAGNE_APPRENTISSAGE.md#comparaison-reproductible-et-contrôle-des-plis-du-rouleau)
ajoute un contrôle des demi-tours et un suivi aller-retour entre coupes. La
variante à plusieurs inclinaisons (`--strategie-fil robuste`) rattrape certains
plis faiblement visibles et en perd sur d’autres coupes. La méthode historique
reste le réglage par défaut.

Le fil unique a été testé sur **65 coupes réparties dans le volume** :
61 propositions respectent les contraintes géométriques, 4 sont rejetées.
La revue révèle encore des couches sautées ; ces nombres ne mesurent pas la
précision anatomique.

Un petit U-Net a également été entraîné sur des courbes synthétiques connues,
puis essayé comme guidage sur huit vraies coupes. Son Dice de test de 0,857
concerne **uniquement le synthétique**. Aucun gain sur le RAW n'est établi.
Les images et préannotations à corriger sont préparées pour 65 coupes, avec
une sélection prioritaire de 24 cas et un découpage en blocs Z.

[Bilan et commandes](BILAN_CAMPAGNE_APPRENTISSAGE.md) ·
[Voir les 65 coupes](resultats_campagne_fil_unique/vue_ensemble_65.png) ·
[Essais du réseau sur le RAW](resultats_deeplearning/inference_complete/revue_deeplearning_02.png).

## Nouveau : suivi des bandes sans clic

**Le mode par défaut produit maintenant un seul fil continu.** L'axe du rouleau
et les traversées des bandes sont estimés depuis l'image, puis un parcours en
spirale est ajusté en conservant leur ordre.

```powershell
.\.venv\Scripts\python.exe segmentation_automatique.py "0030_9-0569/0030_9-0569.raw" --raw-order little --coupes 1801 --moyenne-z 3 --moyenne-tangente 18 --un-seul-fil --sortie mon_fil_unique
```

[Voir le fil unique](resultats_un_fil/fil_unique_vue.png) ·
[Zones de faible signal](resultats_un_fil/fiabilite_fil_unique_vue.png) ·
[Coordonnées ordonnées](resultats_un_fil/coupe_01801/fil_unique.csv).
Sur Fiji 1801 : environ 5 748 px, une composante, deux extrémités, aucune branche
et aucun croisement détecté. Les zones peu soutenues restent des estimations.

L'option `--fragments` conserve l'ancien mode décrit ci-dessous.

`segmentation_automatique.py` sélectionne les points de départ sur les crêtes
fiables de la réponse Sato ou Frangi, suit dans les deux sens et évite les
lignes déjà retenues. Il n'utilise ni coordonnées fixées à la main ni poster.

```powershell
.\.venv\Scripts\python.exe segmentation_automatique.py "0030_9-0569/0030_9-0569.raw" --raw-order little --coupes 1801 --fragments --sortie mon_essai_auto
```

[Guide du mode automatique](GUIDE_SEGMENTATION_AUTOMATIQUE.md) ·
[Comparaison avec le poster](resultats_automatiques_sato/comparaison_fiji_1801.png) ·
[Résultats sur cinq coupes](resultats_automatiques_sato/apercu_coupes.png)

Sur Fiji 1801, le calcul Sato retrouve 84,1 % du repère à moins de 12 px, mais
produit encore 22 fragments. Le tracé rouge intitulé « Andrew · profil du
poster » est le dessin existant numérisé, pas une détection sur les gris.
Le suivi automatique n'a pas encore sa continuité. Les résultats, tolérances
et limites sont détaillés dans le guide. La suite complète compte 101 tests.

Le mode `--fragments --moyenne-z 3 --moyenne-tangente 18 --continuite` ajoute une moyenne
sur sept coupes, une moyenne dans la direction des bandes, puis des raccords
entre extrémités compatibles. Sur Fiji 1801, le plus long contour passe de
896 à 2 013 px ; il reste 19 courbes séparées.
[Comparaison avant/après](resultats_moyenne_directionnelle/comparaison_avant_apres.png).

## Segmentation guidée par clic

Double-cliquer sur **`Lancer_segmentation.cmd`**, ou ouvrir
http://127.0.0.1:8765 si le serveur est déjà actif.

L'interface présente l'image filtrée Sato ou Frangi et le contrôle sur l'original.
Un clic par couche lance le suivi dans les deux sens et produit une bande
segmentée et un contour ordonné. Les courtes ruptures prédites sont distinguées.
Le calcul s'appuie sur la réponse filtrée, y compris pour les directions.

Le [guide de segmentation](GUIDE_SEGMENTATION.md) décrit les réglages, l'import
d'une carte déjà filtrée, les exports et les limites. Cette version travaille
coupe par coupe, sans propagation automatique des sélections dans le volume.
Les contrôles du suivi guidé et de l'interface font partie des **101 tests actuels**.

```powershell
.\.venv\Scripts\python.exe interface_segmentation.py --ouvrir
```

## Détection automatique sans clic

Ce programme traite les coupes tomographiques de la tablette de plomb. Il cherche
les lignes claires correspondant aux couches repliées, y compris les lignes
internes. Il produit un masque des bandes détectées et leur squelette d'un pixel.
Le mode `--continuite` ajoute une estimation de largeur, un champ de directions
et des raccords courbes prédits entre fragments compatibles.
Les paramètres sont communs aux images ; les seuils sont calculés automatiquement
pour chaque coupe. Il n'y a pas de sélection manuelle de points.

## Extraire un substack pour ImageJ/FIJI

Le script `extraire_substack.py` exporte un intervalle **inclusif**, numéroté
comme dans FIJI, en TIFF multipage ImageJ. Les pixels uint16 sont conservés
sans normalisation ni filtrage, et l'export relu est comparé au RAW.

```powershell
.\.venv\Scripts\python.exe extraire_substack.py "0030_9-0569\0030_9-0569.raw" --raw-order little --debut 2190 --fin 2210 --sortie "output\substacks\substack_2190_2210.tif"
```

Ouvrir le TIFF dans FIJI avec **File > Open**, puis parcourir les 21 coupes.
La coupe 11 du substack correspond à la coupe 2200 du volume source.
Le fichier JSON voisin donne la correspondance complète des numéros.
Les distances restent en pixels : la taille physique des voxels est inconnue.
Le script refuse d'écraser un export existant.

## Frangi avec les paramètres de « Travaux en cours »

Le mode `--filtre frangi` utilise le portage 2D du noyau ImageJ Ops 2.2.0,
et non la fonction `skimage.filters.frangi` de l'ancien essai exploratoire.
Les pages 7-9 et 12 du document donnent `spacing 1,1` et `scale 2,5` : il
s'agit de **deux échelles entières, 2 et 5**, et non d'un sigma décimal 2,5.
Les deux variantes de l'option gaussienne ont été exécutées sur les quatre coupes.

```powershell
.\.venv\Scripts\python.exe detection_tablette.py "0030_9-0569\0030_9-0569.raw" --raw-order little --coupes 400 1000 1600 2200 --suivi-z --filtre frangi --frangi-echelles 2 5 --frangi-spacing 1 1 --frangi-gauss --filtrage-branches fort --longueur-min-courbe 80 --sortie resultats_frangi_gauss
```

Pour la seconde variante, remplacer `--frangi-gauss` par `--no-frangi-gauss`
et choisir `--sortie resultats_frangi_sans_gauss`.

Le calcul conserve les intensités d'origine pour la constante ImageJ `c=15`
(beta=0,5). Il enregistre chaque carte dans `frangi_echelle_2.tif` et
`frangi_echelle_5.tif`. Le maximum des deux cartes est une convention du projet
pour obtenir un seul masque ; la commande ImageJ produit une sortie par échelle.
`reponse_filtre_brute.tif` conserve ce maximum ;
`reponse_filtre_normalisee.tif` contient la carte effectivement seuillée.
`reponse.png` est uniquement sa version de visualisation sur 8 bits.

Le noyau numérique suit [le code ImageJ Ops 2.2.0](https://github.com/imagej/imagej-ops/blob/imagej-ops-2.2.0/src/main/java/net/imagej/ops/filter/vesselness/DefaultFrangi.java).
Le lissage gaussien SciPy est calculé en flottant : l'égalité pixel à pixel avec
FIJI n'est pas validée. Les différences de noyaux et d'arrondi sont documentées.
La licence du calcul d'origine est dans `licenses/ImageJ2-BSD.txt`.
La variante `spacing 1,1,1 / scale 5` de la page 11 décrit une configuration
à trois coordonnées ; elle n'est pas présentée comme un essai 3D réalisé ici.

Les étapes de suivi et de suppression des branches sont les mêmes que pour
Sato, avec la réponse Frangi utilisée dans n et n-1. Le recalage, les directions
et la largeur apparente utilisent toujours le gris comme décrit plus bas.
Le mode Sato reste le défaut et les anciennes sorties sont conservées.

La campagne accompagnant l'ajout de Frangi comptait **53 tests** (les 45
précédents et 8 spécifiques à Frangi). La segmentation guidée et l'interface
portent ensuite ce total à 68, le suivi sans clic ajoute 5 contrôles, puis
les moyennes et raccords en ajoutent 7, puis le fil unique en ajoute 4 : 84.
La campagne de volume, le guidage appris et le prototype U-Net portent ensuite
la suite complète à 94 tests. Le protocole de validation, la reprise de campagne
et les contrôles du nouvel entraînement portent ce total à 101.

## Filtrage fort des branches - détail

La commande applique désormais **`--filtrage-branches fort` par défaut**.
Le nouveau module `filtrage_courbes.py` transforme les réseaux ramifiés en
courbes séparées : il choisit deux continuations par jonction d'après la
direction, le signal et la longueur de support, coupe les autres départs, puis
retire les fragments trop courts et les courbes ouvertes très sinueuses.
Les courbes fermées lisses sont conservées.

```powershell
.\.venv\Scripts\python.exe detection_tablette.py "0030_9-0569\0030_9-0569.raw" --raw-order little --coupes 400 1000 1600 2200 --suivi-z --filtrage-branches fort --longueur-min-courbe 80 --sortie resultats_sans_branches
```

Le seuil de longueur est fixé à 80 pixels par défaut. Le filtrage est appliqué
à la détection de n, à la référence n-1, après le guidage temporel et après les
raccords spatiaux si ceux-ci sont activés. L'état transmis à n+1 est nettoyé lui
aussi. Le tracé exporté est contrôlé pour ne contenir aucun point de degré 3 ou
plus dans le graphe à huit voisins sans diagonales redondantes.

Cette suppression forte peut créer des coupures et retirer des portions utiles.
Elle ne garantit pas l'identité physique des couches. `--longueur-min-courbe 45`
garde davantage de petites courbes, et `--filtrage-branches aucun` reproduit la
configuration historique sans ce nettoyage.

Sur les quatre coupes, les jonctions du résultat suivi passent de 55, 21, 66 et
196 à zéro. Les images sont dans
[la vue des quatre coupes filtrées](resultats_sans_branches/vue_ensemble_sans_branches.png)
et [la comparaison de la coupe 2200](resultats_sans_branches/comparaison_coupe_2200.png).
Les décisions et pertes de longueur sont décrites dans chaque
`bilan_filtrage_branches.json`.

Pour une utilisation directe en Python, `detecter_couches` reste la primitive
brute ; appeler ensuite `filtrer_resultat(resultat, longueur_min=80)` du module
`filtrage_courbes` pour appliquer le même nettoyage à cette détection.

## Essayer sur l'image du PDF

Depuis le dossier du projet, dans PowerShell :

```powershell
python -m pip install -r requirements.txt
python detection_tablette.py exemples/coupe_1324.png --sortie resultats --bord 12
```

Un environnement `.venv` contenant les dépendances a déjà été préparé ici. Pour
l'utiliser directement :

```powershell
.\.venv\Scripts\python.exe detection_tablette.py exemples/coupe_1324.png --sortie resultats --bord 12
```

L'exemple est l'image 1324 extraite de la page 2 du PDF fourni, pas une coupe RAW
originale. La marge de 12 pixels retire le bord artificiel de cette illustration.
Sur vos coupes originales, commencez sans `--bord` pour ne pas couper la tablette.

Pour un dossier de coupes ou une pile TIFF multipage :

```powershell
python detection_tablette.py "mes_coupes" --sortie resultats_volume
python detection_tablette.py "volume.tif" --sortie resultats_volume
```

Les coupes sont traitées successivement, sans charger tout le volume en mémoire.
Les niveaux de gris 8 bits, 16 bits et flottants sont acceptés. Un dossier est
parcouru sans récursion. Chaque image ou page TIFF donne un sous-dossier distinct.

## Lire directement le volume RAW original

Le module `volume_raw.py` lit les dimensions et le type des pixels dans le
fichier `.raw.info` adjacent, contrôle la taille exacte et ouvre une carte
mémoire en lecture seule. Le volume fourni contient 2660 coupes de 900 x 900
pixels UINT16, soit 4 309 200 000 octets sans en-tête. Son ordre little endian
est fourni explicitement car le `.raw.info` ne le précise pas.

```powershell
$volumeRaw = 'C:\Users\samue\Downloads\0030_9-0569\0030_9-0569\0030_9-0569.raw'
.\.venv\Scripts\python.exe detection_tablette.py $volumeRaw --raw-order little --coupes 1324 --continuite --mode-suivi global --distance-max 450 --sortie resultats_raw
```

`--coupes` utilise les numéros FIJI à partir de 1. FIJI 1324 est donc l'indice
Python 1323, utilisé dans le nom du sous-dossier de sortie. Sans sélection, seule
la coupe centrale du RAW est traitée. `--toutes-coupes` lance tout le volume.
`--raw-shape Z Y X`, `--raw-dtype` et `--raw-offset` permettent de fournir les
informations absentes d'un fichier de description ; l'ordre des octets doit être
décrit ou donné par `--raw-order little` ou `--raw-order big`.

`--voisinage-z 3` effectue une moyenne gaussienne sur au plus sept coupes voisines
avant la détection. C'est une réduction du bruit selon z ; ce n'est pas un suivi
de surfaces 3D. Les coupes 1314, 1324 et 1334 ont été essayées avec cette option.
Les largeurs restent exprimées en pixels ; l'unité physique des voxels n'est pas
confirmée dans le descriptif du RAW.

## Utiliser la coupe précédente pour les lignes faibles

Le module `suivi_intercoupes.py` ajoute un suivi **causal de n-1 vers n**, sans
lire n+1. Il recale les images par flux optique TV-L1, projette les lignes
précédentes sur la coupe courante et abaisse les seuils dans un couloir limité.

```powershell
.\.venv\Scripts\python.exe detection_tablette.py "0030_9-0569\0030_9-0569.raw" --raw-order little --coupes 1320 1321 1322 1323 1324 1325 1326 --suivi-z --filtrage-branches fort --sortie resultats_suivi_z_filtre
```

Pour essayer seulement FIJI 1324, remplacer la liste après `--coupes` par `1324`.
Le programme lit alors FIJI 1323 et l'amorce avec une détection indépendante.
Pour une série consécutive, il réutilise ensuite l'état suivi de chaque n-1.
Un saut dans les numéros réinitialise la mémoire sur la vraie coupe n-1 du RAW.
Dans un dossier d'images, les fichiers sont triés naturellement (2 avant 10) et
la mémoire est réinitialisée si la numérotation révèle un fichier manquant.

Les étapes sont les suivantes :

1. Détecter les lignes de n indépendamment, comme auparavant.
2. Calculer le flux de n vers n-1 pour échantillonner n-1 dans le repère de n,
   ainsi qu'un flux inverse pour vérifier la cohérence aller-retour.
3. Comparer les structures par une corrélation locale normalisée, afin de
   tolérer une ligne qui pâlit. Les régions uniformes, les désaccords de
   structure et les mouvements trop importants réduisent ou annulent le prior.
4. Projeter un tube de rayon `--couloir-z 3` pixels autour du tracé précédent.
   Dans ce tube seulement, les pixels peuvent dépasser un seuil bas réduit à
   0,3 fois le seuil bas ordinaire. Une amorce soutenue par le prior doit aussi
   dépasser 0,15 fois le seuil haut, sans descendre sous le seuil bas réduit.
5. Conserver les détections indépendantes et ajouter les portions faibles
   admissibles. Chaque ajout reçoit une confiance décroissante et un âge.
6. Arrêter la propagation après `--memoire-z 5` coupes sans observation
   indépendante, ou plus tôt si le signal ou le recalage n'est plus compatible.

`--deplacement-z-max 6` limite le mouvement entre deux coupes, en pixels.
Les raccords de Bézier du mode `--continuite` ne sont pas utilisés comme source
pour n+1. On peut combiner les deux options : le guidage n-1 est appliqué d'abord,
puis les raccords géométriques sont calculés séparément. Le suivi causal refuse
`--voisinage-z` non nul, car ce lissage utilise aussi des coupes futures.

Dans chaque dossier de coupe, les fichiers supplémentaires sont :

| Fichier | Contenu |
| --- | --- |
| `squelette_independant.png` | Détection de n sans mémoire |
| `squelette_suivi_z.png` | Tracé après guidage par n-1 |
| `lignes_recuperees_z.png` | Points du tracé suivi hors du masque indépendant |
| `prior_n_moins_1.png` | Influence projetée de la coupe précédente |
| `superposition_suivi_z.png` | Rouge : indépendant ; vert : guidé par n-1 |
| `recalage_z.npz` | Flux en pixels y/x, fiabilité et erreur aller-retour |
| `bilan_suivi_z.json` | Source n-1, amorçage, âges et nombres de pixels/fragments |

L'essai historique **sans filtrage des branches** (`--filtrage-branches aucun`),
enregistré dans `resultats_suivi_z`, sur FIJI 1320 à 1326 récupère de 61 à 273 pixels de tracé par
coupe. Pour FIJI 1324, 202 pixels sont guidés hors du masque indépendant et le
nombre de fragments passe de 12 à 9. Ce sont des indicateurs de continuité,
pas des mesures de précision sur une vérité terrain. Des petites branches
peuvent aussi être propagées ; la mémoire limitée réduit ce risque sans
supprimer toutes les erreurs. Une longue ligne absente de n-1 et de n ne peut
pas être retrouvée par ce seul mécanisme.

Le rapport PDF existant décrit l'état antérieur à ce module. Ses empreintes et
sa campagne de 24 tests sont conservées. Le code actuel comporte 101 tests.

### Essais sur quatre positions éloignées

Les coupes FIJI 400, 1000, 1600 et 2200 ont été testées avec leurs références
respectives 399, 999, 1599 et 2199. La mémoire est réinitialisée sur chaque paire
pour ne pas propager directement entre des positions éloignées de 600 images.

```powershell
.\.venv\Scripts\python.exe detection_tablette.py "0030_9-0569\0030_9-0569.raw" --raw-order little --coupes 400 1000 1600 2200 --suivi-z --filtrage-branches aucun --sortie resultats_tests_4_coupes
```

La [vue des quatre résultats](resultats_tests_4_coupes/vue_ensemble_4_coupes.png)
et les [comparaisons avant et après](resultats_tests_4_coupes/comparaison_4_coupes.png)
sont accompagnées d'une [analyse qualitative](resultats_tests_4_coupes/ANALYSE_4_COUPES.md).
Le gain est modeste sur 400 et 1600, faible sur 1000. La coupe 2200 reste très
ramifiée : l'ajout de tracés n'y valide pas une meilleure séparation des feuilles.

## Principe de l'algorithme

1. **Normalisation** entre les percentiles 1 et 99,5, sans réduire d'abord les
   données 16 bits en 8 bits. Une image constante donne un résultat vide.
2. **Lissage gaussien léger**, sigma = 0,7 pixel, pour atténuer le bruit.
3. **Filtre de Sato multi-échelle**, sigmas = 1, 2, 3, 4 et 6 pixels. À chaque
   pixel, on conserve la réponse maximale entre ces échelles. Le filtre renforce
   les lignes courbes lumineuses quelle que soit leur direction dans la coupe.
4. **Seuillage d'Otsu et hystérésis** : le seuil haut est calculé par Otsu ; le
   seuil bas vaut 0,4 fois le seuil haut. Une région dépassant le seuil bas est
   conservée si elle contient un pixel dépassant le seuil haut. La connexité
   inclut les diagonales : huit voisins.
5. **Suppression des petits fragments** de moins de 80 pixels de surface.
6. **Squelettisation** du masque pour obtenir un tracé fin des bandes retenues.

Il n'y a ni remplissage global des trous, ni sélection du seul plus grand objet,
ni fermeture morphologique : ces opérations peuvent effacer des plis internes ou
fusionner des couches proches. Le squelette est le milieu d'une bande détectée,
pas une mesure exacte de ses deux interfaces physiques.

## Fichiers produits

Dans chaque sous-dossier de résultats :

| Fichier | Contenu |
| --- | --- |
| `reponse.png` | Intensité de la réponse de Sato, ramenée entre 0 et 255 |
| `masque.png` | Bandes retenues, blanc = détection, noir = fond |
| `squelette.png` | Tracés d'un pixel, utilisables dans FIJI |
| `superposition.png` | Tracés en rouge sur la coupe normalisée |
| `points.csv` | Points `fragment,x,y`, origine en haut à gauche |
| `parametres.json` | Paramètres, seuils, durée et nombre de fragments |

Le CSV contient des points non ordonnés le long des courbes. Le numéro de fragment
est une composante connexe dans une coupe ; il ne représente pas une couche
physique et n'est pas suivi entre coupes. Les PNG sont des sorties de contrôle :
le programme ne modifie pas les images sources.

## Suivre une bande avec une épaisseur et une direction

Pour essayer la nouvelle version :

```powershell
.\.venv\Scripts\python.exe detection_tablette.py exemples/coupe_1324.png --sortie resultats_suivi --bord 12 --continuite --distance-max 400
```

Le calcul supplémentaire est dans `suivi_couches.py` :

1. **Direction locale** : calcul de la Hessienne à plusieurs échelles. Sa
   direction tangentielle donne l'orientation de la ligne, modulo 180 degrés.
   Une mesure de fiabilité diminue dans les zones sans direction marquée.
2. **Largeur apparente** : échantillonnage du profil d'intensité le long de la
   normale à la ligne. Les deux passages à mi-hauteur du pic donnent une largeur
   en pixels (FWHM). Une mesure insuffisamment contrastée reste indéterminée.
3. **Direction de sortie** : estimation de la tangente de chaque extrémité par
   une régression quadratique sur les derniers points du fragment. Les petites
   branches de moins de 10 pixels aboutissant à une jonction sont d'abord retirées.
4. **Prédiction du raccord** : recherche de courbes de Bézier respectant les deux
   tangentes. Le score combine le signal de Sato, les directions de l'image,
   la longueur, l'alignement des bouts et la ressemblance des largeurs.
5. **Vérification** : les bouts doivent pointer vers le trou (tolérance de
   50 degrés), les largeurs doivent être dans un rapport inférieur ou égal à 2,
   la distance doit être admissible et le ruban ne doit pas traverser une autre
   bande déjà observée. Un bout sert à un seul raccord. Les appariements proches
   en score restent ouverts plutôt que d'imposer une association indécidable.
6. **Export ordonné** : les courbes sont parcourues dans l'ordre pour exporter
   leur abscisse, leur centre, leur tangente et leurs deux limites estimées.

La distance maximale est de **250 pixels par défaut**. L'exemple ci-dessus la
porte à 400 pour étudier les grandes ruptures de cette illustration. Augmenter
cette distance peut augmenter le nombre de raccords possibles et l'ambiguïté.
`--largeur-max 50` fixe l'étendue totale du profil transversal, en pixels ; ce
n'est pas une épaisseur imposée au plomb.

Les sorties supplémentaires sont :

| Fichier | Contenu |
| --- | --- |
| `directions.png` | Tangentes en cyan sur les parties observées |
| `superposition_continuite.png` | Rouge : observé ; orange : raccord prédit |
| `superposition_ruban.png` | Bande d'épaisseur apparente estimée, en bleu |
| `squelette_observe.png` | Détection après retrait des petites branches |
| `prediction.png` | Uniquement les pixels ajoutés par prédiction |
| `squelette_continu.png` | Union des parties observées et des raccords retenus |
| `ruban_estime.png` | Ruban reconstruit à partir des centres et largeurs |
| `largeur_apparente_px.tif` | Largeur flottante au centre des bandes, NaN ailleurs ou si inconnue |
| `champs_directions.npz` | Angle en radians depuis l'axe x, y vers le bas, et fiabilité |
| `courbes_ordonnees.csv` | Centre, tangente, largeur, deux limites et origine observée/prédite |
| `raccords.json` | Géométrie et score des raccords retenus |
| `propositions_raccords.json` | Décision sur les candidats géométriquement admissibles |
| `bilan_suivi.json` | Fragments avant/après, extrémités et jonctions restantes |

**La FWHM mesure la largeur d'une bande de contraste dans l'image, pas encore
l'épaisseur physique de la feuille de plomb.** Un pic clair peut représenter une
interface ou un artefact de reconstruction. L'épaisseur physique nécessite les
coupes originales, la taille des voxels et une validation des deux interfaces.
Le suivi travaille actuellement dans une grille 2D à pixels supposés carrés.
La fiabilité du champ de directions est un indicateur d'anisotropie locale, pas
une probabilité calibrée. Le score d'un raccord est également un critère de
comparaison, pas une probabilité d'association correcte.

Les courbes restent séparées aux jonctions. Le programme ne force pas un contour
fermé et ne relie pas deux bouts appartenant déjà au même fragment. Une courbe
exportée n'est donc pas nécessairement une feuille entière prête à dérouler.
Les parties prédites et leurs largeurs interpolées doivent être validées avec
les coupes voisines avant de servir au déroulement virtuel.

Sur l'illustration fournie, avec la commande ci-dessus, deux raccords sont
proposés : le nombre de fragments passe de 12 à 10. Des discontinuités et des
jonctions restent présentes. Ce résultat ne donne donc pas encore une feuille
complète prête à être déroulée ; les coupes originales voisines sont nécessaires
pour lever les principales ambiguïtés.

### Comparer les raccords par une sélection globale

Le choix local peut consommer une extrémité nécessaire à une autre couche.
L'option `--mode-suivi global` sélectionne conjointement un ensemble de raccords
à partir des mêmes candidats géométriques. Une optimisation binaire impose un
seul usage de chaque bout et interdit les collisions entre les rubans prédits.
Le coût d'un bout laissé libre est fixé à 1 ; chaque candidat a son score de
signal, de longueur, d'orientation et de largeur. Les annotations manuelles
ne sont pas utilisées par cette optimisation.

```powershell
.\.venv\Scripts\python.exe detection_tablette.py exemples/coupe_1324.png --sortie resultats_global --bord 12 --continuite --distance-max 450 --mode-suivi global
```

Sur cette illustration, ce mode propose huit raccords et passe de 12 à
4 fragments. Ce nombre plus faible ne prouve pas que les couches sont associées
correctement. Certaines associations diffèrent des traits verts proposés par
l'utilisateur ; cette variante reste à comparer à une référence corrigée.
Le mode `local` reste le réglage par défaut.

`extremites_numerotees.png` donne les numéros des bouts sur la coupe et
`extremites.json` leurs coordonnées. Les fichiers de raccords donnent aussi
`extremite_depart` et `extremite_arrivee`. Ces numéros ne valent que pour la
coupe et les paramètres de détection utilisés ; ils ne suivent pas une couche
dans le volume. Le code ne suppose aucun couple particulier de numéros.

## Réglages utiles

| Paramètre | Valeur initiale | Effet |
| --- | --- | --- |
| `--sigmas` | `1 2 3 4 6` | Échelles en pixels, à ajuster à l'épaisseur apparente des lignes |
| `--facteur-seuil` | `1` | Plus petit : plus sensible, avec davantage de bruit |
| `--ratio-bas` | `0.4` | Plus petit : prolonge les zones faibles reliées aux zones fortes, avec risque de ponts |
| `--taille-min` | `80` | Plus grand : supprime davantage de fragments courts ; taille mesurée avant squelettisation |
| `--contraste-local` | désactivé | Active CLAHE avant le lissage ; peut amplifier le bruit |
| `--lignes-sombres` | désactivé | Détecte les lignes sombres au lieu des lignes claires |
| `--bord` | `0` | Marge ignorée ; ne pas l'activer si une couche touche le bord |

Par exemple, pour récupérer des portions plus faibles :

```powershell
python detection_tablette.py "coupe.tif" --sortie essai_sensible --facteur-seuil 0.8 --taille-min 40
```

Depuis un autre programme Python :

```python
import numpy as np
from PIL import Image
from detection_tablette import detecter_couches

with Image.open("coupe.tif") as image:
    resultat = detecter_couches(np.asarray(image))

masque = resultat["masque"]        # tableau booléen 2D
lignes = resultat["squelette"]    # tableau booléen 2D
```

## Validation et limites

Cette version a été exécutée sur l'illustration du PDF et sur des images
synthétiques avec des plis séparés. Les 101 contrôles de la suite de tests
passent : détection, rotation, données 16 bits, TIFF multipage, directions,
largeur gaussienne connue, raccord courbe, continuité de bandes interrompues,
séparation des couches, refus des collisions, export ordonné et sélection
globale sous contraintes de disponibilité des bouts et de largeur. Pour les relancer :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -p "test_*.py" -v
```

La superposition montre les portions
détectées ; des ruptures et des branches parasites restent présentes dans les
zones peu contrastées ou très texturées. Les résultats sur une illustration ne
constituent pas une validation sur les 2660 coupes originales.

Pour valider sur vos données, annoter des coupes originales représentatives
(plis serrés, bruit, faible contraste, feuille presque parallèle à la coupe).
Choisir les paramètres sur une partie de ces coupes puis mesurer la précision et
le rappel sur des coupes laissées de côté, avec une tolérance de distance en
pixels définie à l'avance. Il faut aussi inspecter les fusions entre couches et
les ruptures, pas seulement compter les pixels détectés.

Le traitement est indépendant pour chaque coupe. Il ne garantit pas de retrouver
toutes les couches, notamment lorsqu'une feuille apparaît comme une zone large
plutôt qu'une ligne, ni de séparer des couches jointives. La reconstruction et le
déroulement virtuel nécessitent ensuite une association des tracés entre coupes
et une segmentation des surfaces tenant compte de la continuité 3D. Le filtre
Sato 3D recherche des tubes ; l'appliquer directement au volume n'est pas une
solution équivalente pour segmenter des feuilles.

## Références des fonctions

- [Sato dans scikit-image](https://scikit-image.org/docs/stable/api/skimage.filters.html#skimage.filters.sato)
- [Filtres de lignes : Sato, Frangi et autres](https://scikit-image.org/docs/stable/auto_examples/edges/plot_ridge_filter.html)
- [Seuillage par hystérésis](https://scikit-image.org/docs/stable/auto_examples/filters/plot_hysteresis.html)
- [Squelettisation](https://scikit-image.org/docs/stable/auto_examples/edges/plot_skeleton.html)
- [Calcul de la Hessienne](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.hessian_matrix)
- [Distance euclidienne au squelette](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html)
- [Optimisation linéaire avec variables entières](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html)
- [Recalage par flux optique](https://scikit-image.org/docs/stable/auto_examples/registration/plot_opticalflow.html)
