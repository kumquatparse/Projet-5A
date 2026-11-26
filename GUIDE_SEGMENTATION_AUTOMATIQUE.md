# Suivre les plis sans clic

Le mode par défaut de `segmentation_automatique.py` produit désormais **un seul
fil continu**, avec un axe et un ordre des bandes estimés depuis l'image.
L'option `--fragments` conserve l'ancien suivi bidirectionnel par fragments.
Aucune coordonnée de clic, position d'axe, extrémité ou annotation du poster
n'entre dans le nouveau calcul.

La [campagne sur 65 coupes et le prototype U-Net](BILAN_CAMPAGNE_APPRENTISSAGE.md)
documentent la généralisation, les couches manquées, les préannotations à
corriger et l'option expérimentale `--modele-unet`. Le réseau entraîné ici
utilise uniquement des cibles synthétiques ; sa précision sur le RAW n'est
pas validée.

## Un seul fil continu : mode par défaut

```powershell
.\.venv\Scripts\python.exe segmentation_automatique.py "0030_9-0569/0030_9-0569.raw" --raw-order little --coupes 1801 --moyenne-z 3 --moyenne-tangente 18 --un-seul-fil --sortie mon_fil_unique
```

Le modèle cherche une spirale ouverte qui traverse successivement les bandes :

1. L'orientation générale et l'axe sont estimés sur la distribution de la réponse
   filtrée. Les pics d'un profil transversal déterminent les bandes centrales.
2. Le suivi autour de chaque bout du rouleau conserve l'ordre radial des bandes
   et leur écartement. Les demi-tours sont assemblés en une seule polyligne.
   Les deux bouts libres sont prolongés jusqu'aux dernières réponses suffisantes.
3. Quatre sens possibles sont comparés sur l'image. Un parcours qui se croise,
   se touche ou produit un squelette ramifié est rejeté. Le poster n'intervient
   ni dans cette sélection ni dans l'ajustement.

Le noyau de programmation dynamique de `profil_spirale.py` est réutilisé avec
les grilles calculées ici ; ses anciennes coordonnées manuelles ne sont pas
chargées dans le modèle. Le calcul complet est dans `fil_unique.py`.

Sur Fiji 1801, avec les moyennes de la commande ci-dessus :

- **un fil d'environ 5 748 px**, huit traversées centrales et sept demi-tours ;
- **une composante connectée, deux extrémités, zéro branche**, contrôlées sur le
  squelette exporté ; zéro auto-intersection de la polyligne ;
- environ 10,5 px entre passages éloignés le long du fil ;
- environ 18,3 % de la longueur sous le seuil de réponse locale : ces passages
  sont estimés et apparaissent en orange dans la vue de fiabilité.

[Voir le fil](resultats_un_fil/fil_unique_vue.png) ·
[Voir les zones de faible signal](resultats_un_fil/fiabilite_fil_unique_vue.png) ·
[Coordonnées](resultats_un_fil/coupe_01801/fil_unique.csv) ·
[Contrôles](resultats_un_fil/coupe_01801/bilan_fil_unique.json)

Ce mode impose une structure en spirale. Un fil connecté ne prouve pas que tous
ses passages suivent la même surface physique. Certaines lignes restent décalées
dans les zones peu contrastées. L'évaluation effectuée après export donne sur le
repère du poster une couverture de 79,6 % à 12 px et un score F de 81,4 %.
À 6 px, le score F vaut 49,9 %. Ces valeurs ne sont pas utilisées pour choisir
les paramètres ou le sens du fil. Le mode à fragments moyennés couvrait davantage
du repère, avec plusieurs lignes et davantage de longueur détectée.

Les exports de ce mode sont uniquement le parcours unique :

- `fil_unique.png` : un seul fil rouge sur la coupe centrale ;
- `fiabilite_fil_unique.png` : le même fil, passages faibles en orange ;
- `fil_unique.csv` : un identifiant de fil, les points ordonnés et leur fiabilité ;
- `squelette_fil_unique.png` : masque connecté d'un pixel ;
- `bilan_fil_unique.json` : source, axe estimé, bandes, sens retenu et topologie.

Le cas testé sur le RAW est Fiji 1801. Les essais synthétiques vérifient aussi
une spirale analytique et sa rotation. Une coupe incompatible avec le modèle
est signalée ; elle ne produit pas plusieurs fils de remplacement.

## Ancien mode : fragments indépendants

Les sections suivantes décrivent le mode `--fragments`, qui choisit ses points
de départ dans l'image filtrée puis suit chaque bande dans les deux sens.

## D'où vient le beau tracé rouge d'Andrew ?

Le panneau intitulé « Andrew · profil du poster · repère visuel numérisé » reprend
le dessin **déjà présent dans le poster**. `reference_poster()` dans
`comparer_pretraitements.py` isole ses pixels rouges, les amincit et inverse le
recadrage pour les superposer au RAW. Ce panneau représente une référence de
comparaison, pas une sortie du détecteur sur les niveaux de gris.

Les anciens essais les plus continus utilisent également des repères géométriques
fixes : axe et extrémités dans `profil_spirale.py`, demi-tours et pentes dans
`essai_chemin_global.py`. Leur bonne continuité ne démontre pas un amorçage sans clic.

## Lancer le calcul

Sur la même coupe que le poster, depuis la racine du projet :

```powershell
.\.venv\Scripts\python.exe segmentation_automatique.py "0030_9-0569/0030_9-0569.raw" --raw-order little --coupes 1801 --fragments --sortie mon_essai_auto
```

Les numéros RAW suivent FIJI : 1801 correspond à l'index Python 1800. Plusieurs
numéros peuvent suivre `--coupes`. Sans cette option, un RAW est traité sur sa
coupe centrale ; un fichier image ou TIFF est traité sur toutes ses pages.
Les coupes sont calculées indépendamment, une à la fois.

Pour une image ou un TIFF original :

```powershell
.\.venv\Scripts\python.exe segmentation_automatique.py "ma_coupe.tif" --fragments --sortie mon_essai_tiff
```

`--filtre frangi` emploie le Frangi ImageJ déjà présent dans le projet, avec les
échelles 2 et 5 et le lissage gaussien. Sato reste le défaut.

Pour une carte flottante déjà filtrée, sans appliquer une deuxième fois le filtre :

```powershell
.\.venv\Scripts\python.exe segmentation_automatique.py "reponse.tif" --reponse-importee --fond "original.tif" --fragments --sortie mon_essai_import
```

Le fond est optionnel et doit avoir les mêmes dimensions et pages. Une carte
TIFF flottante conserve les faibles réponses ; son aperçu PNG en 8 bits les
quantifie davantage.

Chaque coupe crée un dossier neuf `coupe_01801`, par exemple. Pour relancer un
essai déjà exporté, choisir un autre `--sortie` : les anciens résultats sont conservés.

## Ce qui devient automatique

1. Le filtre fait ressortir les bandes claires.
2. Les crêtes candidates doivent avoir assez de signal et une direction fiable.
   Leur score intègre la réponse sur 30 px le long de cette direction : un point
   très brillant isolé passe après une bande soutenue.
3. Le meilleur candidat disponible lance le suivi dans les deux sens. Les
   fragments de moins de 100 px et ceux dont moins de 80 % des points sont
   observés sont écartés.
4. Les lignes retenues deviennent des obstacles pour les suivantes, à 8 px
   minimum entre centres. Leurs environs ne fournissent plus de nouvelles
   amorces ; les masques gardent aussi un pixel d'espace entre eux.
5. Le calcul s'arrête après 45 essais ou lorsque les candidats sont épuisés.
   `bilan.json` signale la raison et chaque décision. Un budget atteint ne
   signifie pas que toutes les bandes ont été examinées.

Les réglages `--essais-max`, `--longueur-min` et `--distance-min` sont accessibles
en ligne de commande. Augmenter le budget peut ajouter du bruit. La distance
minimale et le rayon de suppression peuvent aussi exclure des bandes très serrées.

## Moyenne et continuité des contours

```powershell
.\.venv\Scripts\python.exe segmentation_automatique.py "0030_9-0569/0030_9-0569.raw" --raw-order little --coupes 1801 --moyenne-z 3 --moyenne-tangente 18 --fragments --continuite --sortie mon_essai_moyenne
```

- `--moyenne-z 3` : moyenne arithmétique des sept coupes centrées sur la coupe
  demandée, avant Sato. Sur Fiji 1801 : coupes 1798 à 1804. Le fond des images
  de contrôle reste la coupe centrale originale. Les coupes voisines ne sont
  pas recalées : un déplacement important entre elles peut produire du flou.
- `--moyenne-tangente 18` : moyenne pondérée de la réponse sur ±18 px dans la
  direction des bandes, estimée sur le gris. Un champ de directions courbes
  évite une moyenne horizontale ou verticale qui mélangerait les plis.
- `--continuite` : moyenne glissante X,Y le long de chaque arc, de rayon 5 px,
  avec déplacement limité à 2 px et extrémités conservées. Des courbes de Bézier
  relient ensuite les bouts dont les directions concordent, à 100 px maximum,
  en évitant les autres lignes. Une optimisation commune réserve les bouts et
  empêche les raccords de se croiser. Aucun cycle n'est imposé.

`--moyenne-contour` et `--raccord-max` règlent les deux derniers paramètres.
Chaque moyenne est optionnelle ; `--continuite` peut aussi traiter une coupe
isolée ou une réponse déjà filtrée. Les valeurs par défaut du mode sans ces
options restent les mêmes.

Essais sur Fiji 1801, sans utiliser le poster pour construire les tracés :

| Traitement | Courbes finales | Plus longue courbe | Couverture du repère à 12 px, prédictions incluses |
|---|---:|---:|---:|
| Sans moyenne, sans raccords | 22 | 896 px | 84,1 % |
| Moyenne de 7 coupes, lissage des contours et raccords | 17 | 895 px | 84,6 % |
| Avec moyenne supplémentaire dans la direction des bandes | 19 | 2 013 px | 88,8 % |

La moyenne entre coupes réduit la fragmentation totale. La moyenne dans la
direction des bandes donne ici le tracé continu le plus long, avec cinq
raccords estimés au total. Son score F à 12 px vaut 82,2 % ; sur les portions
marquées observées, couverture 87,8 % et F 81,7 %. À 6 px, le score F total
reste proche de 51,4 %. Le gain de couverture ne démontre donc pas une précision
fine au pixel ni l'identité physique des couches raccordées.

Les 19 courbes restent séparées : **le profil complet du rouleau n'est pas
encore un contour unique**. Aucun auto-croisement n'a été détecté sur ces
polylignes ; leur distance minimale échantillonnée est d'environ 7,6 px.
Ces contrôles géométriques ne valident pas les associations physiques.

[Avant/après et plus long contour](resultats_moyenne_directionnelle/comparaison_avant_apres.png)
· [Comparaison au poster](resultats_moyenne_directionnelle/comparaison_fiji_1801_continuite.png)
· [Mesures](resultats_moyenne_directionnelle/evaluation_poster_fiji_1801_continuite.json)
· [Contrôle géométrique](resultats_moyenne_directionnelle/coupe_01801/controle_geometrique.json)

Les exports initiaux sont conservés. Les nouveaux fichiers sont :

- `superposition_continuite.png` et `contours_continus.csv` : tous les contours raccordés ;
- `superposition_contour_principal.png` et `contour_principal.csv` : le plus long contour ;
- `centre_continu.png` et `raccords_predits.png` : centres et segments estimés ;
- `bilan_continuite.json` : fragments associés, paramètres et raccords ;
- `image_moyenne.png` : aperçu de la moyenne entre coupes, si activée.

Le rouge suit la réponse filtrée après moyenne ; il ne signifie pas que chaque
pixel était visible dans la coupe originale. L'orange indique les intervalles
explicitement prédits par le suivi ou ajoutés entre fragments.

L'évaluation relit les contours exportés avec :

```powershell
.\.venv\Scripts\python.exe evaluer_segmentation_automatique.py resultats_moyenne_directionnelle --continuite
```

Dans un autre script Python :

```python
from detection_tablette import detecter_couches
from segmentation_automatique import segmenter_automatiquement

reponse = detecter_couches(image, filtre="sato")["reponse"]
resultat = segmenter_automatiquement(reponse)
for fragment in resultat["traces"]:
    points_xy = fragment["points_xy"]
    observes = fragment["observes"]
```

## Résultats et limites mesurées

[Comparaison sur Fiji 1801](resultats_automatiques_sato/comparaison_fiji_1801.png)
· [Cinq coupes avec les mêmes réglages](resultats_automatiques_sato/apercu_coupes.png)
· [Mesures Sato](resultats_automatiques_sato/evaluation_poster_fiji_1801.json)
· [Mesures Frangi](resultats_automatiques_frangi/evaluation_poster_fiji_1801.json)

Sur Fiji 1801, Sato donne **22 fragments**, sans jonction dans leurs squelettes,
en environ 8 s de calcul lors de cet essai. Pour les portions observées :

| Tolérance | Part du repère retrouvée | Part du suivi proche du repère | Score F |
|---|---:|---:|---:|
| 6 px | 57,3 % | 46,6 % | 51,4 % |
| 12 px | 84,1 % | 77,9 % | 80,9 % |

**84,1 % de couverture à 12 px ne veut pas dire 84,1 % de précision au pixel.**
Le repère provient d'une image raster du poster, avec une incertitude de
numérisation. Les tolérances sont exprimées dans les pixels du RAW.
Avec les mêmes réglages du suivi, Frangi retrouve environ 66,0 % du repère à
12 px, avec un score F de 69,8 % sur les portions observées.

Sur Fiji 400, 1000, 1600 et 2200, Sato produit respectivement 16, 20, 21 et 19
fragments. Ces essais vérifient l'exécution avec les mêmes paramètres ; aucune
annotation de référence n'est disponible ici pour mesurer leur précision.
Les captures montrent encore des ruptures, des lignes parasites et des
déplacements vers une bande voisine.

Le résultat automatique n'atteint donc pas encore la continuité du dessin
d'Andrew. Le suivi privilégie les crêtes de la réponse filtrée : il ne mesure
pas directement les deux interfaces physiques d'une feuille. Les numéros de
fragments ne constituent pas des identités de couches dans le volume.
Les futures associations entre fragments devront être contrôlées par les
directions, l'ordre des bandes et leur présence dans les coupes voisines.

L'évaluation est séparée du détecteur : elle relit seulement les CSV exportés.
Elle n'ajuste aucun tracé et ne score que Fiji 1801 contre ce poster :

```powershell
.\.venv\Scripts\python.exe evaluer_segmentation_automatique.py resultats_automatiques_sato
```

## Exports et contrôles

- `superposition.png` : suivi rouge, courtes ruptures prédites orange ;
- `points.csv` : coordonnées X,Y ordonnées par fragment, distance parcourue,
  observation/prédiction, signal et largeur apparente ;
- `masque.png` et `fragments_labels.tif` : bandes observées, séparées entre elles ;
- `squelette_observe.png` et `prediction.png` : centres observés et ruptures séparés ;
- `reponse_filtre_utilisee.tif` : carte flottante utilisée pour le calcul ;
- `bilan.json` : source, réglages, décisions, longueurs et raisons d'arrêt.

Les cinq nouveaux tests vérifient les bandes courbes voisines avec un point
parasite, un U et sa rotation, les intersections entre tracés, la distinction
des ruptures dans les exports, les images uniformes et les paramètres invalides.
Sept contrôles supplémentaires vérifient les moyennes et les raccords : réduction
des oscillations, comblement directionnel d'une rupture, ordre des fragments,
séparation de deux plis, obstacle, courbe fermée et moyenne RAW aux bords du volume.
Quatre tests supplémentaires portent sur le fil unique : couverture d'une
spirale analytique, rotation, masque à deux extrémités sans branche, exports et
signalement des coupes incompatibles.
La campagne, le guidage appris et le prototype U-Net portent ensuite la suite
complète à **94 tests réussis** :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -p "test_*.py" -v
```
