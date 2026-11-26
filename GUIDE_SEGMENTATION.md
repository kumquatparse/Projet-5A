# Segmentation semi-automatique depuis un clic

Pour lancer le suivi sans aucun clic, voir le
[guide de segmentation automatique](GUIDE_SEGMENTATION_AUTOMATIQUE.md).

Double-cliquer sur **Lancer_segmentation.cmd** à la racine du projet.
L'interface s'ouvre dans le navigateur à l'adresse http://127.0.0.1:8765.
Le programme utilise l'environnement `.venv` existant ; aucune bibliothèque
supplémentaire n'est nécessaire pour cette interface.

[Aperçu de l'interface avec deux clics](resultats_semiautomatiques/demonstrations/02_deux_couches.png)
et [essais sur quatre coupes](resultats_semiautomatiques/demonstrations/vue_ensemble_depuis_un_point.png).

Si cette même interface est déjà active, le lanceur la réutilise. On peut
également ouvrir cette adresse directement.
Pour arrêter le serveur, utiliser Ctrl+C dans sa console.

## Utilisation

1. Choisir Frangi ou Sato et le numéro de coupe. La numérotation du RAW suit FIJI.
2. Cliquer au centre d'une bande claire, dans le panneau **Image filtrée**.
3. Le programme replace le germe sur une crête voisine puis suit une seule
   continuation dans les deux sens. La bande sélectionnée et le centre sont
   montrés sur l'image originale à droite.
4. Pour une autre couche, ajouter un clic. Son centre doit rester à au moins
   4 pixels des lignes déjà sélectionnées : le suivi s'arrête avant cette zone
   d'exclusion. Le clic de départ est aussi refusé s'il est trop proche d'une
   ligne existante. Un pixel d'espace est conservé entre les masques.
5. Si le suivi s'arrête trop tôt, diminuer légèrement le signal minimal et
   utiliser **Relancer le dernier clic**. Contrôler ensuite les associations.
6. **Enregistrer cette coupe** écrit les résultats dans
   `resultats_semiautomatiques` et donne un lien de téléchargement ZIP.

La molette zoome ; Maj + glisser déplace la vue. Les deux images restent synchronisées.
Annuler et effacer modifient uniquement la sélection visible ; les exports déjà
enregistrés sont conservés.

## Ce que fait le calcul

- Le suivi travaille sur la **carte filtrée flottante**, pas sur le fond gris.
  La carte affichée est une représentation sur 8 bits de cette même réponse.
- Les directions sont estimées sur cette réponse filtrée. Le calcul privilégie
  le signal, le centrage sur une crête et la continuité tangentielle.
- Un seul prolongement est choisi par pas. Le programme ne remplit pas toute
  la composante connexe, ce qui évite de sélectionner d'un coup un réseau ramifié.
- Une courte rupture peut être franchie en gardant la direction. Elle apparaît
  en orange, reste signalée dans le CSV et n'est pas ajoutée au masque observé.
- Le suivi s'arrête au bord, sur un signal insuffisant, une continuation ambiguë,
  une rencontre du tracé, une ligne déjà sélectionnée ou la longueur maximale.
- Les directions candidates sont contrôlées tout au long de chaque pas de suivi
  contre les lignes existantes. Cela empêche une nouvelle polyligne de les
  croiser ; le masque est en plus séparé des masques précédents.
- La bande est construite en échantillonnant la réponse dans la direction
  normale au centre. Sa largeur est limitée par le réglage, le demi-maximum et
  les creux séparant les bandes voisines.

Le seuil initial vaut 18 % du signal au germe, avec un plancher à 1,5 % du
maximum de la carte. Le rayon de recherche autour du clic vaut 8 pixels.
La rupture maximale initiale est de 6 pixels ; la largeur maximale de 30 pixels.
La longueur maximale de calcul vaut 4 000 pixels dans chacun des deux sens.

## Export

Chaque export possède un dossier propre et une archive ZIP. Il contient :

- `session.json` : source, germe, réglages, raisons d'arrêt et longueurs ;
- `masque_couche_XX.png` : bande observée sélectionnée ;
- `centre_couche_XX.png` : centre du tracé ;
- `contour_couche_XX.csv` : points X,Y ordonnés, abscisse curviligne,
  observation/prédiction, réponse filtrée et largeur apparente ;
- `segmentation_labels.tif` : 0 = fond ; 1..N = sélections ;
  65 535 = chevauchement inattendu à vérifier ;
- `reponse_filtre_utilisee.tif` et `image_filtree.png` : carte de calcul et affichage ;
- `superposition.png` : contrôle du résultat sur le fond original.

Les identifiants 1..N distinguent les sélections dans cette coupe ; ils ne sont
pas des identités de feuilles dans le volume. Pour un TIFF ou PNG isolé, le
numéro de page est conservé ; aucun numéro du volume RAW n'est inventé.

## Importer une image déjà filtrée

```powershell
.\.venv\Scripts\python.exe interface_segmentation.py --image-filtree "ma_carte_frangi.tif" --ouvrir
```

Ajouter `--fond "ma_coupe_originale.tif"` pour voir le résultat sur l'original.
Les deux fichiers doivent avoir la même taille. Le mode importé n'applique
**aucun nouveau filtre Sato ou Frangi**.

Pour changer la coupe initiale ou le port :

```powershell
.\.venv\Scripts\python.exe interface_segmentation.py --coupe 2200 --port 8766 --ouvrir
```

## Contrôles réalisés et limites

Les 68 tests Python passent : les 53 précédents et 15 contrôles de segmentation
guidée et d'interface.
Ces derniers portent sur une bande parmi deux parallèles, une branche
perpendiculaire, deux lignes perpendiculaires qui ne se croisent pas, un U, une
boucle, les ruptures, la largeur, les exports, les clics trop proches et l'API.

Un navigateur Chrome de test a vérifié deux clics dans le canvas, l'annulation
du dernier tracé et l'export. Les captures et le journal sont conservés dans
`resultats_semiautomatiques/demonstrations`.

Des points de démonstration ont été testés sur 400, 1000, 1600 et 2200 avec
Sato et Frangi. Les coordonnées de clic sont identiques entre filtres, mais le
germe retenu peut se déplacer et sélectionner une réponse différente. Ces
points ne sont pas des annotations corrigées, ni une vérité terrain.

Cette première interface travaille **coupe par coupe**. Elle ne propage pas
encore les sélections par n-1 et ne reconstruit pas de surface 3D. Le masque
représente une bande de réponse filtrée, pas une épaisseur physique du plomb.
Un clic aide à choisir la bande souhaitée, mais ne garantit pas une détection
optimale dans une zone invisible ou ambiguë. Les courbes peuvent rester ouvertes.
