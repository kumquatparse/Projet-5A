# Fil unique sur le volume et premier essai de deep learning

## Comparaison reproductible et contrôle des plis du rouleau

La feuille est suivie comme un fil ouvert. Ses passages doivent s’emboîter,
les demi-tours doivent alterner d’un bout du rouleau à l’autre, et l’ordre des
plis peut servir de repère entre deux coupes proches. Un fil peut toutefois
respecter ces contraintes tout en omettant une partie de la feuille.

La variante `robuste` limite la recherche à l’enveloppe de matière et examine
plusieurs inclinaisons au centre. Les deux variantes ont été évaluées sur les
**mêmes 65 coupes**, avec les mêmes cartes filtrées. Chacune a produit 61 fils
sans branche ni intersection et rejeté les quatre mêmes coupes. La couverture
des crêtes fortes mesure la part des crêtes de la carte filtrée à moins de 8 px
du fil. Le changement médian est de +0,3 point de pourcentage. Il y a 27 gains
et 11 pertes d’au moins cinq points selon cet indicateur.

| Coupe Fiji | Méthode historique | Profil multipente | Résultat à vérifier |
|---|---:|---:|---|
| 400 | 4 traversées | 6 traversées | Couverture des crêtes de 51,9 à 82,7 % |
| 542 | 8 traversées | 6 traversées | Couverture des crêtes de 95,8 à 84,0 % |
| 1353 | 2 traversées | 6 traversées | Couverture des crêtes de 20,4 à 65,8 % |
| 1578 | 2 traversées | 2 traversées | Une partie des plis reste omise |
| 1600 | 2 traversées | 4 traversées | Couverture des crêtes de 24,2 à 57,8 %, des plis restent à retrouver |
| 1801 | F12 de 81,3 % | F12 de 79,1 % | Écart mesuré face au tracé numérisé du poster |

La couverture des crêtes dépend du filtre et peut inclure des artefacts.
Le poster fournit un repère approximatif sur une seule coupe. La stratégie
historique reste donc le réglage par défaut. Les spirales synthétiques ont
aussi révélé que les deux variantes peuvent ramener sept traversées réelles
à six et changer l’ordre des passages malgré une topologie valide. Le nombre
pair de traversées utilisé par les deux variantes reste une limitation du
modèle pour une coupe qui ne montre qu’une partie du rouleau.

Le contrôle `controler_demi_tours.py` cherche les crêtes dans deux secteurs
autour des bouts du rouleau, en dehors du transect central. Il signale
**33 fils sur 61** pour revue, dont Fiji 1578 et 1600. L’absence d’alerte sur
Fiji 542 malgré la perte de couverture dans la comparaison illustre sa portée.
Il s’agit d’un contrôle complémentaire qui peut manquer un défaut.
Sur Fiji 2615, l’enveloppe du rouleau écarte le grand tracé sur les anneaux
parasites. Le petit tracé restant est signalé faute de crête de retour détectée.

Le suivi `suivre_fil_en_z.py` conserve l’ordre du fil d’ancrage. Le retour vers
Fiji 1801 après quatre suivis courts donne un écart P95 de **2,23 à 3,18 px**.
Le suivi en sens inverse depuis Fiji 1669 échoue sur les deux cibles plus
lointaines, 1578 et 1600, avec un P95 de **8,51 à 8,53 px**, pour un seuil
de 8 px. Le test mesure la stabilité du suivi et reste dépendant de la qualité
du profil d’ancrage. Les écarts sont exprimés dans les pixels RAW.

[Comparaison sur six coupes](resultats_fil_fiable/comparison_coupes.png)
· [Mesures sur les 65 coupes](resultats_fil_fiable/validation_reelle/coupes.csv)
· [Test sur les spirales synthétiques](resultats_fil_fiable/validation_synthetique/synthese_cas.csv)
· [Contrôle des demi-tours](resultats_fil_fiable/controle_demi_tours.json)
· [Suivi autour de Fiji 1801](resultats_fil_fiable/suivi_z_1801.png).

### Apprendre à partir de feuilles roulées

Le nouveau jeu synthétique contient une seule feuille roulée par image. Sur
les **mêmes 32 spirales de test**, le Dice passe de 0,840 à 0,846. Les deux
entraînements utilisent des nombres de mises à jour différents. L’essai ne
permet donc pas d’attribuer tout l’écart au jeu d’entraînement. Le réseau seul
produit un fil ouvert valide sur **4 images sur 32**, contre 3 auparavant.
Le suivi géométrique reste nécessaire. Sur Fiji 1578, le nouveau réseau guide
toujours un parcours à deux traversées. Ce test ne montre pas de récupération
des plis manqués sur cette coupe.

Le mode `reel` accepte les masques corrigés et validés du manifeste. Il sépare
les blocs en Z, privilégie les régions des demi-tours lors du choix des patchs
et enregistre les entrées, les réglages et les poids. Deux entraînements sur
une fixture de test ont donné les mêmes poids et les mêmes mesures sur CPU.
Le manifeste du projet contient toujours **zéro masque validé**. L’entraînement
sur le RAW a donc été vérifié avec la fixture, et aucun poids entraîné sur les
coupes réelles n’a été produit.

[Comparaison sur les mêmes spirales](resultats_deeplearning/spirales_seules/comparaison_test_commun.json)
· [Masques à corriger](resultats_campagne_fil_unique/annotations_a_corriger.csv).

### Rejouer les mesures

Les nouvelles campagnes écrivent les empreintes SHA-256 du RAW, du code et
des fichiers calculés. La reprise vérifie ces empreintes et les versions des
dépendances. Chaque coupe est d’abord écrite dans un dossier temporaire puis
publiée en une opération. Trois coupes ont été recalculées avec un processus
au lieu de trois, avec des empreintes de sortie identiques. La campagne
précédente reste lisible et sert de référence à la comparaison.

[Vérification des trois reprises](resultats_fil_fiable/verification_repetition.json)
· [Configuration de la campagne](resultats_fil_fiable/campagne_robuste/configuration_campagne.json)
· [Copie du code exact et des versions](resultats_fil_fiable/code_campagne_robuste.zip).

```powershell
.\.venv\Scripts\python.exe tester_fil_unique_volume.py "0030_9-0569/0030_9-0569.raw" --ordre little --nombre 60 --strategie-fil robuste --travailleurs 3 --sortie ma_campagne_robuste
.\.venv\Scripts\python.exe evaluer_fiabilite_fil.py --robuste ma_campagne_robuste --sortie ma_comparaison
.\.venv\Scripts\python.exe controler_demi_tours.py ma_campagne_robuste --sortie mes_alertes.json
.\.venv\Scripts\python.exe suivre_fil_en_z.py "0030_9-0569/0030_9-0569.raw" --ordre little --profil resultats_un_fil/coupe_01801/fil_unique.csv --ancre 1801 --coupes 1795 1798 1804 1807 --sortie mon_suivi_z
.\.venv\Scripts\python.exe unet_plis.py comparer-synthetique resultats_deeplearning/synthetique/unet_synthetique.pt resultats_deeplearning/spirales_seules/unet_synthetique.pt
```

La commande suivante entraîne le réseau après validation des masques corrigés.

```powershell
.\.venv\Scripts\python.exe unet_plis.py reel resultats_campagne_fil_unique/annotations_a_corriger.csv --initialisation resultats_deeplearning/spirales_seules/unet_synthetique.pt --sortie mon_unet_reel
```

## Première campagne de référence

La campagne porte sur **65 coupes d'un même volume de 2 660 images**. Le calcul
produit 61 fils conformes aux contraintes géométriques et rejette 4 coupes.
La revue montre cependant des couches manquées : un fil connecté n'est pas
nécessairement un profil complet du rouleau. Le prototype U-Net apprend sur des
images synthétiques ; son gain sur le vrai volume n'est pas établi.

## Résultats sur le RAW

[Les 65 coupes en une image](resultats_campagne_fil_unique/vue_ensemble_65.png)
· [Planche 1](resultats_campagne_fil_unique/planche_01.png)
· [Planche 2](resultats_campagne_fil_unique/planche_02.png)
· [Planche 3](resultats_campagne_fil_unique/planche_03.png)
· [Planche 4](resultats_campagne_fil_unique/planche_04.png)
· [Planche 5](resultats_campagne_fil_unique/planche_05.png)

Le test prend 60 numéros régulièrement espacés entre Fiji 1 et 2660, auxquels
s'ajoutent 400, 1000, 1600, 1801 et 2200. Chaque coupe est traitée indépendamment,
avec les mêmes réglages : moyenne arithmétique de sept coupes, moyenne tangente
de rayon 18 px, séparation du fil de 10 px. Aucun contour d'une autre coupe ni
le tracé du poster n'est utilisé pour construire les fils.

| Contrôle | Résultat |
|---|---:|
| Coupes traitées | 65 |
| Propositions avec un fil, deux extrémités et aucune branche | 61 |
| Rejets du modèle | 4 |
| Erreurs techniques | 0 |
| Masques corrigés et validés humainement | 0 |

Les rejets concernent Fiji **1, 46, 136 et 2660**. La dernière coupe ne montre
pas un rouleau allongé compatible avec le modèle. Les causes exactes sont
conservées dans le [bilan CSV](resultats_campagne_fil_unique/bilan_campagne.csv)
et le [bilan JSON](resultats_campagne_fil_unique/bilan_campagne.json).

La revue de la planche 3 montre une limite du calcul indépendant : vers Fiji
1578 et 1600, il ne retient que deux traversées centrales et suit une petite
partie des plis visibles. Ces sorties restent connectées et ont même peu de
longueur sous le seuil de signal. **Une faible fraction de signal faible ne
prouve donc pas que toutes les couches ont été retrouvées.**

Le nombre de traversées retenu varie de 2 à 10 sur la campagne ; il peut varier
avec la coupe et avec les erreurs du détecteur. Le changement de nombre ne
suffit pas à décider automatiquement si le tracé est bon. Les 61 propositions
ne doivent pas être présentées comme 61 segmentations validées ni comme une
précision de 94 %.

Les originaux uint16, les cartes flottantes, les coordonnées et les images de
contrôle sont conservés dans chaque dossier `coupe_XXXXX`. Le RAW source est
ouvert en lecture seule.

## Prototype U-Net réellement entraîné

Le code [unet_plis.py](unet_plis.py) contient un petit U-Net de **122 673
paramètres**. Il a été entraîné sur CPU dans l'environnement local avec
PyTorch 2.15.0+cpu :

- 192 images synthétiques d'apprentissage ;
- 32 images synthétiques de validation, utilisées pour choisir le checkpoint ;
- 32 autres images synthétiques de test ;
- graine 413, 240 mises à jour, lots de quatre images de 128 × 128 px ;
- BCE pondérée, Dice et terme inspiré de soft-clDice ;
- meilleur checkpoint à l'itération 210 ; Dice de validation 0,834 ;
- **Dice final de test synthétique : 0,857**.

Les centres synthétiques sont connus par construction. Les images font varier
les courbes, les orientations, le bruit, le contraste, l'épaisseur apparente et
de courtes occultations. Les sorties automatiques du RAW n'ont pas servi de
vérité terrain à cet entraînement.

[Courbe d'apprentissage](resultats_deeplearning/synthetique/courbe_apprentissage.png)
· [Exemples du test synthétique](resultats_deeplearning/synthetique/exemples_test.png)
· [Bilan numérique](resultats_deeplearning/synthetique/bilan_apprentissage.json)
· [Poids enregistrés](resultats_deeplearning/synthetique/unet_synthetique.pt)

## Essai du réseau sur les vraies coupes

Le réseau est appliqué à **huit coupes réparties dans la campagne**. La carte
apprise guide l'ajustement du fil ; l'amorçage et l'ordre initial des bandes
restent déterminés par la méthode géométrique. La contrainte d'un fil connecté
à deux extrémités est maintenue. Le réseau seul n'impose pas cette topologie.

[Comparaison réelle, première planche](resultats_deeplearning/inference_complete/revue_deeplearning_01.png)
· [Deuxième planche](resultats_deeplearning/inference_complete/revue_deeplearning_02.png)
· [Provenance et décisions](resultats_deeplearning/inference_complete/provenance.json)

L'inférence des coupes 900 × 900 est calculée sur l'image entière, ce qui évite
les coutures observées lors du premier essai par tuiles. La fonction conserve
un mode par tuiles avec recouvrement pour les images plus grandes.

Les cartes apprises font ressortir des bandes, mais aussi des textures et des
artefacts qui ne sont pas le fil recherché. Le guidage ne corrige pas encore
la sélection d'un nombre insuffisant de bandes. **Aucun gain de précision sur
le RAW n'est démontré**, et le score de 0,857 ne concerne que le synthétique.
L'option U-Net reste explicite ; le mode géométrique sans poids appris reste
le fonctionnement par défaut.

## Jeu de correction préparé

Le [manifeste d'annotation](resultats_campagne_fil_unique/annotations_a_corriger.csv)
contient les images originales, les masques proposés et les colonnes de
correction. Les 61 masques automatiques portent le nom
`masque_propose_a_corriger.png` ; les quatre rejets conservent l'image originale
mais n'ont pas de proposition de masque.

Une [sélection prioritaire de 24 coupes](resultats_campagne_fil_unique/selection_annotation_prioritaire.csv)
inclut les rejets, les cas peu soutenus, les coupes repères et différentes
positions dans le volume. Ce nombre constitue un point de départ pour la
correction, sans garantie qu'il suffira à apprendre le volume.

Pour préparer l'entraînement sur les données réelles :

1. Vérifier les passages entre plis sur l'original uint16 et corriger les
   couches manquées. Tracer le centre du fil dans le repère natif de 900 × 900,
   avec une largeur cohérente, par exemple cinq pixels pour toutes les cibles.
2. Enregistrer un masque binaire corrigé en PNG, de mêmes dimensions.
3. Renseigner son chemin relatif dans `masque_corrige`, puis mettre
   `validation_humaine` à `oui` seulement après contrôle.
4. Conserver les blocs `train`, `validation`, `test` et la zone `garde` déjà
   attribués selon Z. Les coupes adjacentes ne doivent pas être réparties au
   hasard entre apprentissage et test.

Le découpage préparé comprend 38 coupes train, 13 validation, 13 test et une
coupe de garde. Une marge de sept coupes autour des frontières évite aussi le
recouvrement des voisinages utilisés pour les moyennes. Il s'agit d'une
validation interne à un seul volume ; tester un autre volume serait une
évaluation de généralisation distincte.

`lire_annotations_validees()` refuse un jeu sans masques corrigés et validés
dans les blocs train et validation. La reprise d'une campagne préserve les
chemins des corrections, les validations et les colonnes ajoutées au manifeste.
L'entraînement synthétique actuel ne remplace pas un apprentissage futur sur
ces corrections.

## Reproduction

La dépendance PyTorch est optionnelle pour la méthode géométrique et se trouve
dans `requirements_deeplearning.txt`. L'installation CPU utilisée est :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements_deeplearning.txt --index-url https://download.pytorch.org/whl/cpu
```

Campagne, dans un dossier neuf :

```powershell
.\.venv\Scripts\python.exe tester_fil_unique_volume.py "0030_9-0569/0030_9-0569.raw" --ordre little --nombre 60 --travailleurs 2 --sortie mon_test_volume
```

`--reprendre` reprend une campagne avec manifeste d’empreintes en vérifiant les
données, versions, réglages et sorties déjà calculées.
Les rejets restent visibles dans le bilan.

Réentraîner le démonstrateur synthétique et l'appliquer au RAW :

```powershell
.\.venv\Scripts\python.exe unet_plis.py synthetique --iterations 240 --threads 2 --sortie mon_unet_synthetique
.\.venv\Scripts\python.exe unet_plis.py predire mon_unet_synthetique/unet_synthetique.pt resultats_campagne_fil_unique --nombre 8 --sortie mon_essai_reseau
```

Le réseau s'active aussi dans la commande de segmentation avec
`--modele-unet "chemin/vers/unet_synthetique.pt"`. Les poids livrés restent
identifiés comme `synthetique_uniquement_non_valide_sur_RAW` dans les résultats.

Composer à nouveau les figures :

```powershell
.\.venv\Scripts\python.exe bilan_campagne_apprentissage.py --cartes-raw resultats_deeplearning/inference_complete
```

Les **101 tests** passent.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -p "test_*.py" -v
```

## Sources de la piste deep learning

- [U-Net, Ronneberger et al.](https://arxiv.org/abs/1505.04597) : architecture de
  segmentation et apprentissage avec augmentation de données.
- [clDice, Shit et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html) :
  objectif fondé sur les centres pour encourager la connectivité ; son usage ne
  dispense pas de contrôler le fil produit.
- [Installation officielle de PyTorch](https://docs.pytorch.org/get-started/locally/).
