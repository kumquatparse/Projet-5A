# Studio Tablette

Application de bureau native pour l’exploration des volumes tomographiques de tablettes repliées et l’exécution des analyses du projet 5A. L’interface utilise Tkinter et Pillow : elle ne démarre pas de serveur HTTP et n’ouvre pas de navigateur.

## Installation et lancement

Depuis la racine du projet, sous Windows avec Python 3.10 ou plus récent et Tcl/Tk :

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m studio_tablette
```

Pour créer le lanceur à double-cliquer :

```powershell
powershell -ExecutionPolicy Bypass -File .\studio_tablette\windows\Compiler.ps1
.\StudioTablette.exe
```

Le lanceur accompagne les sources et utilise en priorité leur `.venv`. Il ne contient pas à lui seul les bibliothèques Python. Le script `windows/Lancer.cmd` permet aussi de lancer l’application avec une console de diagnostic.

Si Windows bloque l’exécutable non signé, double-cliquer sur `Lancer_Studio.cmd` à la racine : il ouvre la même fenêtre native avec Python, sans console. Les erreurs de démarrage sont conservées dans `output/studio_tablette/demarrage_erreur.log`.

## Utilisation

1. **Explorer le volume** : choisir un RAW accompagné de son `.raw.info`, un TIFF ou une image. Renseigner le numéro Fiji et l’ordre des octets, puis afficher la coupe. Les flèches parcourent les coupes voisines. L’aperçu est normalisé pour l’affichage ; les données sources restent intactes.
2. **Analyses** : sélectionner un outil dans l’arbre, régler ses paramètres et lancer. Un champ de sortie vide crée un dossier unique par essai. Les moteurs scientifiques restent ceux des scripts du projet. Les paramètres conditionnels s’affichent selon le filtre ou la référence sélectionnés.
3. **Résultats et journal** : suivre le calcul, l’arrêter ou consulter ses fichiers. Les images s’ouvrent dans l’explorateur natif ; les CSV et JSON s’affichent dans le journal. **Charger des résultats** permet de retrouver une ancienne exécution.
4. **Ressources** : tester les imports, lire les guides et accéder aux dossiers de journaux et aux ressources CDR locales.

Le bouton **Copier la commande** permet de reproduire un calcul sous PowerShell. La fermeture pendant un calcul demande s’il faut l’arrêter, puis attend l’arrêt de ses processus.

Les sorties sont dans `output/studio_tablette/resultats`, les journaux dans `output/studio_tablette/journaux` et ceux du lanceur dans `output/studio_tablette/lanceur`.

## Données et dépendances optionnelles

Le dépôt exclut les gros volumes, les résultats générés, les poids et l’environnement `.venv`. Les images de `exemples/` permettent de découvrir l’aperçu sans volume. Les outils RAW nécessitent un véritable volume et son descriptif. Les comparaisons avec le profil King nécessitent les fichiers de référence locaux, à sélectionner dans les formulaires.

Le U-Net demande `requirements_deeplearning.txt`. Les versions scientifiques de référence sont décrites dans `requirements_reproductibilite.txt`. Un modèle entraîné sur du synthétique ne constitue pas une validation anatomique sur le RAW.

## Développement et vérification

- `bureau.py` : fenêtre native, formulaires, aperçus et consultation des résultats.
- `catalogue.py` : outils, paramètres, validations et arguments des moteurs.
- `execution.py` : processus en arrière-plan, annulation et journaux.
- `apercus.py` : lecture et normalisation des coupes pour l’affichage.
- `serveur.py` : contrôleur scientifique partagé et ancienne interface web.
- `windows/Lanceur.cs` : lanceur Windows compilable sans dépendance externe.

```powershell
.\.venv\Scripts\python.exe -m studio_tablette --diagnostic
.\.venv\Scripts\python.exe -m unittest test_studio_bureau test_studio_execution -v
```

Les tests de bureau requièrent une session graphique et Tcl/Tk. Ils vérifient les formulaires et une extraction réelle RAW vers TIFF, avec conservation exacte des pixels.

## Interface historique

L’interface navigateur reste disponible uniquement sur demande explicite :

```powershell
.\.venv\Scripts\python.exe -m studio_tablette --web
.\.venv\Scripts\python.exe -m studio_tablette --sans-navigateur --port 8775
```

La segmentation guidée par clic de `interface_segmentation.py` reste un outil web séparé. Elle n’est pas proposée dans la nouvelle fenêtre native. Les analyses automatiques et la préparation des annotations Fiji sont accessibles dans celle-ci.
