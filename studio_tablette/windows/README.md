# Lanceur Windows

`StudioTablette.exe` se lance par double-clic depuis la racine du projet. Il
cherche le paquet `studio_tablette` en remontant depuis son propre dossier,
puis privilégie le Python de `.venv`. L’interface et les analyses restent dans
les sources Python. Les modifications Python prennent effet au redémarrage.

Les journaux du lanceur sont dans `output/studio_tablette/lanceur`. Le fichier
de chaque session note le chemin de l’interpréteur, les erreurs Python
éventuelles et son code de sortie.

## Diagnostic

PowerShell peut attendre la fin du diagnostic et lire son code de sortie.

~~~powershell
$verif = Start-Process -FilePath .\StudioTablette.exe -ArgumentList '--diagnostic' -WindowStyle Hidden -Wait -PassThru
$verif.ExitCode
Get-Content .\output\studio_tablette\lanceur\diagnostic.txt -Encoding utf8
~~~

Le code `0` confirme la détection du projet et de Python. Les vérifications
des bibliothèques scientifiques sont faites dans les analyses du studio.
Le lancement standard ouvre la fenêtre native Tkinter, sans navigateur et sans
serveur HTTP. `StudioTablette.exe --sans-navigateur` conserve uniquement le
mode serveur historique pour le débogage. Le journal de session permet de
suivre son démarrage.

## Recompiler le lanceur

Après un changement de `Lanceur.cs`, lancer depuis la racine du projet
`.\studio_tablette\windows\Compiler.ps1`. Ce script utilise le compilateur C#
du .NET Framework de Windows et crée `StudioTablette.exe`.

Le programme peut aussi être lancé depuis une console pour suivre ses sorties.
Double-cliquer sur `studio_tablette/windows/Lancer.cmd` donne le même mode
avec la console visible. Sur un poste où le contrôle d’application refuse le
lanceur non signé, cette commande utilise le Python déjà installé dans `.venv`.

~~~powershell
.\.venv\Scripts\python.exe -m studio_tablette
~~~
