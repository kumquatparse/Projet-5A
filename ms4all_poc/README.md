# MS4ALL Report Studio - POC hackathon

Prototype local de génération de rapports PDF personnalisables à partir de résultats de simulation. Le document Word fourni sert de référence de contexte et de contenu. Ses courbes n'ont pas été numérisées : **les deux exemples fournis sont entièrement synthétiques** et cette mention figure dans l'interface et les PDF. Le prototype est indépendant de la plateforme officielle MS4ALL.

## Démarrer sous Windows

Double-cliquer sur **Lancer_MS4ALL.cmd** dans ce dossier. Le lanceur utilise l'environnement Python du projet s'il existe, puis le runtime Codex disponible sur cette machine. L'application s'ouvre sur `http://127.0.0.1:8765`.

Sur une autre machine, installer Python 3.10 ou plus récent puis, dans ce dossier :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --open
```

Si le port est occupé, utiliser `app.py --port 8766 --open`. Arrêt par `Ctrl+C` dans la console du serveur.

## Démonstration en trois minutes

1. Choisir le scénario A de métaldéhyde et le profil Étudiant.
2. Choisir les produits et les sections, puis générer l'aperçu.
3. Examiner les courbes, les transformations illustratives et les fiches des espèces.
4. Exporter le PDF, puis passer au profil Industriel pour comparer les explications.
5. Exclure un fragment et constater que le rapport signale explicitement sa portée partielle.
6. Charger le second scénario, ou télécharger le JSON d'exemple, le modifier et le réimporter.

L'import accepte au maximum 2 Mo de JSON. Les données restent en mémoire ; elles ne sont pas envoyées à une base externe. Si l'assistance IA est configurée et activée dans l'interface, le dossier de faits et le profil sont transmis au fournisseur configuré.

## Fonctionnement et limites

```mermaid
flowchart LR
  A[Résultats JSON] --> B[Validation des identifiants et unités]
  B --> C[Calculs et faits déterministes]
  C --> D[Pré-rapport selon le profil]
  D --> E[Choix éditoriaux IA facultatifs]
  E --> F[Contrôle des identifiants proposés]
  F --> G[Aperçu mémorisé]
  G --> H[PDF ReportLab]
```

Les profils étudiant, chercheur et industriel modifient les explications. Les chiffres proviennent du même calcul. Le choix de produits filtre les figures et le détail ; les indicateurs globaux restent calculés sur l'ensemble du jeu et sont identifiés comme tels. Les limites sont toujours présentes, même si certaines sections sont désactivées.

Le logiciel ne lance pas de dynamique moléculaire, ne choisit pas de conditions expérimentales et ne prédit pas de nouveaux produits. Les jetons de calcul de la plateforme et les tokens d'un modèle de langage sont deux notions différentes ; aucune facturation de simulation n'est intégrée ici.

Les effectifs ne sont pas convertis en concentrations. Le temps simulé n'est pas assimilé à une durée réelle de traitement. La disparition de la molécule mère et la présence de petits fragments ne suffisent pas à établir une minéralisation complète ou une absence de danger. Un contrôle d'inventaire du carbone vérifie seulement l'arithmétique des espèces déclarées.

Le graphique de masses affiche des masses neutres en Da et des abondances fournies ; il ne prétend pas simuler un spectre instrumental m/z. Une formule brute ne résout pas une identité chimique. Les structures absentes restent indisponibles. L'import n'est pas une validation scientifique : les identités, propriétés et références déclarées doivent être vérifiées par leur fournisseur.

Aucune propriété toxicologique n'est inventée. Les exemples affichent « non documenté ». Le rapprochement automatique avec des bases de toxicité, l'analyse de mélanges et l'évaluation de risque nécessitent une extension avec des identités précises, effets, organismes, durées, unités et conditions d'exposition. [EPA CompTox](https://www.epa.gov/comptox-tools/comptox-chemicals-dashboard) est une source candidate, pas une preuve de toxicité importée dans ce prototype.

## Assistance IA : API ou serveur local

Le prototype fonctionne entièrement sans clé API. L'IA est facultative et intervient seulement dans **le choix des faits de la synthèse et l'ordre des sections**. Elle n'écrit pas de nouveaux faits, ne modifie pas les chiffres et ne crée aucune source. Son plan JSON est vérifié contre des listes d'identifiants autorisés. Une sortie invalide, une erreur réseau ou un délai dépassé déclenche le rapport par gabarits.

Les paramètres se définissent dans l'environnement du serveur, jamais dans le navigateur. Par exemple, avec une clé déjà configurée dans `MS4ALL_LLM_API_KEY` ou `OPENAI_API_KEY` :

```powershell
$env:MS4ALL_LLM_BASE_URL = 'https://api.openai.com/v1'
$env:MS4ALL_LLM_MODEL = 'identifiant-du-modele-compatible'
.\.venv\Scripts\python.exe app.py --open
```

Remplacer l'identifiant par un modèle réellement disponible dans le compte et compatible avec Chat Completions et le mode JSON. Le connecteur utilise [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), avec `max_completion_tokens` pour l'API OpenAI directe et `max_tokens` pour les serveurs compatibles. Il n'envoie pas de paramètre de température, afin de prendre en charge les modèles qui ne l'acceptent pas. Les capacités des fournisseurs peuvent différer ; le repli demeure disponible.

Pour un modèle déjà installé sur un serveur [Ollama compatible OpenAI](https://docs.ollama.com/api/openai-compatibility) :

```powershell
$env:MS4ALL_LLM_BASE_URL = 'http://127.0.0.1:11434/v1'
$env:MS4ALL_LLM_MODEL = 'nom-du-modele-local-installe'
.\.venv\Scripts\python.exe app.py --open
```

Le prototype n'installe ni modèle ni pilote GPU. Le choix du modèle et son besoin en mémoire doivent être mesurés sur la machine cible. Aucune performance GPU ou qualité de modèle n'est présumée. Le délai réseau maximal d'un appel est de 30 secondes.

L'aperçu est conservé 15 minutes en mémoire du serveur. L'export avec son jeton reprend exactement ce rapport, sans rappeler le LLM. Toute modification des données ou options exige un nouvel aperçu. Jusqu'à 32 aperçus sont conservés.

## Format d'import

Les fichiers `data/demo_ozonation.json` et `data/demo_comparaison.json` constituent des exemples complets. Le validateur normalise les données et rejette notamment les nombres non finis, temps non croissants, identifiants inconnus, références incohérentes et champs obligatoires absents.

| Champ | Contenu |
| --- | --- |
| `schema_version`, `id`, `title`, `demo` | Version `1.0`, identifiant, titre et caractère synthétique explicite |
| `molecule`, `process`, `parameters` | Identité de la molécule mère, procédé et paramètres textuels |
| `time` | Unité, nature du temps et déclaration d'équivalence réelle |
| `species` | Identifiant stable, rôle, formule éventuelle, nombre de carbones, identité, structure éventuelle et documentation de danger |
| `series` | Au moins deux temps ; chaque point contient les effectifs de toutes les espèces déclarées |
| `reactions` | Liens déclarés entre espèces ; statut `observed` ou `synthetic` explicite |
| `mass_distribution` | Masses neutres, abondances et identifiants associés ; peut être vide |
| `sources`, `limitations` | Références identifiées et limites à conserver |

Les résultats bruts de MS4ALL devront être convertis vers ce format par un adaptateur lorsque leur contrat d'export sera fourni. Le DOCX et les PDF ne sont pas des formats d'import automatique dans ce POC.

## Vérification et benchmark

```powershell
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python benchmark.py --repeat 3
python export_examples.py
```

Le benchmark génère les deux scénarios pour les trois profils et écrit `output/benchmark.json` : temps total de génération, taille PDF, faits, avertissements et statut IA. Il mesure le pipeline logiciel, pas la validité chimique ni la qualité scientifique du modèle.

Avec `--ai`, il appelle explicitement le modèle configuré ; des frais API peuvent s'appliquer. Pour comparer API et local, changer la configuration et utiliser deux chemins `--output` différents. Les réponses rejetées sont visibles dans le statut `ai`, plutôt que comptées comme des succès IA. Compléter ces mesures par des cas à source absente, identité non résolue, sélection partielle et unités incohérentes. Les coûts monétaires et la VRAM ne sont pas mesurés automatiquement.

## Fichiers principaux

| Fichier | Responsabilité |
| --- | --- |
| `app.py` | Serveur local, endpoints JSON, mémoire d'aperçu et export |
| `core.py` | Validation, calculs et rédaction par profil |
| `llm.py` | Plan éditorial facultatif et contrôle de sa sortie |
| `pdf_report.py` | Mise en page PDF et graphiques vectoriels |
| `static/` | Interface sans CDN ni dépendance JavaScript |
| `benchmark.py` | Mesures reproductibles de la génération |

Le serveur écoute uniquement sur l'interface locale. Ce POC n'est pas un service multiutilisateur de production.
