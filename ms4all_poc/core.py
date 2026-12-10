"""Validation et rapport factuel, sans dépendance et sans appel de modèle."""
from __future__ import annotations

import copy
import math
import re
from urllib.parse import urlparse

PROFILES = {"student": "Étudiant", "researcher": "Chercheur", "industry": "Industriel"}
SECTION_TITLES = {"summary": "Synthèse", "kinetics": "Évolution des espèces", "species": "Espèces sélectionnées", "reactions": "Graphe de transformation", "mass": "Distribution de masses", "hazards": "Informations de danger et limites", "sources": "Sources et traçabilité"}
DEFAULT_SECTIONS = list(SECTION_TITLES)
PROFILE_SECTIONS = {
    "student": ["summary", "kinetics", "species", "hazards", "sources"],
    "researcher": DEFAULT_SECTIONS,
    "industry": ["summary", "kinetics", "hazards", "sources"],
}
MAX_SPECIES = 40
MAX_POINTS = 2000


def _fail(message):
    raise ValueError(message)


def _text(value, label, maximum=2000, nullable=False):
    if nullable and value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        _fail(f"{label} : texte non vide de {maximum} caractères maximum attendu.")
    if any(ord(c) < 32 and c not in "\n\t\r" for c in value):
        _fail(f"{label} : caractère de contrôle interdit.")
    return value.strip()


def _number(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < minimum or value > 1e15 or not math.isfinite(value):
        _fail(f"{label} : nombre fini entre {minimum} et 10^15 attendu.")
    return value


def _list(value, label, maximum=100, minimum=0):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        _fail(f"{label} : liste de {minimum} à {maximum} éléments attendue.")
    return value


def _object(value, label):
    if not isinstance(value, dict):
        _fail(f"{label} : objet attendu.")
    return value


def _identifier(value, label):
    value = _text(value, label, 64)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        _fail(f"{label} : identifiant alphanumérique attendu.")
    return value


def _references(values, source_ids, label):
    refs = _list(values, label, 100)
    if any(not isinstance(s, str) or s not in source_ids for s in refs):
        _fail(f"{label} : référence inconnue.")
    if len(set(refs)) != len(refs):
        _fail(f"{label} : référence dupliquée.")
    return list(refs)


def validate_dataset(data):
    """Retourne une copie normalisée ; ValueError en français si invalide.

    Les quantités sont des effectifs relatifs de simulation, jamais des
    concentrations. L'import n'établit pas la validité scientifique des données.
    """
    data = _object(data, "Jeu de données")
    if data.get("schema_version") != "1.0":
        _fail("Version du schéma non prise en charge : utiliser 1.0.")
    if type(data.get("demo")) is not bool:
        _fail("Le champ demo doit être un booléen explicite.")
    out = {"schema_version": "1.0", "id": _identifier(data.get("id"), "Simulation"), "title": _text(data.get("title"), "Titre", 200), "demo": data["demo"]}
    molecule = _object(data.get("molecule"), "Molécule")
    cid = molecule.get("cid")
    if cid is not None and (isinstance(cid, bool) or not isinstance(cid, int) or cid <= 0):
        _fail("CID : entier strictement positif ou null attendu.")
    out["molecule"] = {"name": _text(molecule.get("name"), "Nom de la molécule", 160), "formula": _text(molecule.get("formula"), "Formule", 100, True), "cid": cid}
    out["process"] = _text(data.get("process"), "Procédé", 300)
    time = _object(data.get("time"), "Temps")
    if time.get("kind") not in ("simulation", "experimental") or type(time.get("real_time_equivalent")) is not bool:
        _fail("Temps : kind et real_time_equivalent doivent être explicites.")
    out["time"] = {"unit": _text(time.get("unit"), "Unité du temps", 30), "kind": time["kind"], "real_time_equivalent": time["real_time_equivalent"]}
    params = _object(data.get("parameters"), "Paramètres")
    if len(params) > 30:
        _fail("30 paramètres maximum.")
    out["parameters"] = {_text(k, "Nom du paramètre", 100): _text(v, "Valeur du paramètre", 500) for k, v in params.items()}
    out["sources"] = []
    source_ids = set()
    for source in _list(data.get("sources"), "Sources", 100):
        source = _object(source, "Source")
        sid = _identifier(source.get("id"), "Identifiant de source")
        if sid in source_ids:
            _fail("Identifiant de source dupliqué.")
        source_ids.add(sid)
        url = source.get("url")
        if url is not None:
            url = _text(url, "Adresse source", 2000)
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
                _fail("Adresse de source : URL HTTP(S) sans identifiants attendue.")
        out["sources"].append({"id": sid, "title": _text(source.get("title"), "Titre de source", 300), "url": url, "kind": _text(source.get("kind"), "Type de source", 80)})
    out["species"] = []
    species_ids = set()
    for species in _list(data.get("species"), "Espèces", MAX_SPECIES, 1):
        species = _object(species, "Espèce")
        sid = _identifier(species.get("id"), "Identifiant d'espèce")
        if sid in species_ids:
            _fail("Identifiant d'espèce dupliqué.")
        species_ids.add(sid)
        if species.get("role") not in ("parent", "product") or species.get("identity_status") not in ("confirmed", "unresolved"):
            _fail("Rôle ou statut d'identification d'espèce invalide.")
        carbon = species.get("carbon_atoms")
        if isinstance(carbon, bool) or not isinstance(carbon, int) or not 0 <= carbon <= 10000:
            _fail("Nombre d'atomes de carbone : entier entre 0 et 10000 attendu.")
        hazard = _object(species.get("hazard"), "Danger")
        if hazard.get("status") not in ("not_documented", "documented"):
            _fail("Statut de danger invalide.")
        hazard_refs = _references(hazard.get("source_ids"), source_ids, "Sources de danger")
        if hazard["status"] == "documented" and not hazard_refs:
            _fail("Un danger documenté doit comporter une source.")
        if hazard["status"] == "documented" and species["identity_status"] == "unresolved":
            _fail("Un fragment non identifié ne peut pas recevoir un danger documenté attribué à une identité chimique.")
        formula = _text(species.get("formula"), "Formule d'espèce", 100, True)
        smiles = _text(species.get("smiles"), "SMILES", 2000, True)
        if species["identity_status"] == "unresolved" and smiles is not None:
            _fail("Une espèce non résolue ne doit pas recevoir une structure SMILES affirmée.")
        out["species"].append({"id": sid, "name": _text(species.get("name"), "Nom d'espèce", 160), "formula": formula, "carbon_atoms": carbon, "role": species["role"], "identity_status": species["identity_status"], "smiles": smiles, "source_ids": _references(species.get("source_ids"), source_ids, "Sources de l'espèce"), "hazard": {"status": hazard["status"], "summary": _text(hazard.get("summary"), "Résumé de danger", 2000), "source_ids": hazard_refs}})
    parents = [s for s in out["species"] if s["role"] == "parent"]
    if len(parents) != 1:
        _fail("Une et une seule espèce mère est nécessaire.")
    out["series"] = []
    previous = -1
    for point in _list(data.get("series"), "Série temporelle", MAX_POINTS, 2):
        point = _object(point, "Point temporel")
        t = _number(point.get("time"), "Temps")
        if t <= previous:
            _fail("Les temps doivent être strictement croissants et positifs ou nuls.")
        previous = t
        counts = _object(point.get("counts"), "Effectifs")
        if set(counts) != species_ids:
            _fail("Chaque point temporel doit contenir exactement toutes les espèces déclarées.")
        out["series"].append({"time": t, "counts": {sid: _number(value, "Effectif", 0) for sid, value in counts.items()}})
    if out["series"][0]["counts"][parents[0]["id"]] <= 0:
        _fail("L'effectif initial de l'espèce mère doit être strictement positif.")
    out["reactions"] = []
    for reaction in _list(data.get("reactions"), "Transformations", 160):
        reaction = _object(reaction, "Transformation")
        if reaction.get("from") not in species_ids or reaction.get("to") not in species_ids:
            _fail("Une transformation cite une espèce inconnue.")
        if reaction.get("evidence") not in ("synthetic", "observed"):
            _fail("Statut de transformation invalide.")
        out["reactions"].append({"from": reaction["from"], "to": reaction["to"], "label": _text(reaction.get("label"), "Libellé de transformation", 300), "evidence": reaction["evidence"]})
    out["mass_distribution"] = []
    for item in _list(data.get("mass_distribution"), "Distribution de masses", 200):
        item = _object(item, "Masse")
        ids = _list(item.get("species_ids"), "Espèces associées à la masse", MAX_SPECIES)
        if any(not isinstance(s, str) or s not in species_ids for s in ids) or len(set(ids)) != len(ids):
            _fail("La distribution de masses cite une espèce inconnue ou dupliquée.")
        out["mass_distribution"].append({"mass_da": _number(item.get("mass_da"), "Masse"), "abundance": _number(item.get("abundance"), "Abondance"), "species_ids": list(ids)})
    out["limitations"] = [_text(s, "Limite", 2000) for s in _list(data.get("limitations"), "Limites", 30)]
    if out["demo"] is False and any(r["evidence"] == "synthetic" for r in out["reactions"]):
        _fail("Un jeu contenant des transformations synthétiques doit porter demo=true.")
    return out


def number(value):
    return f"{value:.3g}".replace(".", ",")


def build_report(data, options=None):
    """Crée le rapport sans LLM. Sélection vide autorisée, espèces exclues tracées.

    Les indicateurs globaux restent calculés sur l'ensemble du jeu de données.
    Les figures d'espèces ne montrent que la sélection. Aucun score de risque
    n'est calculé à partir d'une simple liste de dangers.
    """
    data = validate_dataset(data)
    options = copy.deepcopy(_object(options if options is not None else {}, "Options"))
    profile = options.get("profile", "student")
    if not isinstance(profile, str) or profile not in PROFILES:
        _fail("Profil inconnu : student, researcher ou industry attendu.")
    all_ids = [s["id"] for s in data["species"]]
    selected_ids = _list(options.get("selected_species", all_ids), "Sélection d'espèces", MAX_SPECIES)
    if any(not isinstance(s, str) or s not in all_ids for s in selected_ids) or len(set(selected_ids)) != len(selected_ids):
        _fail("La sélection contient une espèce inconnue ou dupliquée.")
    sections = _list(options.get("sections", PROFILE_SECTIONS[profile]), "Sections", len(DEFAULT_SECTIONS))
    if any(not isinstance(s, str) or s not in SECTION_TITLES for s in sections) or len(set(sections)) != len(sections):
        _fail("Section inconnue ou dupliquée.")
    if not sections:
        _fail("Choisir au moins une section.")
    title = _text(options.get("title", "Rapport de dégradation du " + data["molecule"]["name"]), "Titre du rapport", 180)
    options = {"profile": profile, "selected_species": list(selected_ids), "sections": list(sections), "title": title}
    selected = [s for s in data["species"] if s["id"] in selected_ids]
    excluded = [s for s in data["species"] if s["id"] not in selected_ids]
    parent = next(s for s in data["species"] if s["role"] == "parent")
    first, last = data["series"][0], data["series"][-1]
    initial, final = first["counts"][parent["id"]], last["counts"][parent["id"]]
    decrease = (initial - final) / initial * 100
    carbon = [sum(p["counts"][s["id"]] * s["carbon_atoms"] for s in data["species"]) for p in data["series"]]
    carbon_deviation = max(abs(c - carbon[0]) for c in carbon) / carbon[0] * 100 if carbon[0] else None
    change = f"une diminution calculée de {number(decrease)} %" if decrease >= 0 else f"une augmentation calculée de {number(-decrease)} %"
    summary = f"L'effectif relatif de l'espèce mère passe de {number(initial)} à {number(final)} entre {number(first['time'])} et {number(last['time'])} {data['time']['unit']}, soit {change}. Ce calcul porte sur le jeu de données entier."
    warnings = []
    if data["demo"]:
        warnings.append("DÉMONSTRATION : valeurs et transformations synthétiques, créées pour tester le logiciel. Elles ne constituent pas une prédiction chimique ou une mesure expérimentale.")
    if not data["time"]["real_time_equivalent"]:
        warnings.append("L'axe temporel n'a pas d'équivalence établie avec un temps réel de traitement.")
    if excluded:
        warnings.append("Rapport filtré : " + ", ".join(s["name"] for s in excluded) + ". Aucune conclusion sur l'ensemble des produits ne peut être tirée de la seule sélection.")
    if not selected:
        warnings.append("Aucune espèce sélectionnée : les figures détaillées et les informations par espèce sont vides.")
    if any(s["identity_status"] == "unresolved" for s in selected):
        warnings.append("Des fragments restent non identifiés ; aucune structure ou toxicité ne leur est attribuée.")
    warnings.append("La diminution de l'espèce mère ne démontre ni l'innocuité des produits, ni la dépollution complète. Une donnée de danger ne suffit pas à caractériser un risque sans exposition et conditions pertinentes.")
    warnings.extend(data["limitations"])
    evidence = "dataset:" + data["id"]
    facts = [{"id": "F1", "text": summary, "source_ids": [], "evidence": [evidence + "#series"]}]
    carbon_text = "Bilan de carbone non calculable : inventaire initial nul."
    if carbon_deviation is not None:
        carbon_text = f"Contrôle interne : l'inventaire de carbone des espèces déclarées varie au maximum de {number(carbon_deviation)} % par rapport à l'état initial. Ce contrôle arithmétique ne valide pas les mécanismes réactionnels."
        facts.append({"id": "F2", "text": carbon_text, "source_ids": [], "evidence": [evidence + "#series", evidence + "#species"]})
        if carbon_deviation > 0.01:
            warnings.append(f"Bilan de carbone non conservé dans les espèces déclarées : écart maximal de {number(carbon_deviation)} %. Vérifier l'inventaire et les espèces manquantes avant interprétation.")
    facts.append({"id": "F3", "text": f"Périmètre du détail : {len(selected)} espèce(s) sélectionnée(s) et {len(excluded)} exclue(s). Les indicateurs globaux conservent le jeu de données entier.", "source_ids": [], "evidence": [evidence + "#species", "options:selected_species"]})
    unresolved = [s for s in selected if s["identity_status"] == "unresolved"]
    facts.append({"id": "F4", "text": f"Parmi les espèces sélectionnées, {len(unresolved)} identité(s) sont déclarées non résolues. Aucune structure ni toxicité ne peut être déduite de ce seul constat.", "source_ids": [], "evidence": [evidence + "#species"]})
    missing_hazard = [s for s in selected if s["hazard"]["status"] == "not_documented"]
    facts.append({"id": "F5", "text": f"Données de danger non documentées dans ce jeu pour {len(missing_hazard)} des {len(selected)} espèce(s) sélectionnée(s). Cette absence ne permet pas de conclure à l'innocuité.", "source_ids": [], "evidence": [evidence + "#species"]})
    explanations = {
        "student": "Une espèce mère est la molécule suivie au départ. Les produits de transformation peuvent s'accumuler puis diminuer à leur tour. Une courbe montre leur évolution dans le jeu de données ; elle ne permet pas, à elle seule, de conclure sur leur toxicité.",
        "researcher": "L'analyse distingue effectifs relatifs, identité déclarée, transformations renseignées et documentation de danger. Les incertitudes d'identification, la méthode de détection et la calibration doivent être établies avant une interprétation mécanistique ou cinétique expérimentale.",
        "industry": "Ces résultats servent à structurer une comparaison de scénarios et les besoins de validation. Sans calibration expérimentale, exposition et caractérisation des produits, ils ne permettent ni dimensionnement d'un procédé ni décision de conformité."
    }
    paragraphs = {
        "summary": [summary, explanations[profile]],
        "kinetics": [f"Axe horizontal : {data['time']['unit']} ; axe vertical : effectif relatif, sans unité de concentration. Les courbes affichent uniquement les espèces sélectionnées.", carbon_text],
        "species": ["Les identités et formules sont reprises du jeu importé. Une identité non résolue reste explicitement inconnue ; aucune structure chimique n'est générée à partir d'une simple formule.", "Aucune structure SMILES disponible pour les espèces sélectionnées." if selected and all(s["smiles"] is None for s in selected) else "Les structures éventuelles doivent être validées dans leur source."],
        "reactions": ["Les liens représentent les transformations déclarées entre espèces sélectionnées. Ils ne constituent pas des réactions équilibrées et ne prouvent pas un mécanisme ; leur statut synthétique ou observé reste explicite."],
        "mass": ["Distribution de masses fournie dans le jeu de données, filtrée sur les espèces sélectionnées. Il ne s'agit pas d'un spectre de masse expérimental. Une masse neutre en Da n'est pas un rapport m/z ; aucun état d'ionisation, adduit ou rendement instrumental n'est déduit."],
        "hazards": ["Les informations ci-dessous concernent uniquement la documentation disponible pour les espèces sélectionnées. « Non documenté » signifie absence d'information dans ce jeu, et ne signifie pas absence de danger. Aucun score global de risque n'est inféré."] + [s["name"] + " - " + ("DONNÉES DE DANGER NON DOCUMENTÉES DANS CE JEU. " if s["hazard"]["status"] == "not_documented" else "DONNÉES DÉCLARÉES DOCUMENTÉES, À VÉRIFIER DANS LES SOURCES. ") + s["hazard"]["summary"] + (" Sources : " + ", ".join(s["hazard"]["source_ids"]) + "." if s["hazard"]["source_ids"] else "") for s in selected],
        "sources": ["Les chiffres et graphiques proviennent exclusivement du jeu de données importé. Une référence d'identité chimique ou de documentation de base de données ne constitue pas une source de cinétique ou de toxicité.", f"Jeu de données : {data['id']} ; schéma : {data['schema_version']}. Contenu factuel produit par calcul et gabarit déterministes ; une IA éventuelle ne modifie pas ces valeurs."]
    }
    profile_reading = {
        "student": "Pour lire les courbes, choisissez un instant sur l'axe horizontal et comparez la hauteur des lignes. La baisse de la molécule de départ indique sa transformation ; les autres courbes montrent les espèces suivies, dont certaines restent sans identité précise.",
        "researcher": f"Le jeu comporte {len(data['series'])} points temporels et {len(data['species'])} espèces déclarées. Aucun intervalle d'incertitude, nombre de répétitions ou ajustement cinétique n'est déduit de ces seules séries. Les paramètres et la provenance doivent être conservés pour permettre la reproduction.",
        "industry": "Le constat utile à ce stade est la variation de la molécule cible, accompagnée de la liste des produits à caractériser. Pour décider d'un essai, il faut compléter l'identification des produits et les données de danger ; aucun gain économique ou résultat de conformité n'est calculé ici.",
    }
    paragraphs["kinetics"].append(profile_reading[profile])
    return {"title": title, "profile": profile, "simulation_id": data["id"], "demo": data["demo"], "summary": summary, "facts": facts, "warnings": warnings, "sections": [{"id": sid, "title": SECTION_TITLES[sid], "paragraphs": paragraphs[sid]} for sid in sections], "selected_species": selected, "excluded_species": excluded, "data": data, "options": options}
