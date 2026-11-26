"use strict";

// Le catalogue Python décrit les formulaires. Le navigateur garde la saisie
// et les aperçus, tandis que le serveur exécute les moteurs et écrit les journaux.
const $ = (id) => document.getElementById(id);
const etat = {
  catalogue: null,
  outil: null,
  valeurs: new Map(),
  champs: new Map(),
  analyse: null,
  derniereLigne: 0,
  timer: null,
  apercu: 0,
  fichierCourant: 0,
  ferme: false,
};
const titresStatuts = {
  en_cours: "En cours", termine: "Terminé", echec: "Échec", annule: "Arrêté",
};

function info(texte, erreur = false) {
  $("avis").textContent = texte;
  $("avis").classList.toggle("erreur", erreur);
  $("avis").hidden = !texte;
}

async function api(route, donnees) {
  const options = donnees === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Studio-Session": etat.catalogue.jeton },
    body: JSON.stringify(donnees),
  };
  const reponse = await fetch("/api/" + route, options);
  const json = await reponse.json();
  if (!reponse.ok) {
    throw new Error(json.erreur || "Le studio n’a pas terminé la requête.");
  }
  return json;
}

function bouton(texte, style = "bouton") {
  const element = document.createElement("button");
  element.type = "button";
  element.className = style;
  element.textContent = texte;
  return element;
}

function afficherVue(nom, navigation = null) {
  for (const vue of ["volume", "analyse", "ressources"]) {
    $(vue + "-view").hidden = vue !== nom;
  }
  for (const nav of document.querySelectorAll(".nav-btn")) {
    nav.classList.toggle("actif", nav === navigation);
  }
  info("");
}

function construireNavigation(outils) {
  const groupes = new Map();
  for (const outil of outils) {
    if (!groupes.has(outil.categorie)) {
      const section = document.createElement("section");
      const titre = document.createElement("p");
      titre.className = "groupe-label";
      titre.textContent = outil.categorie;
      section.append(titre);
      $("outils").append(section);
      groupes.set(outil.categorie, section);
    }
    const nav = bouton(outil.titre, "nav-btn");
    nav.dataset.outil = outil.identifiant;
    nav.addEventListener("click", () => afficherOutil(outil, nav));
    groupes.get(outil.categorie).append(nav);
  }
}

function valeursInitiales(outil) {
  const valeurs = Object.fromEntries(outil.champs.map((c) => [c.nom, c.defaut]));
  const fichier = $("volume").value.trim();
  if (fichier && ("raw" in valeurs || "entree" in valeurs)) {
    valeurs["raw" in valeurs ? "raw" : "entree"] = fichier;
  }
  if ("ordre" in valeurs && $("ordre").value !== "auto") {
    valeurs.ordre = $("ordre").value;
  }
  return valeurs;
}

function valeurChamp(champ, element) {
  return champ.type === "booleen" ? element.checked : element.value;
}

function lireFormulaire() {
  const resultat = {};
  for (const [nom, ligne] of etat.champs) {
    resultat[nom] = valeurChamp(ligne.champ, ligne.entree);
  }
  return resultat;
}

function conditions() {
  const valeurs = lireFormulaire();
  for (const ligne of etat.champs.values()) {
    const actif = !ligne.champ.actif_si || valeurs[ligne.champ.actif_si[0]] === ligne.champ.actif_si[1];
    ligne.bloc.hidden = !actif;
    ligne.entree.disabled = !actif;
  }
}

async function chemin(mode, action) {
  try {
    const reponse = await api("chemin", { mode });
    if (reponse.chemin) action(reponse.chemin);
  } catch (erreur) {
    info(erreur.message, true);
  }
}

function construireChamp(champ, valeur) {
  const bloc = document.createElement("div");
  bloc.className = "champ";
  const label = document.createElement("label");
  let entree;
  if (champ.type === "choix") {
    entree = document.createElement("select");
    for (const nom of champ.options) {
      entree.append(new Option(nom, nom));
    }
  } else if (champ.multiple && ["chemin", "dossier"].includes(champ.type)) {
    entree = document.createElement("textarea");
    entree.rows = 2;
  } else {
    entree = document.createElement("input");
    entree.type = champ.type === "booleen" ? "checkbox"
      : ["entier", "flottant"].includes(champ.type) && !champ.multiple ? "number" : "text";
    if (entree.type === "number") {
      entree.step = champ.type === "entier" ? "1" : "any";
      if (champ.minimum !== null) entree.min = champ.minimum;
      if (champ.maximum !== null) entree.max = champ.maximum;
    }
  }
  entree.id = "champ-" + champ.nom;
  if (champ.type === "booleen") {
    entree.checked = valeur === true || valeur === "true";
    label.className = "case";
    label.append(entree, champ.libelle);
  } else {
    entree.value = valeur ?? "";
    entree.required = champ.obligatoire && champ.nom !== "sortie";
    if (champ.nom === "sortie") entree.placeholder = "Créé automatiquement";
    if (champ.multiple && entree.tagName === "TEXTAREA") entree.placeholder = "Un chemin par ligne";
    label.append(champ.libelle);
    if (["chemin", "dossier"].includes(champ.type)) {
      const ligne = document.createElement("span");
      ligne.className = "champ-fichier";
      const choisir = bouton("Parcourir");
      choisir.addEventListener("click", () => {
        const mode = champ.type === "dossier" ? "dossier" : champ.nom === "raw" ? "volume" : "fichier";
        chemin(mode, (choix) => {
          if (champ.nom === "sortie") {
            // Un dossier neuf permet de garder les résultats des essais précédents.
            const date = new Date().toISOString().replace(/[-:.TZ]/g, "");
            entree.value = choix.replace(/[\\/]+$/, "") + "\\" + etat.outil.identifiant + "_" + date;
          } else if (champ.multiple && entree.value.trim()) {
            entree.value += "\n" + choix;
          } else {
            entree.value = choix;
          }
          conditions();
        });
      });
      ligne.append(entree, choisir);
      label.append(ligne);
    } else {
      label.append(entree);
    }
  }
  entree.addEventListener("change", conditions);
  bloc.append(label);
  if (champ.aide) {
    const aide = document.createElement("small");
    aide.textContent = champ.aide;
    bloc.append(aide);
  }
  etat.champs.set(champ.nom, { champ, entree, bloc });
  return bloc;
}

function afficherOutil(outil, navigation, reinitialiser = false) {
  if (etat.outil && !reinitialiser) {
    etat.valeurs.set(etat.outil.identifiant, lireFormulaire());
  }
  etat.outil = outil;
  afficherVue("analyse", navigation);
  $("titre-outil").textContent = outil.titre;
  $("description-outil").textContent = outil.description;
  etat.champs.clear();
  $("champs").replaceChildren();
  const valeurs = reinitialiser ? valeursInitiales(outil)
    : etat.valeurs.get(outil.identifiant) || valeursInitiales(outil);
  for (const champ of outil.champs) {
    $("champs").append(construireChamp(champ, valeurs[champ.nom]));
  }
  conditions();
}

function demandeCoupe() {
  return { fichier: $("volume").value.trim(), numero: $("numero").value,
    ordre: $("ordre").value, vue_poster: $("vue-poster").checked };
}

async function afficherCoupe() {
  if (!$("volume-form").reportValidity()) return;
  const numeroRequete = ++etat.apercu;
  $("afficher").disabled = true;
  $("image-texte").textContent = "Lecture de la coupe…";
  $("image-texte").hidden = !$("image-coupe").hidden;
  info("");
  try {
    const vue = await api("coupe", demandeCoupe());
    if (numeroRequete !== etat.apercu) return;
    $("image-coupe").src = vue.image;
    $("image-coupe").alt = "Coupe Fiji " + vue.fiji + " du volume " + vue.source;
    $("image-coupe").hidden = false;
    $("image-texte").hidden = true;
    $("coupe-titre").textContent = "Fiji " + vue.fiji;
    $("coupe-infos").textContent = vue.largeur + " × " + vue.hauteur + " · "
      + vue.type_pixels + " · " + vue.total + " coupes";
    $("numero").max = vue.total;
    $("coupes").max = vue.total;
    $("coupes").value = vue.fiji;
    $("coupes").disabled = vue.total < 2;
    $("coupe-prec").disabled = vue.fiji <= 1;
    $("coupe-suiv").disabled = vue.fiji >= vue.total;
  } catch (erreur) {
    if (numeroRequete !== etat.apercu) return;
    $("image-coupe").hidden = true;
    $("image-texte").hidden = false;
    $("image-texte").textContent = erreur.message;
    $("coupe-titre").textContent = "Aperçu";
    $("coupe-infos").textContent = "";
  } finally {
    if (numeroRequete === etat.apercu) $("afficher").disabled = false;
  }
}

function changerCoupe(numero) {
  $("numero").value = numero;
  afficherCoupe();
}

function onglet(nom) {
  for (const valeur of ["resultats", "journal"]) {
    const actif = valeur === nom;
    $("tab-" + valeur).classList.toggle("actif", actif);
    $("tab-" + valeur).setAttribute("aria-pressed", String(actif));
    $("panneau-" + valeur).hidden = !actif;
  }
}

function tracerLignes(lignes) {
  for (const ligne of lignes) {
    const span = document.createElement("span");
    span.className = ligne.type;
    span.textContent = ligne.texte.replace(/\r?\n$/, "") + "\n";
    $("journal").append(span);
    etat.derniereLigne = ligne.id;
  }
  while ($("journal").childElementCount > 1600) {
    $("journal").firstElementChild.remove();
  }
  if (lignes.length) {
    const zone = $("journal").parentElement;
    zone.scrollTop = zone.scrollHeight;
  }
}

async function afficherFichier(fichier) {
  if (!fichier || !etat.analyse) return;
  const cle = ++etat.fichierCourant;
  const url = "/api/resultat?id=" + encodeURIComponent(etat.analyse.id) + "&numero=" + fichier.id;
  const cadre = $("apercu-resultat");
  $("ouvrir-resultat").href = url;
  cadre.replaceChildren();
  if ([".png", ".jpg", ".jpeg"].includes(fichier.extension)) {
    const image = document.createElement("img");
    image.src = url;
    image.alt = fichier.nom;
    cadre.append(image);
    return;
  }
  const texte = document.createElement("p");
  cadre.append(texte);
  if ([".tif", ".tiff"].includes(fichier.extension)) {
    texte.textContent = "Lecture de la première page TIFF…";
    try {
      const vue = await api("coupe", { fichier: etat.analyse.sortie + "/" + fichier.nom,
        numero: 1, ordre: "auto", vue_poster: false });
      if (cle !== etat.fichierCourant) return;
      const image = document.createElement("img");
      image.src = vue.image;
      image.alt = "Première page de " + fichier.nom;
      cadre.replaceChildren(image);
    } catch (erreur) {
      texte.textContent = erreur.message;
    }
    return;
  }
  if (![".json", ".csv", ".txt"].includes(fichier.extension)) {
    texte.textContent = "Ouvrir le fichier pour voir son contenu.";
    return;
  }
  texte.textContent = "Lecture…";
  try {
    const reponse = await fetch(url);
    if (!reponse.ok) throw new Error("Le résultat n’est plus accessible.");
    if (Number(reponse.headers.get("Content-Length")) > 524288) {
      if (reponse.body) await reponse.body.cancel();
      texte.textContent = "Fichier volumineux. Utiliser le lien pour afficher le fichier complet.";
      return;
    }
    const contenu = await reponse.text();
    if (cle !== etat.fichierCourant) return;
    const pre = document.createElement("pre");
    pre.textContent = contenu;
    cadre.replaceChildren(pre);
  } catch (erreur) {
    texte.textContent = erreur.message;
  }
}

function afficherAnalyse(analyse) {
  const precedente = etat.analyse;
  const nouvelle = !precedente || analyse.id !== precedente.id;
  if (nouvelle) {
    etat.derniereLigne = 0;
    etat.fichierCourant++;
    $("journal").replaceChildren();
    $("apercu-resultat").replaceChildren();
  }
  etat.analyse = analyse;
  const actif = analyse.statut === "en_cours";
  $("lancer").disabled = actif;
  $("diagnostic").disabled = actif;
  $("annuler").disabled = !actif;
  $("quitter").disabled = actif;
  $("activite").textContent = actif ? "Calcul en cours" : "Studio prêt";
  $("titre-analyse").textContent = analyse.titre;
  $("statut-analyse").hidden = false;
  $("statut-analyse").textContent = titresStatuts[analyse.statut];
  $("statut-analyse").classList.toggle("erreur", analyse.statut === "echec");
  $("chemin-journal").textContent = analyse.journal;
  $("ouvrir-journal").href = "/api/journal?id=" + encodeURIComponent(analyse.id);
  $("ouvrir-journal").hidden = false;
  tracerLignes(analyse.lignes);

  $("dossier-resultats").hidden = !analyse.sortie;
  $("chemin-resultats").textContent = analyse.sortie || "";
  $("ouvrir-dossier").disabled = actif;
  $("zone-resultats").hidden = !analyse.fichiers.length;
  $("resultats-texte").hidden = Boolean(analyse.fichiers.length);
  if (!analyse.fichiers.length) {
    $("resultats-texte").textContent = actif ? "Résultats en cours de calcul…"
      : analyse.statut === "echec" ? "Le calcul a échoué. Le journal contient le message Python."
      : "Aucun fichier à afficher pour cette exécution.";
  }
  if (analyse.fichiers.length && (nouvelle || !precedente.fichiers.length)) {
    $("fichiers").replaceChildren(...analyse.fichiers.map(
      (fichier) => new Option(fichier.nom, fichier.id)));
    afficherFichier(analyse.fichiers[0]);
  }
  if (!actif && precedente?.statut === "en_cours") {
    onglet(analyse.statut === "termine" && analyse.fichiers.length ? "resultats" : "journal");
  }
}

// Polling incrémental : les sorties d’un moteur long restent lisibles sans
// affecter la navigation dans les formulaires.
async function suivreAnalyse() {
  if (!etat.analyse || etat.ferme) return;
  try {
    const cle = encodeURIComponent(etat.analyse.id);
    const reponse = await api("analyse?id=" + cle + "&apres=" + etat.derniereLigne);
    if (reponse.analyse) {
      afficherAnalyse(reponse.analyse);
      if (reponse.analyse.statut === "en_cours") {
        etat.timer = setTimeout(suivreAnalyse, 650);
      }
    }
  } catch (erreur) {
    info(erreur.message, true);
    etat.timer = setTimeout(suivreAnalyse, 2500);
  }
}

async function lancer(donnees) {
  $("lancer").disabled = $("diagnostic").disabled = true;
  info("");
  try {
    const analyse = await api("lancer", donnees);
    clearTimeout(etat.timer);
    afficherAnalyse(analyse);
    onglet("journal");
    etat.timer = setTimeout(suivreAnalyse, 400);
  } catch (erreur) {
    $("lancer").disabled = $("diagnostic").disabled = etat.analyse?.statut === "en_cours";
    info(erreur.message, true);
  }
}

async function action(route, donnees = {}) {
  try {
    const resultat = await api(route, donnees);
    if (resultat.message) {
      info(resultat.message + (resultat.journal ? " Journal · " + resultat.journal : ""));
    }
    return resultat;
  } catch (erreur) {
    info(erreur.message, true);
    return null;
  }
}

function ouvrirGuidage() {
  action("guidage", demandeCoupe());
}

async function copierCommande() {
  if (!etat.outil || !$("analyse-form").reportValidity()) return;
  try {
    const resultat = await api("commande", { outil: etat.outil.identifiant, valeurs: lireFormulaire() });
    const champSortie = etat.champs.get("sortie");
    if (champSortie && !champSortie.entree.value.trim()) champSortie.entree.value = resultat.sortie;
    try {
      await navigator.clipboard.writeText(resultat.commande);
      info("Commande Python copiée.");
    } catch {
      info(resultat.commande);
    }
  } catch (erreur) {
    info(erreur.message, true);
  }
}

async function initialiser() {
  try {
    etat.catalogue = await api("catalogue");
    construireNavigation(etat.catalogue.outils);
    $("volume").value = etat.catalogue.volume;
    $("liens-cdr").hidden = !etat.catalogue.cdr;
    $("cdr-absente").hidden = etat.catalogue.cdr;
    $("chemin-python").textContent = etat.catalogue.python;
    $("activite").textContent = "Studio prêt";
    const reprise = await api("analyse");
    if (reprise.analyse) {
      afficherAnalyse(reprise.analyse);
      etat.timer = setTimeout(suivreAnalyse, 500);
    }
    if ($("volume").value) afficherCoupe();
  } catch (erreur) {
    $("activite").textContent = "Connexion interrompue";
    info(erreur.message, true);
  }
}

$("nav-volume").addEventListener("click", (e) => afficherVue("volume", e.currentTarget));
$("nav-ressources").addEventListener("click", (e) => afficherVue("ressources", e.currentTarget));
$("volume-form").addEventListener("submit", (e) => { e.preventDefault(); afficherCoupe(); });
function synchroniserSource() {
  const choix = $("volume").value.trim();
  $("numero").removeAttribute("max");
  if (!choix.toLowerCase().endsWith(".raw")) $("numero").value = "1";
  // Les formulaires déjà ouverts suivent le choix explicite d'une nouvelle source.
  for (const valeurs of etat.valeurs.values()) {
    if ("raw" in valeurs) valeurs.raw = choix;
    if ("entree" in valeurs) valeurs.entree = choix;
  }
  for (const nom of ["raw", "entree"]) {
    if (etat.champs.has(nom)) etat.champs.get(nom).entree.value = choix;
  }
}
$("volume").addEventListener("change", synchroniserSource);
$("choisir-volume").addEventListener("click", () => chemin("volume", (choix) => {
  $("volume").value = choix;
  synchroniserSource();
  afficherCoupe();
}));
$("vue-poster").addEventListener("change", afficherCoupe);
$("coupes").addEventListener("input", () => { $("numero").value = $("coupes").value; });
$("coupes").addEventListener("change", afficherCoupe);
$("coupe-prec").addEventListener("click", () => changerCoupe(Number($("numero").value)-1));
$("coupe-suiv").addEventListener("click", () => changerCoupe(Number($("numero").value)+1));
$("guidage").addEventListener("click", ouvrirGuidage);
$("guidage-ressources").addEventListener("click", ouvrirGuidage);
$("arreter-guidage").addEventListener("click", () => action("arreter-guidage"));
$("analyse-form").addEventListener("submit", (e) => {
  e.preventDefault();
  if (etat.outil) lancer({ outil: etat.outil.identifiant, valeurs: lireFormulaire() });
});
$("reinitialiser").addEventListener("click", () => {
  if (etat.outil) afficherOutil(etat.outil, document.querySelector(".nav-btn.actif"), true);
});
$("annuler").addEventListener("click", () => action("annuler"));
$("copier-commande").addEventListener("click", copierCommande);
$("tab-resultats").addEventListener("click", () => onglet("resultats"));
$("tab-journal").addEventListener("click", () => onglet("journal"));
$("fichiers").addEventListener("change", () => {
  afficherFichier(etat.analyse?.fichiers.find((f) => String(f.id) === $("fichiers").value));
});
$("ouvrir-dossier").addEventListener("click", () => action("ouvrir", { id: etat.analyse?.id }));
$("ouvrir-studio").addEventListener("click", () => action("ouvrir"));
$("diagnostic").addEventListener("click", () => {
  const premier = etat.catalogue.outils[0];
  afficherOutil(etat.outil || premier);
  lancer({ outil: "diagnostic" });
});
$("quitter").addEventListener("click", async () => {
  if (!(await action("quitter"))) return;
  etat.ferme = true;
  clearTimeout(etat.timer);
  $("activite").textContent = "Studio arrêté";
  for (const element of document.querySelectorAll("button, input, select, textarea")) {
    element.disabled = true;
  }
});

initialiser();
