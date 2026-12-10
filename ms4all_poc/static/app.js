"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";
  const COLORS = ["#00877c", "#e4a241", "#5c82ae", "#a58bc7", "#da7c79", "#67a786", "#897d69", "#b59f4f"];
  const PROFILES = { student: "Étudiant", researcher: "Chercheur", industry: "Industriel" };
  const PROFILE_SECTIONS = { student: ["summary", "kinetics", "species", "hazards", "sources"], researcher: ["summary", "kinetics", "species", "reactions", "mass", "hazards", "sources"], industry: ["summary", "kinetics", "hazards", "sources"] };
  const SECTION_DEFINITIONS = [
    { id: "summary", title: "Synthèse adaptée au public", available: () => true },
    { id: "kinetics", title: "Évolution des espèces", available: (d) => d.series.length > 0, missing: "Séries temporelles absentes" },
    { id: "species", title: "Produits et structures disponibles", available: (d) => d.species.length > 0, missing: "Aucune espèce fournie" },
    { id: "reactions", title: "Transformations déclarées", available: (d) => d.reactions.length > 0, missing: "Événements réactionnels absents" },
    { id: "mass", title: "Distribution des masses neutres", available: (d) => d.mass_distribution.length > 0, missing: "Distribution de masses absente" },
    { id: "hazards", title: "Dangers et données de toxicité", available: (d) => d.species.length > 0, missing: "Aucune espèce fournie" },
    { id: "sources", title: "Sources et limites", available: () => true },
  ];
  const state = { data: null, report: null, busy: false, selected: new Set(), sections: new Set(), config: {}, examples: [], request: 0 };

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined && text !== null) node.textContent = String(text);
    if (className) node.className = className;
    return node;
  }
  function svgNode(tag, attrs, text) {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, String(value)));
    if (text !== undefined) node.textContent = String(text);
    return node;
  }
  function append(parent, ...children) { children.filter(Boolean).forEach((child) => parent.append(child)); return parent; }
  function clearError() { $("error").hidden = true; $("error").textContent = ""; }
  function showError(error) { $("error").textContent = error instanceof Error ? error.message : String(error); $("error").hidden = false; }
  function announce(message) { $("status").textContent = message; $("status").hidden = !message; }
  function isFiniteNumber(value) { return typeof value === "number" && Number.isFinite(value); }
  function numeric(value) { return isFiniteNumber(value) ? value : null; }
  function formatNumber(value) { return isFiniteNumber(value) ? new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 3 }).format(value) : "Non disponible"; }
  function safeLink(url) { try { const parsed = new URL(url); return ["http:", "https:"].includes(parsed.protocol) ? parsed.href : null; } catch { return null; } }
  function speciesName(id) { return state.data.species.find((s) => s.id === id)?.name || id; }
  function ids(value) { return Array.isArray(value) ? value : value === undefined || value === null ? [] : [value]; }
  function busy(value, message) {
    state.busy = value;
    document.body.classList.toggle("busy", value);
    document.querySelectorAll(".configuration input, .configuration select, .configuration button, .toolbar-actions button").forEach((n) => { n.disabled = value; });
    if (!value) {
      $("example-select").disabled = !state.examples.length;
      $("use-llm").disabled = !state.config.llm_configured;
      document.querySelectorAll("[data-unavailable='true']").forEach((n) => { n.disabled = true; });
      $("preview-button").disabled = !state.data;
      $("export-data").disabled = !state.data;
    }
    $("pdf-button").disabled = value || !state.report?.preview_token;
    $("preview-button").textContent = value ? "Préparation en cours…" : "Générer le pré-rapport";
    if (message !== undefined) announce(message);
  }
  async function api(path, body) {
    const response = await fetch(path, body === undefined ? { cache: "no-store" } : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!response.ok) {
      let detail = `La requête a échoué (${response.status}).`;
      try { const result = await response.json(); detail = typeof result.error === "string" ? result.error : typeof result.detail === "string" ? result.detail : JSON.stringify(result.error || result.detail || result); } catch { /* The status already gives a useful error. */ }
      throw new Error(detail);
    }
    return response;
  }
  function options() {
    return { profile: document.querySelector("input[name=profile]:checked").value, selected_species: Array.from(state.selected), sections: Array.from(state.sections), title: $("report-title").value.trim() || state.data?.title || "Rapport de simulation", use_llm: Boolean(state.config.llm_configured && $("use-llm").checked) };
  }
  function presetSections(data) {
    const profile = document.querySelector("input[name=profile]:checked").value;
    return SECTION_DEFINITIONS.filter((section) => PROFILE_SECTIONS[profile].includes(section.id) && section.available(data)).map((section) => section.id);
  }
  function invalidate() {
    if (state.report) { state.report = null; $("stale-notice").hidden = false; }
    $("pdf-button").disabled = true;
    updateCounts();
    renderExploration();
  }
  function updateCounts() {
    $("section-count").textContent = `${state.sections.size} sélectionnées`;
    if (!state.data) return;
    const products = state.data.species.filter((s) => s.role !== "parent");
    $("species-count").textContent = `${products.filter((s) => state.selected.has(s.id)).length} / ${products.length}`;
  }
  function renderControls() {
    const sectionList = $("section-options"); sectionList.replaceChildren();
    SECTION_DEFINITIONS.forEach((section) => {
      const available = section.available(state.data);
      const label = element("label", null, `check-row${available ? "" : " unavailable"}`);
      const input = element("input"); input.type = "checkbox"; input.checked = state.sections.has(section.id); input.disabled = !available;
      if (!available) input.dataset.unavailable = "true";
      input.addEventListener("change", () => { input.checked ? state.sections.add(section.id) : state.sections.delete(section.id); invalidate(); });
      const text = element("span", section.title); if (!available) text.append(element("small", section.missing));
      append(label, input, text); sectionList.append(label);
    });
    const speciesList = $("species-options"); speciesList.replaceChildren();
    const products = state.data.species.filter((s) => s.role !== "parent");
    products.forEach((species) => {
      const label = element("label", null, "check-row"); const input = element("input"); input.type = "checkbox"; input.checked = state.selected.has(species.id);
      input.addEventListener("change", () => { input.checked ? state.selected.add(species.id) : state.selected.delete(species.id); invalidate(); });
      const text = element("span"); append(text, element("span", species.name || species.id), element("small", species.formula || "Formule absente", "species-formula"));
      if (species.identity_status !== "confirmed") text.append(element("span", "Identité non résolue", "species-tag"));
      append(label, input, text); speciesList.append(label);
    });
    if (!products.length) speciesList.append(element("p", "Aucun produit de transformation fourni.", "muted small"));
    updateCounts();
  }
  function normalizeDataset(data) {
    if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error("Le fichier doit contenir un objet JSON de simulation.");
    if (!data.id || !data.molecule || !Array.isArray(data.species)) throw new Error("Données incomplètes : id, molecule et species sont obligatoires. Utilisez l’export d’un exemple comme modèle.");
    if (data.species.some((s) => !s || typeof s.id !== "string" || !s.id)) throw new Error("Chaque espèce doit avoir un identifiant texte non vide.");
    if (new Set(data.species.map((s) => s.id)).size !== data.species.length) throw new Error("Les identifiants des espèces doivent être uniques.");
    for (const key of ["series", "reactions", "mass_distribution", "sources", "limitations"]) {
      if (data[key] === undefined) data[key] = [];
      if (!Array.isArray(data[key])) throw new Error(`Le champ ${key} doit être une liste.`);
    }
    return data;
  }
  function installDataset(data, imported) {
    state.data = normalizeDataset(data); state.report = null;
    state.selected = new Set(state.data.species.map((s) => s.id));
    state.sections = new Set(presetSections(state.data));
    $("report-title").value = state.data.title || `Rapport — ${state.data.molecule.name || "Simulation"}`;
    $("data-badge").textContent = state.data.demo ? "DÉMONSTRATION" : "DONNÉES IMPORTÉES";
    $("data-badge").className = `badge ${state.data.demo ? "badge-demo" : "badge-import"}`;
    $("dataset-meta").textContent = `${state.data.molecule.name || "Molécule"} · ${state.data.process || "Procédé non précisé"}`;
    if (imported) {
      let option = document.querySelector("#example-select option[value='__imported__']");
      if (!option) { option = element("option", "Jeu de données importé"); option.value = "__imported__"; $("example-select").append(option); }
      $("example-select").value = "__imported__";
    }
    $("stale-notice").hidden = true;
    renderControls(); renderExploration();
    $("panel-report").replaceChildren(append(element("div", null, "empty-state"), element("span", "▤", "empty-symbol"), element("h3", "Vos données sont prêtes"), element("p", "Générez le pré-rapport pour consulter l’analyse adaptée à votre profil.")));
    $("preview-button").disabled = false; $("pdf-button").disabled = true; $("export-data").disabled = false;
  }
  async function loadExample(id) {
    const requestId = ++state.request;
    clearError(); busy(true, "Chargement du jeu de données…");
    try { const response = await api(`/api/examples/${encodeURIComponent(id)}`); const data = await response.json(); if (requestId !== state.request) return; installDataset(data, false); announce("Données chargées. Le pré-rapport est en cours de préparation."); }
    catch (error) { showError(error); announce(""); }
    finally { busy(false); }
    if (state.data && requestId === state.request) await generatePreview();
  }
  async function generatePreview() {
    if (!state.data || state.busy) return;
    clearError(); busy(true, "Préparation du rapport à partir des données et sources fournies…");
    try {
      const body = { data: state.data, options: options() };
      const response = await api("/api/preview", body); const report = await response.json();
      state.report = report; $("stale-notice").hidden = true; renderReport(report); activateTab("report");
      announce("Pré-rapport prêt. Vérifiez le contenu avant de télécharger le PDF.");
    } catch (error) { state.report = null; showError(error); announce(""); }
    finally { busy(false); }
  }
  function sourcesList(sources) {
    const list = element("ol", null, "source-list");
    sources.forEach((source) => { const li = element("li"); const href = safeLink(source.url); const title = `${source.id ? `[${source.id}] ` : ""}${source.title || source.url || "Source fournie"}`; if (href) { const a = element("a", title); a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer"; li.append(a); } else li.textContent = title; list.append(li); });
    return list;
  }
  function warningBox(title, messages) { const box = element("div", null, "report-warning"); box.append(element("strong", title)); const list = element("ul"); messages.forEach((message) => list.append(element("li", message))); box.append(list); return box; }
  function renderReport(report) {
    const container = $("panel-report"); container.replaceChildren(); const doc = element("article", null, "report-document");
    const kicker = element("div", null, "report-kicker"); append(kicker, element("span", "RAPPORT DE SIMULATION"), element("span", `LECTURE ${PROFILES[report.profile] || PROFILES[options().profile] || report.profile}`));
    append(doc, kicker, element("h1", report.title || options().title, "report-title"), element("p", `${state.data.molecule.name || "Molécule"} · ${state.data.process || "Procédé non précisé"} · Référence ${report.simulation_id || state.data.id}`, "report-subtitle"));
    if (report.demo || state.data.demo) doc.append(warningBox("Jeu de données de démonstration", ["Ces résultats illustrent le fonctionnement du prototype. Ils ne constituent pas une validation expérimentale du procédé ni une évaluation réglementaire."]));
    if (report.summary) doc.append(element("div", report.summary, "report-summary"));
    const selected = report.selected_species || state.data.species.filter((s) => state.selected.has(s.id));
    const excluded = report.excluded_species || state.data.species.filter((s) => !state.selected.has(s.id));
    doc.append(element("div", `${selected.length} espèces incluses · ${excluded.length} exclues de la sélection détaillée. Les conclusions sur les espèces sélectionnées ne décrivent pas la toxicité de l’ensemble du mélange.`, "report-scope"));
    if (Array.isArray(report.facts) && report.facts.length) { doc.append(element("h3", "Constats issus des données")); const facts = element("div", null, "fact-list"); report.facts.forEach((fact) => { const box = element("div", null, "fact-item"); box.append(element("span", `${fact.id || "CONSTAT"}${fact.source_ids?.length ? ` · ${fact.source_ids.join(", ")}` : ""}`, "fact-id")); if (Array.isArray(fact.evidence) && fact.evidence.length) box.append(element("small", `Preuves : ${fact.evidence.join(" ; ")}`, "fact-provenance")); box.append(element("span", fact.text || "")); facts.append(box); }); doc.append(facts); }
    (report.sections || []).forEach((section, index) => { const body = element("section"); const heading = element("h3"); append(heading, element("span", String(index + 1).padStart(2, "0"), "section-number"), element("span", section.title || section.id)); body.append(heading); (section.paragraphs || []).forEach((paragraph) => body.append(element("p", paragraph))); doc.append(body); });
    if (Array.isArray(report.warnings) && report.warnings.length) doc.append(warningBox("Limites à conserver dans l’interprétation", report.warnings));
    if (state.sections.has("sources") && state.data.sources.length) { doc.append(element("h3", "Références disponibles")); doc.append(sourcesList(state.data.sources)); }
    if (report.ai?.message) doc.append(element("div", report.ai.message, "ai-note"));
    container.append(doc); $("preview-heading").textContent = `Pré-rapport · ${PROFILES[report.profile] || PROFILES[options().profile]}`;
  }
  function viewIntro(panel, title, description) { panel.replaceChildren(); append(panel, element("h3", title, "view-heading"), element("p", description, "view-description")); }
  function renderExploration() { if (!state.data) return; renderCurves(); renderSpecies(); renderReactions(); renderMass(); }
  function chartBase(panel, width, height, title) { const frame = element("div", null, "chart-frame"); const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title }); svg.append(svgNode("title", {}, title)); frame.append(svg); panel.append(frame); return svg; }
  function renderCurves() {
    const panel = $("panel-curves"); viewIntro(panel, "Évolution des espèces", "Comptages fournis par la simulation, pour les espèces sélectionnées. Ces valeurs ne sont pas automatiquement des concentrations.");
    const points = state.data.series.filter((p) => isFiniteNumber(p.time) && p.counts && typeof p.counts === "object").slice().sort((a, b) => a.time - b.time);
    if (!points.length) { panel.append(element("p", "Aucune série temporelle exploitable dans ce jeu de données.", "chart-note")); return; }
    const series = state.data.species.filter((s) => state.selected.has(s.id) && points.some((p) => isFiniteNumber(p.counts[s.id])));
    if (!series.length) { panel.append(element("p", "Aucune espèce sélectionnée avec des comptages disponibles.", "chart-note")); return; }
    const W = 800, H = 340, L = 55, R = 22, T = 27, B = 54;
    const tMin = points[0].time, tMax = points[points.length - 1].time; let maximum = 0;
    series.forEach((s) => points.forEach((p) => { if (isFiniteNumber(p.counts[s.id])) maximum = Math.max(maximum, p.counts[s.id]); }));
    const yMax = maximum || 1, x = (v) => L + (v - tMin) / (tMax - tMin || 1) * (W - L - R), y = (v) => H - B - v / yMax * (H - B - T);
    const svg = chartBase(panel, W, H, "Comptages des espèces en fonction du temps simulé");
    for (let i = 0; i <= 4; i++) { const value = yMax * i / 4; svg.append(svgNode("line", { x1: L, y1: y(value), x2: W - R, y2: y(value), stroke: "#e9eff0" }), svgNode("text", { x: L - 10, y: y(value) + 4, "text-anchor": "end", fill: "#7b8f97", "font-size": 10 }, formatNumber(value))); }
    for (let i = 0; i <= 4; i++) { const value = tMin + (tMax - tMin) * i / 4; svg.append(svgNode("text", { x: x(value), y: H - B + 22, "text-anchor": "middle", fill: "#7b8f97", "font-size": 10 }, formatNumber(value))); }
    svg.append(svgNode("text", { x: L, y: 13, fill: "#738a94", "font-size": 10 }, "Comptage (valeur fournie)"), svgNode("text", { x: (W + L - R) / 2, y: H - 8, "text-anchor": "middle", fill: "#738a94", "font-size": 10 }, `Temps simulé (${state.data.time?.unit || "unité non précisée"})`));
    series.forEach((species, index) => {
      const color = COLORS[index % COLORS.length]; let path = "", connected = false;
      points.forEach((point) => { const value = numeric(point.counts[species.id]); if (value === null) { connected = false; return; } path += `${connected ? "L" : "M"}${x(point.time)},${y(value)} `; connected = true; });
      svg.append(svgNode("path", { d: path, fill: "none", stroke: color, "stroke-width": 2.5, "stroke-linecap": "round", "stroke-linejoin": "round" }));
      points.forEach((point) => { const value = numeric(point.counts[species.id]); if (value === null) return; const dot = svgNode("circle", { cx: x(point.time), cy: y(value), r: 3.2, fill: "white", stroke: color, "stroke-width": 1.8 }); dot.append(svgNode("title", {}, `${species.name}: ${formatNumber(value)} à t=${formatNumber(point.time)}`)); svg.append(dot); });
    });
    const legend = element("div", null, "chart-legend"); series.forEach((s, index) => { const entry = element("span", null, "legend-item"); const dot = element("span", null, "legend-dot"); dot.style.backgroundColor = COLORS[index % COLORS.length]; append(entry, dot, element("span", s.name || s.id)); legend.append(entry); }); panel.append(legend);
    panel.append(element("p", "Le temps de simulation ne fournit pas une durée de traitement réelle. Les courbes affichent les valeurs fournies, sans intervalle d’incertitude ajouté.", "chart-note"));
  }
  function renderSpecies() {
    const panel = $("panel-species"); viewIntro(panel, "Espèces et produits de transformation", "Toutes les espèces du jeu de données restent visibles. Les lignes grisées sont exclues des détails du rapport. Une formule brute ne suffit pas à identifier un isomère.");
    const wrap = element("div", null, "table-wrap"), table = element("table"), head = element("thead"), header = element("tr");
    ["ESPÈCE", "IDENTITÉ", "DANGER / TOXICITÉ", "PÉRIMÈTRE"].forEach((text) => header.append(element("th", text))); head.append(header); table.append(head); const body = element("tbody");
    state.data.species.forEach((species) => { const selected = state.selected.has(species.id), row = element("tr", null, selected ? "" : "excluded-row");
      const name = element("td"); append(name, element("strong", species.name || species.id), element("small", species.formula || "Formule non fournie"));
      const identity = element("td"); append(identity, element("span", species.identity_status === "confirmed" ? "Identifiée" : "Non résolue", `tag ${species.identity_status === "confirmed" ? "tag-confirmed" : "tag-unknown"}`), element("p", "Structure 2D / 3D non affichée", "chart-note"));
      const hazard = element("td"); hazard.append(element("span", species.hazard?.status === "documented" ? "Données documentées" : "Non documenté", `tag ${species.hazard?.status === "documented" ? "" : "tag-unknown"}`)); hazard.append(element("p", species.hazard?.summary || "Aucune conclusion sur l’innocuité ne peut être tirée.", "chart-note"));
      append(row, name, identity, hazard, append(element("td"), element("span", species.role === "parent" ? "Molécule mère" : selected ? "Inclus" : "Exclu", "tag"))); body.append(row);
    }); table.append(body); wrap.append(table); panel.append(wrap);
    panel.append(warningBox("Données de danger et risque", ["L’absence de données ne signifie pas l’absence de danger. L’identité de la substance, l’effet étudié et la source doivent être vérifiés.", "Une simulation et une sélection de produits ne permettent pas, seules, de conclure à l’innocuité du mélange ou à sa conformité réglementaire."]));
  }
  function renderReactions() {
    const panel = $("panel-reactions"); viewIntro(panel, "Réseau des transformations fournies", "Chaque flèche correspond à un événement déclaré dans le jeu de données. Le graphe conserve les espèces non sélectionnées en gris pour montrer le contexte ; il ne complète pas les mécanismes manquants.");
    if (!state.data.reactions.length) { panel.append(element("p", "Aucun événement réactionnel fourni. Un mécanisme ne peut pas être déduit des seules courbes.", "chart-note")); return; }
    const species = state.data.species, known = new Set(species.map((s) => s.id));
    const edges = state.data.reactions.flatMap((reaction) => ids(reaction.from).flatMap((from) => ids(reaction.to).map((to) => ({ from, to, reaction })))).filter((edge) => known.has(edge.from) && known.has(edge.to));
    if (!edges.length) { panel.append(element("p", "Les réactions ne peuvent pas être reliées aux identifiants des espèces fournies.", "chart-note")); return; }
    const rank = new Map(species.map((s) => [s.id, s.role === "parent" ? 0 : 1]));
    const parentIds = species.filter((s) => s.role === "parent").map((s) => s.id); const visited = new Set(parentIds), queue = [...parentIds];
    while (queue.length) { const from = queue.shift(); edges.filter((e) => e.from === from).forEach((edge) => { if (!visited.has(edge.to)) { rank.set(edge.to, Math.min(3, rank.get(from) + 1)); visited.add(edge.to); queue.push(edge.to); } }); }
    const groups = new Map(); species.forEach((s) => { const key = rank.get(s.id); if (!groups.has(key)) groups.set(key, []); groups.get(key).push(s); });
    const maximumRank = Math.max(1, ...rank.values()), maximumRows = Math.max(...Array.from(groups.values()).map((group) => group.length));
    const W = 880, H = Math.max(320, maximumRows * 95 + 40), positions = new Map();
    groups.forEach((group, layer) => group.forEach((s, index) => positions.set(s.id, { x: 90 + layer / maximumRank * (W - 180), y: (index + 1) * H / (group.length + 1) })));
    const svg = chartBase(panel, W, H, "Graphe des réactions déclarées dans les données"); const defs = svgNode("defs"); const marker = svgNode("marker", { id: "reaction-arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }); marker.append(svgNode("path", { d: "M 0 0 L 10 5 L 0 10 z", fill: "#afc4c6" })); defs.append(marker); svg.append(defs);
    edges.forEach(({ from, to, reaction }) => { const a = positions.get(from), b = positions.get(to); const selected = state.selected.has(from) && state.selected.has(to); const direction = b.x >= a.x ? 1 : -1; const startX = a.x + 70 * direction, endX = b.x - 75 * direction; const curve = svgNode("path", { d: `M${startX},${a.y} C${(startX + endX) / 2},${a.y} ${(startX + endX) / 2},${b.y} ${endX},${b.y}`, fill: "none", stroke: selected ? "#75b7aa" : "#d8e1e3", "stroke-width": 1.8, "marker-end": "url(#reaction-arrow)" }); curve.append(svgNode("title", {}, `${speciesName(from)} → ${speciesName(to)} : ${reaction.label || "Transformation"}. ${reaction.evidence || "Preuve non précisée"}`)); svg.append(curve); });
    species.forEach((s) => { const p = positions.get(s.id), selected = state.selected.has(s.id), parent = s.role === "parent"; const group = svgNode("g", { opacity: selected ? 1 : .45 }); group.append(svgNode("rect", { x: p.x - 71, y: p.y - 27, width: 142, height: 54, rx: 9, fill: parent ? "#e6f4ee" : "#fbfcfc", stroke: parent ? "#82bfae" : "#d9e5e6" })); const name = String(s.name || s.id); group.append(svgNode("text", { x: p.x, y: p.y - 3, "text-anchor": "middle", "font-size": 10, fill: "#254d56", "font-weight": 600 }, name.length > 22 ? `${name.slice(0, 20)}…` : name)); group.append(svgNode("text", { x: p.x, y: p.y + 14, "text-anchor": "middle", "font-size": 9, fill: "#7d939a" }, s.formula || "Formule absente")); group.append(svgNode("title", {}, `${s.name || s.id} — ${s.formula || "formule absente"}${selected ? " — inclus" : " — exclu des détails du rapport"}`)); svg.append(group); });
    const list = element("div"); state.data.reactions.forEach((reaction) => { const card = element("div", null, "detail-card"); const evidence = reaction.evidence === "synthetic" ? "Lien synthétique de démonstration ; aucune réaction observée revendiquée." : reaction.evidence === "observed" ? "Événement déclaré comme observé dans le jeu importé ; traçabilité à vérifier dans la source." : reaction.evidence || "Preuve non précisée dans les données."; append(card, element("h3", reaction.label || "Transformation déclarée"), element("p", `${ids(reaction.from).map(speciesName).join(" + ")} → ${ids(reaction.to).map(speciesName).join(" + ")}`), element("p", evidence)); list.append(card); }); panel.append(list);
  }
  function renderMass() {
    const panel = $("panel-mass"); viewIntro(panel, "Distribution des masses neutres", "Masses en daltons et abondances telles que fournies. Ce graphique n’est pas un spectre expérimental m/z : charges, adduits et rendement d’ionisation ne sont pas inférés.");
    const points = state.data.mass_distribution.filter((p) => isFiniteNumber(p.mass_da) && isFiniteNumber(p.abundance) && (!p.species_ids?.length || p.species_ids.some((id) => state.selected.has(id)))).slice().sort((a, b) => a.mass_da - b.mass_da);
    if (!points.length) { panel.append(element("p", "Aucune distribution de masses disponible pour la sélection active.", "chart-note")); return; }
    const W = 800, H = 300, L = 52, R = 22, T = 28, B = 48, xMax = Math.max(1, ...points.map((p) => p.mass_da)) * 1.08, yMax = Math.max(1, ...points.map((p) => p.abundance));
    const x = (v) => L + v / xMax * (W - L - R), y = (v) => H - B - v / yMax * (H - B - T);
    const svg = chartBase(panel, W, H, "Distribution simulée des masses neutres en daltons");
    for (let i = 0; i <= 4; i++) { const value = yMax * i / 4; svg.append(svgNode("line", { x1: L, y1: y(value), x2: W - R, y2: y(value), stroke: "#e9eff0" }), svgNode("text", { x: L - 10, y: y(value) + 3, "text-anchor": "end", fill: "#7b8f97", "font-size": 10 }, formatNumber(value))); const mass = xMax * i / 4; svg.append(svgNode("text", { x: x(mass), y: H - B + 21, "text-anchor": "middle", fill: "#7b8f97", "font-size": 10 }, formatNumber(mass))); }
    points.forEach((point) => { const line = svgNode("line", { x1: x(point.mass_da), y1: y(0), x2: x(point.mass_da), y2: y(point.abundance), stroke: "#168d80", "stroke-width": 4, "stroke-linecap": "round" }); line.append(svgNode("title", {}, `${formatNumber(point.mass_da)} Da · abondance ${formatNumber(point.abundance)} · ${(point.species_ids || []).map(speciesName).join(", ")}`)); svg.append(line); });
    svg.append(svgNode("text", { x: L, y: 13, fill: "#738a94", "font-size": 10 }, "Abondance (valeur fournie)"), svgNode("text", { x: W / 2, y: H - 6, "text-anchor": "middle", fill: "#738a94", "font-size": 10 }, "Masse neutre (Da)"));
    panel.append(element("p", "La sélection filtre les espèces affichées, sans renormaliser les abondances. Un pic dominant ne donne pas, à lui seul, un taux de minéralisation.", "chart-note"));
  }
  function activateTab(name) { document.querySelectorAll(".tab").forEach((tab) => { const active = tab.dataset.tab === name; tab.classList.toggle("active", active); tab.setAttribute("aria-selected", String(active)); tab.tabIndex = active ? 0 : -1; }); document.querySelectorAll(".tab-panel").forEach((panel) => { panel.hidden = panel.id !== `panel-${name}`; }); }
  function download(blob, filename) { const url = URL.createObjectURL(blob), a = element("a"); a.href = url; a.download = filename; document.body.append(a); a.click(); a.remove(); window.setTimeout(() => URL.revokeObjectURL(url), 30000); }
  function safeFilename(value) { return String(value || "rapport").normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[^a-zA-Z0-9_-]+/g, "_").slice(0, 90) || "rapport"; }

  $("preview-button").addEventListener("click", generatePreview);
  $("example-select").addEventListener("change", (event) => { if (event.target.value !== "__imported__") loadExample(event.target.value); });
  document.querySelectorAll("input[name=profile]").forEach((input) => input.addEventListener("change", () => {
    if (!state.data) return;
    state.sections = new Set(presetSections(state.data)); renderControls(); invalidate();
    announce(`Profil ${PROFILES[input.value]} : ${state.sections.size} sections présélectionnées. Votre choix de produits est conservé.`);
  }));
  $("report-title").addEventListener("input", invalidate); $("use-llm").addEventListener("change", invalidate);
  $("select-all-species").addEventListener("click", () => { state.data.species.forEach((s) => state.selected.add(s.id)); renderControls(); invalidate(); });
  $("clear-species").addEventListener("click", () => { state.selected = new Set(state.data.species.filter((s) => s.role === "parent").map((s) => s.id)); renderControls(); invalidate(); });
  document.querySelectorAll(".tab").forEach((tab) => { tab.addEventListener("click", () => activateTab(tab.dataset.tab)); tab.addEventListener("keydown", (event) => { const tabs = Array.from(document.querySelectorAll(".tab")); if (["ArrowRight", "ArrowLeft", "Home", "End"].includes(event.key)) { event.preventDefault(); const index = tabs.indexOf(tab); const next = event.key === "Home" ? tabs[0] : event.key === "End" ? tabs[tabs.length - 1] : tabs[(index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length]; activateTab(next.dataset.tab); next.focus(); } }); });
  $("import-button").addEventListener("click", () => $("import-file").click());
  $("import-file").addEventListener("change", async (event) => {
    const file = event.target.files?.[0]; if (!file) return; clearError(); busy(true, "Validation du fichier et préparation du pré-rapport…");
    try {
      if (file.size > 1_900_000) throw new Error("Le fichier dépasse la limite d’environ 1,9 Mo du prototype.");
      const data = normalizeDataset(JSON.parse(await file.text()));
      const importOptions = { profile: document.querySelector("input[name=profile]:checked").value, selected_species: data.species.map((species) => species.id), sections: presetSections(data), title: String(data.title || `Rapport — ${data.molecule.name || "Simulation"}`).trim(), use_llm: Boolean(state.config.llm_configured && $("use-llm").checked) };
      const response = await api("/api/preview", { data, options: importOptions });
      const report = await response.json();
      installDataset(data, true); state.report = report; renderReport(report); activateTab("report");
      announce("Fichier validé et pré-rapport prêt. Vérifiez le contenu avant l’export PDF.");
    }
    catch (error) { showError(error instanceof SyntaxError ? new Error("Le fichier ne contient pas un JSON valide.") : error); }
    finally { event.target.value = ""; busy(false); }
  });
  $("export-data").addEventListener("click", () => { if (state.data) download(new Blob([JSON.stringify(state.data, null, 2)], { type: "application/json;charset=utf-8" }), `${safeFilename(state.data.id)}.json`); });
  $("pdf-button").addEventListener("click", async () => {
    if (!state.report?.preview_token || state.busy) return; clearError(); const token = state.report.preview_token;
    busy(true, "Création du PDF à partir du pré-rapport affiché…");
    try { const response = await api("/api/pdf", { data: state.data, options: options(), preview_token: token }); download(await response.blob(), `${safeFilename(state.report.title)}.pdf`); announce("PDF téléchargé. Il reprend le pré-rapport validé à l’écran."); }
    catch (error) { showError(error); announce(""); }
    finally { busy(false); }
  });
  async function initialize() {
    busy(true, "Initialisation du studio…");
    try {
      const results = await Promise.allSettled([api("/api/examples").then((r) => r.json()), api("/api/config").then((r) => r.json())]);
      if (results[0].status !== "fulfilled") throw results[0].reason;
      state.examples = results[0].value.examples || []; state.config = results[1].status === "fulfilled" ? results[1].value : { llm_configured: false };
      $("use-llm").disabled = !state.config.llm_configured;
      $("ai-config-hint").textContent = state.config.llm_configured ? `Assistance disponible${state.config.model ? ` (${state.config.model})` : ""}. L’IA organise des faits déjà calculés, sans ajouter de résultats.` : "Sans API configurée : rapports adaptés par gabarits. L’IA peut être activée côté serveur.";
      $("example-select").replaceChildren(); state.examples.forEach((example) => { const option = element("option", example.title || example.id); option.value = example.id; $("example-select").append(option); });
      if (!state.examples.length) { const option = element("option", "Importez un jeu de données JSON"); $("example-select").append(option); announce("Aucun exemple disponible. Importez vos données JSON pour commencer."); }
    } catch (error) { showError(error); $("dataset-meta").textContent = "Serveur indisponible ou données manquantes"; announce(""); }
    finally { busy(false); }
    if (state.examples.length) await loadExample(state.examples[0].id);
  }
  initialize();
})();
