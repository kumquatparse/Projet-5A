"use strict";
const $ = id => document.getElementById(id);
const canvasF = $("filtre-canvas"), canvasR = $("resultat-canvas");
const couleurs = ["#ffd166", "#40e0a0", "#ff7d98", "#70b2ff", "#d2a1ff"];
let infos, vue, imageF, imageR, occupe = false, chargement = 0;
let zoom = 1, pan = {x:0,y:0}, selection = [], memoire = new Map(), dernierClic;
let glisser = null;

function statut(texte, erreur=false) {
  $("message").textContent = texte;
  $("statut").classList.toggle("erreur", erreur);
  $("statut").classList.toggle("occupe", occupe && !erreur);
}
function boutons() {
  for (const id of ["charger","filtre","coupe","precedente","suivante"]) $(id).disabled = occupe || (id === "filtre" && infos?.image_filtree_importee);
  for (const id of ["annuler","effacer","exporter"]) $(id).disabled = occupe || !selection.length;
  $("recalculer").disabled = occupe || !dernierClic;
}
function busy(b, texte) { occupe = b; boutons(); if (texte) statut(texte); else $("statut").classList.toggle("occupe", b); }
async function api(url, data) {
  const r = await fetch(url, data ? {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)} : {});
  const d = await r.json(); if (!r.ok) throw Error(d.erreur || "Le calcul n’a pas abouti."); return d;
}
function decoder(src) {return new Promise((res,rej)=>{const im=new Image();im.onload=()=>res(im);im.onerror=()=>rej(Error("Image illisible."));im.src=src;});}
function cle() {return vue ? `${vue.numero}/${vue.filtre}` : "";}
function sauverMemoire() {if(vue) memoire.set(cle(), {selection:[...selection], dernierClic});}
function refaireListe() {
  $("nombre").textContent = selection.length;
  $("liste").replaceChildren();
  if(!selection.length){const p=document.createElement("p");p.className="aide";p.textContent="Les couches sélectionnées apparaîtront ici.";$("liste").append(p);}
  selection.forEach((t,i)=>{
    const div=document.createElement("div"); div.className="trace";
    const strong=document.createElement("strong"), point=document.createElement("span");point.className="point";point.style.background=couleurs[i%couleurs.length];
    strong.append(point,document.createTextNode(`Couche ${i+1} · ${t.longueur_px.toLocaleString("fr-FR")} px`));
    const petit=document.createElement("small");petit.textContent=`${t.ferme ? "Boucle fermée" : t.arrets.join(" / ")}${t.points_predits ? ` · ${t.points_predits} points prédits` : ""}`;
    div.append(strong,petit);$("liste").append(div);
  });
  boutons(); sauverMemoire(); dessiner();
  $("telecharger").hidden=true;
}
async function charger() {
  if(occupe) return;
  sauverMemoire(); const jeton=++chargement;
  busy(true,"Calcul de l’image filtrée…");
  try{
    const numero=Number($("coupe").value), filtre=$("filtre").value;
    const v=await api(`/api/coupe?numero=${numero}&filtre=${encodeURIComponent(filtre)}`);
    const images=await Promise.all([decoder(v.filtre_png),decoder(v.original_png)]);
    if(jeton!==chargement)return;
    vue=v;[imageF,imageR]=images;
    for(const c of [canvasF,canvasR]){c.width=v.largeur;c.height=v.hauteur;}
    zoom=1;pan={x:0,y:0};
    const ancien=memoire.get(cle());selection=ancien?.selection||[];dernierClic=ancien?.dernierClic;
    $("etiquette-coupe").textContent=`${infos.numerotation_FIJI_volume ? "Coupe" : "Image"} ${numero}`;
    $("nom-filtre").textContent=v.filtre==="frangi"?"Frangi · Gauss · échelles 2 et 5":v.filtre==="sato"?"Sato · multi-échelle":"Carte filtrée importée";
    document.querySelectorAll("h2")[1].textContent=v.fond_est_original?"Segmentation sur l’original":"Segmentation sur la carte filtrée";
    statut("Image prête. Clique sur une bande claire dans le panneau de gauche.");
    refaireListe();
  }catch(e){statut(e.message,true);}finally{busy(false);}
}
function dessiner(){
  for(const [c,image] of [[canvasF,imageF],[canvasR,imageR]]){
    const ctx=c.getContext("2d");ctx.resetTransform();ctx.clearRect(0,0,c.width,c.height);if(!image)continue;
    ctx.fillStyle="#18232c";ctx.fillRect(0,0,c.width,c.height);ctx.setTransform(zoom,0,0,zoom,pan.x,pan.y);ctx.imageSmoothingEnabled=zoom<2;ctx.drawImage(image,0,0);
    for(let i=0;i<selection.length;i++){
      const t=selection[i], couleur=couleurs[i%couleurs.length];
      if(c===canvasR && $("voir-masque").checked && t.imageMasque)ctx.drawImage(t.imageMasque,0,0);
      ctx.lineWidth=1.8/Math.sqrt(zoom);ctx.lineCap="round";
      for(let j=1;j<t.points.length;j++){
        const vrai=t.observes[j]&&t.observes[j-1];ctx.strokeStyle=vrai?couleur:"#ff954b";ctx.setLineDash(vrai?[]:[3/zoom,3/zoom]);ctx.beginPath();ctx.moveTo(...t.points[j-1]);ctx.lineTo(...t.points[j]);ctx.stroke();
      }
      ctx.setLineDash([]);ctx.fillStyle=couleur;ctx.strokeStyle="#153044";ctx.lineWidth=1/zoom;
      ctx.beginPath();ctx.arc(t.germe[0],t.germe[1],4/Math.sqrt(zoom),0,2*Math.PI);ctx.fill();ctx.stroke();
      ctx.font=`${12/Math.sqrt(zoom)}px Segoe UI`;ctx.fillText(String(i+1),t.germe[0]+7/zoom,t.germe[1]-7/zoom);
    }
    ctx.resetTransform();
  }
}
function position(c,e){const r=c.getBoundingClientRect();return {x:(e.clientX-r.left)*c.width/r.width,y:(e.clientY-r.top)*c.height/r.height};}
function dansImage(c,e){const p=position(c,e);return [(p.x-pan.x)/zoom,(p.y-pan.y)/zoom];}
async function segmenter(point,remplacer=false){
  if(occupe||!vue)return;
  if(point[0]<0||point[1]<0||point[0]>=vue.largeur||point[1]>=vue.hauteur)return;
  busy(true,"Suivi de la couche dans les deux sens…");
  try{
    const autres = selection.slice(0,remplacer ? -1 : undefined).map(t=>t.id);
    const t=await api("/api/segmenter",{numero:vue.numero,filtre:vue.filtre,point,
      obstacles:autres,
      reglages:{seuil_relatif:Number($("seuil").value)/100,rupture_max:Number($("rupture").value),largeur_max:Number($("largeur").value)}});
    t.imageMasque=await decoder(t.masque_png);
    if(remplacer && selection.length)selection.pop();
    selection.push(t);dernierClic=point;refaireListe();
    const arretCouche=t.arrets.includes("arrêt avant une autre couche");
    statut(`Couche ${selection.length} suivie sur ${t.longueur_px.toLocaleString("fr-FR")} px. ${arretCouche ? "Arrêt à 4 px d'une autre ligne." : "Les lignes sélectionnées restent séparées. Ajoute un clic pour suivre une autre couche."}`);
  }catch(e){statut(e.message,true);}finally{busy(false);}
}
for(const c of [canvasF,canvasR]){
  c.addEventListener("wheel",e=>{if(!vue)return;e.preventDefault();const p=position(c,e),z=Math.min(8,Math.max(1,zoom*(e.deltaY<0?1.18:1/1.18)));pan={x:p.x-(p.x-pan.x)*z/zoom,y:p.y-(p.y-pan.y)*z/zoom};zoom=z;if(zoom===1)pan={x:0,y:0};dessiner();},{passive:false});
  c.addEventListener("contextmenu",e=>e.preventDefault());
  c.addEventListener("pointerdown",e=>{if(!vue)return;glisser={c,x:e.clientX,y:e.clientY,pan:{...pan},panning:e.shiftKey||e.button===2,deplace:false};c.setPointerCapture(e.pointerId);});
  c.addEventListener("pointermove",e=>{
    const p=dansImage(c,e);$("coordonnees").textContent=`X ${Math.round(p[0])} · Y ${Math.round(p[1])}`;
    if(!glisser||glisser.c!==c)return;
    if(Math.hypot(e.clientX-glisser.x,e.clientY-glisser.y)>4)glisser.deplace=true;
    if(glisser.panning){const r=c.getBoundingClientRect();pan={x:glisser.pan.x+(e.clientX-glisser.x)*c.width/r.width,y:glisser.pan.y+(e.clientY-glisser.y)*c.height/r.height};dessiner();}
  });
  c.addEventListener("pointerup",e=>{const g=glisser;glisser=null;if(g&&g.c===c&&!g.panning&&!g.deplace&&c===canvasF)segmenter(dansImage(c,e));});
}
$("seuil").addEventListener("input",()=>$("seuil-val").textContent=`${$("seuil").value} %`);
$("charger").addEventListener("click",charger);$("filtre").addEventListener("change",charger);
$("coupe").addEventListener("keydown",e=>{if(e.key==="Enter")charger();});
$("precedente").addEventListener("click",()=>{if(Number($("coupe").value)>1){$("coupe").value=Number($("coupe").value)-1;charger();}});
$("suivante").addEventListener("click",()=>{if(Number($("coupe").value)<infos.nombre_coupes){$("coupe").value=Number($("coupe").value)+1;charger();}});
$("voir-masque").addEventListener("change",dessiner);
$("reset-zoom").addEventListener("click",()=>{zoom=1;pan={x:0,y:0};dessiner();});
$("annuler").addEventListener("click",()=>{selection.pop();dernierClic=selection.length?selection.at(-1).clic:undefined;refaireListe();statut("Dernier tracé retiré de la sélection.");});
$("effacer").addEventListener("click",()=>{selection=[];dernierClic=undefined;refaireListe();statut("Sélection effacée. Clique sur une bande pour recommencer.");});
$("recalculer").addEventListener("click",()=>segmenter(dernierClic,true));
$("exporter").addEventListener("click",async()=>{
  busy(true,"Enregistrement des masques et contours…");try{const d=await api("/api/exporter",{ids:selection.map(t=>t.id)});
    $("telecharger").href=d.telechargement;$("telecharger").hidden=false;
    $("export-info").textContent=d.dossier;
    statut(`${d.nombre_traces} tracé(s) enregistré(s).${d.pixels_chevauchement?" Des bandes se chevauchent ; ces pixels sont signalés dans les labels.":" Le ZIP peut être téléchargé."}`);
  }catch(e){statut(e.message,true);}finally{busy(false);}
});
api("/api/info").then(d=>{infos=d;$("source").textContent=d.source;$("coupe").value=d.coupe_initiale;$("coupe").max=d.nombre_coupes;$("plage").textContent=`${d.nombre_coupes.toLocaleString("fr-FR")} coupe(s) · ${d.largeur} × ${d.hauteur} pixels`;
  if(!d.numerotation_FIJI_volume)$("label-coupe").textContent="Image / page du fichier";
  if(d.image_filtree_importee){$("filtre").replaceChildren(new Option("Carte filtrée importée","importe"));$("filtre").disabled=true;}charger();
}).catch(e=>statut(e.message,true));
