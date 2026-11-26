"""Construit une surface ordonnée et déroule la texture de la tablette depuis le RAW."""
from __future__ import annotations

import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import tifffile

from comparer_pretraitements import planche, superposer
from detection_tablette import normaliser
from echantillonnage_deroule import echantillonner_deroule, extraire_faces_adaptatives, noter_deroule
from profil_spirale import controle_geometrie
from suivi_surface_rouleau import (LectureTranches, MIO, REGLAGES, ecart_non_local, profil_csv,
                                    noter_geometrie, propager, ressources, segments_croises,
                                    valider_geometrie, verifier_ressources)


RAW = Path("0030_9-0569/0030_9-0569.raw")
PROFIL = Path("resultats_andrew_1800/optimisation_chemin_global/asymetrique/profil.csv")
SORTIE = Path("resultats_andrew_1800/deroulement")


def ecrire(dossier, nom, octets):
    verifier_ressources(dossier, ecriture=octets)
    dossier.mkdir(parents=True, exist_ok=True)
    return dossier/nom


def png(dossier, nom, image):
    flux = BytesIO()
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image.save(flux, format="PNG", compress_level=4)
    ecrire(dossier, nom, flux.getbuffer().nbytes).write_bytes(flux.getbuffer())


def json_sortie(dossier, nom, donnees):
    texte = json.dumps(donnees, indent=2, ensure_ascii=False, allow_nan=False).encode()
    ecrire(dossier, nom, len(texte)).write_bytes(texte)


def synthese(suivi, ancre, z):
    j = [x for x in suivi["journal"] if suivi["support"][int(x["fiji"])-1-int(z[0])]]
    choisies = z[suivi["support"]]
    distances = np.linalg.norm(suivi["profils"][suivi["support"]]-ancre, axis=-1)
    return {
        "coupes_acceptees": int(len(choisies)),
        "coupes_fiji_min_max": [int(choisies[0])+1, int(choisies[-1])+1],
        "support_moyen_pct": 100*float(suivi["validite"].mean()),
        "moyenne_par_coupe_correlation_mediane": float(np.mean([x["correlation_mediane"] for x in j])) if j else None,
        "min_separation_estimee_px": min((x["distance_non_locale_echantillonnee_px"] for x in j), default=None),
        "deplacement_guide_p95_px": float(np.percentile(distances, 95)),
        "saturation_max_pct": max((x["saturation_pct"] for x in j), default=None),
        "mediane_p95_deplacement_entre_cles_px": float(np.median([x["deplacement_p95_px"] for x in j])) if j else None,
    }


def banc(volume, ancre, s, z, index_ancre, args):
    sorties = []
    for nom in args.banc_methodes or REGLAGES:
        reglage = REGLAGES[nom]
        debut = perf_counter()
        suivi = propager(volume, ancre, s, index_ancre, int(z[0]), int(z[-1]), args.pas_z, reglage, args.sortie)
        ligne = {"methode": nom, **synthese(suivi, ancre, z), "temps_s": perf_counter()-debut}
        if args.aller_retour and nom != "fixe":
            ligne["fermeture"] = []
            for borne in (int(z[0]), int(z[-1])):
                if borne == index_ancre or not suivi["support"][borne-int(z[0])]:
                    continue
                retour = propager(volume, suivi["profils"][borne-int(z[0])], s, borne,
                                  min(borne,index_ancre), max(borne,index_ancre),
                                  args.pas_z, reglage, args.sortie)
                cible = index_ancre-min(borne,index_ancre)
                if retour["support"][cible]:
                    erreur = np.linalg.norm(retour["profils"][cible]-ancre,axis=1)
                    ligne["fermeture"].append({"origine_fiji":borne+1,
                                               "p50_p95_px":np.percentile(erreur,(50,95)).tolist()})
                del retour
        sorties.append(ligne)
        print(ligne, flush=True)
        del suivi
    json_sortie(args.sortie, "comparaison_suivis.json", {"fiji": [int(z[0])+1, int(z[-1])+1],
                "pas_z": args.pas_z, "resultats": sorties})


def preparer_lecture(profils, s, pas):
    cible = np.linspace(0, s[-1], int(np.ceil(s[-1]/pas))+1, dtype=np.float32)
    if len(cible) == len(s):
        return profils, s
    sortie = np.empty((len(profils), len(cible), 2), np.float32)
    for i, profil in enumerate(profils):
        for axe in (0, 1):
            sortie[i,:,axe] = np.interp(cible, s, profil[:, axe])
    return sortie, cible


def lisser_surface(suivi, ancre, s, i_ancre, sigma):
    """Lisse les déplacements de l'ancre, avec retour au profil sûr si besoin."""
    profils = suivi["profils"]
    poids = suivi["support"][:,None]*(.25+.75*suivi["validite"].astype(np.float32))
    support = ndi.gaussian_filter(poids,sigma,mode="nearest")
    candidate = np.empty_like(profils)
    for axe in (0,1):
        decalages = poids*(profils[...,axe]-ancre[:,axe])
        candidate[...,axe] = ancre[:,axe]+ndi.gaussian_filter(decalages,sigma,mode="nearest")/np.maximum(support,.01)
    marge = np.minimum(1.,np.abs(np.arange(len(profils))-i_ancre)/max(1.,2*sigma[0]))
    jours = 0
    for i in np.flatnonzero(suivi["support"]):
        if i == i_ancre:
            continue
        relache = (candidate[i]-profils[i])*marge[i]
        for poids in (1.,.5):
            p = profils[i]+relache*poids
            if valider_geometrie(noter_geometrie(p,profils[i],s)):
                profils[i] = p
                jours += 1
                break
    return {"sigma_z_et_s_echantillons":sigma,"coupes_lissees":jours}


def masquer_offsets(echantillons, profils, s, dossier):
    portee = float(2*np.max(np.abs(echantillons["offsets_px"]))+2.5)
    precedent = None
    for i, profil in enumerate(profils):
        if i%32 == 0:
            verifier_ressources(dossier)
        if not echantillons["validite"][:,i].any():
            continue
        if precedent is None or not np.array_equal(profil,precedent):
            marge = (ecart_non_local(profil, s, portee)-2.5)/2
            interdits = np.abs(echantillons["offsets_px"][:,None]) > marge[None,:]
            precedent = profil
        echantillons["validite"][:,i] &= ~interdits
        echantillons["plans"][:,i][interdits] = np.nan


def unite(plan, valide, local=False):
    if not valide.any():
        return np.zeros(plan.shape, np.uint8)
    if local:
        poids = ndi.gaussian_filter(valide.astype(np.float32), (6,4))
        fond = ndi.gaussian_filter(np.where(valide,plan,0), (6,4))/np.maximum(poids, .05)
        detail = plan-fond
        contraste = max(float(np.percentile(np.abs(detail[valide]), 98.5)), 5)
        x = .5+.47*np.clip(detail/contraste,-1,1)
    else:
        bas, haut = np.percentile(plan[valide], (1,99))
        x = np.clip((plan-bas)/max(haut-bas,1),0,1)
    return np.rint(np.where(valide,x,0)*255).astype(np.uint8)


def sauver_plan(dossier, nom, plan, valide, *, apercu=True):
    destination = ecrire(dossier, nom+"_uint16.tif", 2*plan.size+MIO)
    entier = np.rint(np.clip(np.where(valide,plan,0),0,65535)).astype(np.uint16)
    tifffile.imwrite(destination, entier, compression="zlib", photometric="minisblack", maxworkers=1)
    del entier
    if apercu:
        png(dossier, nom+"_contraste.png", unite(plan, valide, local=True))
        png(dossier, nom+"_validite.png", np.uint8(valide)*255)


def maillage(dossier, profils, s, z, suivies, image):
    """Maillage OBJ léger avec indice s stable et UV sur l’image déroulée."""
    zz = np.unique(np.r_[np.arange(0,len(z),6),len(z)-1])
    zz = zz[suivies[zz]]
    if len(zz) < 2:
        return {"exporte":False,"raison":"Nombre insuffisant de rangées pour relier un maillage."}
    for pas in (6,3,1):
        ss = np.unique(np.r_[np.arange(0,len(s),pas),len(s)-1])
        if not any(len(segments_croises(profils[i,ss])) for i in zz):
            break
    else:
        return {"exporte":False,"raison":"Croisements sur les profils du maillage décimé."}
    largeur = len(ss)
    estime = 160*len(zz)*largeur
    with ecrire(dossier,"rouleau.obj",estime).open("w",encoding="ascii",newline="\n") as f:
        f.write("mtllib rouleau.mtl\n")
        for i in zz:
            f.writelines(f"v {x:.3f} {y:.3f} {z[i]:d}\n" for x,y in profils[i,ss])
        for i in zz:
            f.writelines(f"vt {s[j]/s[-1]:.7f} {1-i/max(len(z)-1,1):.7f}\n" for j in ss)
        f.write("usemtl texture\n")
        for i in range(len(zz)-1):
            if not suivies[zz[i]:zz[i+1]+1].all():
                continue
            for j in range(largeur-1):
                a = i*largeur+j+1
                coins = (a,a+1,a+largeur+1,a+largeur)
                f.write("f "+" ".join(f"{p}/{p}" for p in coins)+"\n")
    ecrire(dossier,"rouleau.mtl",1024).write_text(f"newmtl texture\nKd 0.8 0.8 0.8\nmap_Kd {image}\n",encoding="ascii")
    return {"exporte":True,"pas_s_indices":pas,"lignes_z":len(zz),"colonnes_s":largeur}


def export_csv(dossier, jour):
    if not jour:
        return
    with ecrire(dossier,"suivi_par_coupe_cle.csv",4096+256*len(jour)).open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(jour[0]))
        writer.writeheader()
        writer.writerows(sorted(jour,key=lambda x:x["fiji"]))


def extraire(volume, ancre, s, z, index_ancre, args):
    suivi = propager(volume, ancre, s, index_ancre, int(z[0]),int(z[-1]),args.pas_z,REGLAGES[args.methode],args.sortie)
    rapport = synthese(suivi,ancre,z)
    if args.lissage_surface:
        rapport["lissage_surface"] = lisser_surface(suivi,ancre,s,index_ancre-int(z[0]),args.lissage_surface)
    export_csv(args.sortie, suivi["journal"])
    controles = suivi["ressources"]
    correpondances = suivi["profils"]
    budget = len(z)*(int(np.ceil(s[-1]/args.pas_lecture))+1)*(8+5*len(args.offsets)+16)
    if budget > 350*MIO:
        raise MemoryError("Budget de déroulement dépassé. Accroître --pas-lecture ou réduire les décalages.")
    controles.append(verifier_ressources(args.sortie, futur_ram=budget+32*MIO))
    profils, table_s = preparer_lecture(correpondances,s,args.pas_lecture)
    echantillons = echantillonner_deroule(volume,profils,z,offsets=args.offsets,valides=suivi["support"],
                                          normale_3d=args.normale_3d,budget_mio=260)
    masquer_offsets(echantillons,profils,table_s,args.sortie)
    scores = noter_deroule(echantillons)
    rapports_faces = []
    sauvegardes = []
    indice_zero = args.offsets.index(0.)
    sauver_plan(args.sortie,"deroule_centre",echantillons["plans"][indice_zero],echantillons["validite"][indice_zero])
    for signe in ("negatif","positif"):
        index = scores["meilleur_"+signe]
        if index is not None:
            nom = "face_"+signe
            sauver_plan(args.sortie,nom,echantillons["plans"][index],echantillons["validite"][index])
            sauvegardes.append(nom)
    if args.faces_adaptatives:
        controles.append(verifier_ressources(args.sortie, futur_ram=64*len(z)*len(table_s)))
        adapt = extraire_faces_adaptatives(echantillons,confiance_min=.10,budget_mio=256)
        for k,cote in enumerate(("negative","positive")):
            bon = adapt["validite"][k]
            sauver_plan(args.sortie,"interface_"+cote,adapt["plans"][k],bon)
            rapports_faces.append({"cote":cote,"couverture_pct":100*float(bon.mean()),
                                   "decalage_median_px":float(np.median(adapt["offsets_adaptatifs_px"][k,bon])) if bon.any() else None})
        del adapt
    if args.pile:
        chemin = ecrire(args.sortie,"decalages_uint16.tif",2*echantillons["plans"].size+MIO)
        with tifffile.TiffWriter(chemin) as tiff:
            for d,plan,valid in zip(args.offsets,echantillons["plans"],echantillons["validite"]):
                entier = np.rint(np.clip(np.where(valid,plan,0),0,65535)).astype(np.uint16)
                tiff.write(entier,compression="zlib",photometric="minisblack",description=f"offset_normal_px={d}",maxworkers=1)
    del echantillons
    png(args.sortie,"confiance_suivi.png",np.uint8(suivi["validite"])*255)
    choix = np.flatnonzero(suivi["support"])
    indices = np.unique(choix[np.linspace(0,len(choix)-1,min(9,len(choix)),dtype=int)])
    panneaux, controles_geom = [], []
    for i in indices:
        trace = correpondances[i]
        geo = controle_geometrie(trace)
        controles_geom.append({"fiji":int(z[i])+1,**geo})
        im = superposer(normaliser(volume.coupe(int(z[i]))),[{"id":1,"points_xy":trace,"germe_xy":trace[0]}])
        panneaux.append((im,f"Fiji {z[i]+1}",f"Support {suivi['validite'][i].mean():.0%} · croisements {geo['intersections']}"))
    png(args.sortie,"controle_coupes.png",planche(None,"Profil suivi dans le volume",panneaux))
    mesh = {"exporte":False,"raison":"Croisements dans les coupes de contrôle."}
    if not any(m["intersections"] for m in controles_geom):
        mesh = maillage(args.sortie,correpondances,s,z,suivi["support"],"deroule_centre_contraste.png")
    np.savez_compressed(ecrire(args.sortie,"surface_xy_z.npz",profils.nbytes+4*suivi["validite"].nbytes+MIO),
                        profils_xy=profils,z_raw=z,s_px=table_s,cles_supportees=suivi["support"],
                        confiance=suivi["validite"],s_confiance_px=s)
    controles.append(ressources(args.sortie))
    resultat = {"methode":args.methode,"fiji_ancre":index_ancre+1,"fiji_demande":[args.debut,args.fin],
                "pas_z_coupes_cles":args.pas_z,"pas_s_mesure_px":args.pas_s,"pas_s_lecture_px":args.pas_lecture,
                "dimensions_image_z_s":[len(z),len(table_s)],**rapport,"decalages_px":args.offsets,
                "faces_fixes":scores,"faces_adaptatives":rapports_faces,"controles_geometriques":controles_geom,
                "ressources":controles,"normale_3d":args.normale_3d,"cartes_faces":sauvegardes,"maillage":mesh}
    json_sortie(args.sortie,"bilan.json",resultat)
    print({k:resultat[k] for k in ("methode","coupes_fiji_min_max","coupes_acceptees","dimensions_image_z_s",
                                  "support_moyen_pct","min_separation_estimee_px")},flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=RAW)
    p.add_argument("--profil",type=Path,default=PROFIL)
    p.add_argument("--sortie",type=Path,default=SORTIE/"pilote")
    p.add_argument("--fiji-ancre",type=int,default=1801)
    p.add_argument("--debut",type=int,default=1601)
    p.add_argument("--fin",type=int,default=2001)
    p.add_argument("--pas-z",type=int,default=4)
    p.add_argument("--pas-s",type=float,default=2.)
    p.add_argument("--pas-lecture",type=float,default=2.)
    p.add_argument("--offsets",type=float,nargs="+",default=[-6,-4,-2,0,2,4,6])
    p.add_argument("--methode",choices=REGLAGES,default="correlation")
    p.add_argument("--banc",action="store_true",help="Compare la propagation pour tous les réglages.")
    p.add_argument("--banc-methodes",nargs="+",choices=REGLAGES)
    p.add_argument("--aller-retour",action="store_true",help="Mesure la fermeture de propagation pendant un banc.")
    p.add_argument("--normale-3d",action="store_true",help="Suppose un espacement Z égal à XY.")
    p.add_argument("--faces-adaptatives",action="store_true")
    p.add_argument("--lissage-surface",type=float,nargs=2,metavar=("SIGMA_Z","SIGMA_S"))
    p.add_argument("--pile",action="store_true")
    args = p.parse_args()
    if not 1 <= args.debut <= args.fiji_ancre <= args.fin or args.pas_z < 1:
        p.error("Fenêtre ou pas z incorrect.")
    if not 1 <= args.pas_s <= 8 or not 1 <= args.pas_lecture <= 8:
        p.error("Les pas longitudinaux sont compris entre 1 et 8 px.")
    if 0 not in args.offsets or len(set(args.offsets)) != len(args.offsets) or len(args.offsets)>15:
        p.error("Préciser au plus quinze décalages distincts, dont 0.")
    if args.lissage_surface and any(valeur <= 0 or not np.isfinite(valeur) for valeur in args.lissage_surface):
        p.error("Les deux sigmas de lissage doivent être positifs et finis.")
    ancre,s = profil_csv(args.profil,args.pas_s)
    z = np.arange(args.debut-1,args.fin,dtype=np.int32)
    with LectureTranches(args.raw) as volume:
        if args.fin > volume.forme[0]:
            p.error("Dernière coupe hors volume.")
        if args.banc:
            banc(volume,ancre,s,z,args.fiji_ancre-1,args)
        else:
            extraire(volume,ancre,s,z,args.fiji_ancre-1,args)


if __name__ == "__main__":
    main()
