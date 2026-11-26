from pathlib import Path
import csv, json, time, shutil, sys
import numpy as np
import skimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.filters import sato, threshold_otsu
from skimage.morphology import skeletonize
sys.path.insert(0, str(Path.cwd()))
from volume_raw import VolumeRaw
from detection_tablette import normaliser
from filtrage_courbes import decrire_squelette

ROOT=Path.cwd()
RAW=ROOT/'0030_9-0569'/'0030_9-0569.raw'
OUT=ROOT/'output'/'Presentation_prof_2026-11-20'/'03_resultats_complets'/'etude_parametres_sato'
OUT.mkdir(parents=True,exist_ok=True)
CUTS=[400,1000,1600,2200]
SIGMAS=[1,2,3,4,6,8]
GROUPS={
 'fin (1,2,3)':(1,2,3),
 'référence (1,2,3,4,6)':(1,2,3,4,6),
 'large (3,4,6,8)':(3,4,6,8),
 'étendu (1,2,3,4,6,8)':(1,2,3,4,6,8),
}
rows=[]
cache={}
verification_aggregation=None

def get_slices(numbers):
    out={}
    with VolumeRaw(RAW, ordre='little') as vol:
        for fiji in numbers:
            raw=vol.coupe(fiji-1)
            out[fiji]=normaliser(raw)
    return out

def stats_response(response, fiji, config, smooth, polarity, elapsed, sigma_values):
    raw_response=np.asarray(response,dtype=np.float32)
    response=raw_response.copy()
    vmax=float(response.max()) if response.size else 0.0
    if vmax>0: response=response/vmax
    vals=response[np.isfinite(response)]
    high=float(threshold_otsu(vals)) if vals.size and np.ptp(vals)>0 else 0.
    low=.4*high
    mask=np.zeros(response.shape,bool)
    if high>0:
        labels,n=ndi.label(response>low,structure=np.ones((3,3),bool))
        strong=np.bincount(labels[response>high],minlength=n+1)>0
        strong[0]=False
        mask=strong[labels]
        labels,n=ndi.label(mask,structure=np.ones((3,3),bool))
        keep=np.bincount(labels.ravel(),minlength=n+1)>=80
        keep[0]=False
        mask=keep[labels]
    skel=skeletonize(mask)
    d=decrire_squelette(skel)
    row={
      'coupe_fiji':fiji,'index_python':fiji-1,'configuration':config,
      'sigmas_px':list(sigma_values),'lissage_entree_sigma_px':smooth,
      'black_ridges':polarity,'seuil_otsu_normalise':high,'seuil_bas_0_4_otsu':low,
      'max_reponse_avant_normalisation':vmax,
      'p95_reponse_normalisee':float(np.percentile(vals,95)) if vals.size else 0.,
      'pixels_masque':int(mask.sum()),'pixels_squelette':d['pixels'],
      'composantes':d['fragments'],'jonctions':d['jonctions'],'extremites':d['extremites'],
      'duree_filtre_s':float(elapsed),
    }
    return row,response,mask,skel,raw_response

def run_single(image,fiji,sigma,smooth=.7,polarity=False):
    started=time.perf_counter()
    work=ndi.gaussian_filter(image,sigma=smooth) if smooth>0 else image
    resp=sato(work,sigmas=(sigma,),black_ridges=polarity)
    return stats_response(resp,fiji,f'σ={sigma}',smooth,polarity,
                          time.perf_counter()-started,(sigma,))

# Same four widely separated cuts, fixed preprocessing and downstream pipeline.
ims=get_slices(CUTS)
for fiji,img in ims.items():
    maps={}
    for sigma in SIGMAS:
        row,resp,mask,skel,raw=run_single(img,fiji,sigma,.7,False)
        rows.append(row); maps[sigma]=(resp,mask,skel,row,raw)
    if fiji==CUTS[0]:
        scales=(1,2,3,4,6)
        work=ndi.gaussian_filter(img,sigma=.7)
        direct=sato(work,sigmas=scales,black_ridges=False)
        rebuilt=np.maximum.reduce([maps[s][4] for s in scales])
        delta=np.abs(np.asarray(direct,dtype=np.float32)-rebuilt)
        verification_aggregation={'coupe_fiji':fiji,'sigmas':list(scales),
          'difference_maximale':float(delta.max()),'difference_moyenne':float(delta.mean()),
          'egalite_numerique':bool(np.array_equal(direct,rebuilt))}
    cache[fiji]=maps
    for name,scales in GROUPS.items():
        raw=np.maximum.reduce([maps[s][4] for s in scales])
        row,resp,mask,skel,_=stats_response(raw,fiji,name,.7,False,0.,scales)
        rows.append(row)

# Smoothing and opposite-polarity controls on the difficult FIJI 2200 cut.
img2200=ims[2200]
prep_cache={}
for smooth in (0.,.7,1.2):
    work=ndi.gaussian_filter(img2200,sigma=smooth) if smooth>0 else img2200
    scale_maps=[]
    for sigma in (1,2,3,4,6):
        started=time.perf_counter()
        resp=sato(work,sigmas=(sigma,),black_ridges=False)
        scale_maps.append(np.asarray(resp,dtype=np.float32))
    agg=np.maximum.reduce(scale_maps)
    row,resp,mask,skel,_=stats_response(agg,2200,f'base; lissage {smooth}',smooth,False,0.,(1,2,3,4,6))
    rows.append(row); prep_cache[smooth]=(resp,mask,skel,row)
# For inverted polarity, hold scale range and smoothing fixed.
work=ndi.gaussian_filter(img2200,sigma=.7)
pol_maps=[]
for sigma in (1,2,3,4,6):
    started=time.perf_counter(); pol_maps.append(np.asarray(sato(work,sigmas=(sigma,),black_ridges=True),dtype=np.float32))
agg=np.maximum.reduce(pol_maps)
row,resp,mask,skel,_=stats_response(agg,2200,'base; crêtes sombres',.7,True,0.,(1,2,3,4,6))
rows.append(row); prep_cache['dark']=(resp,mask,skel,row)

# Also save selected image and output maps at the fine example 1324.
img1324=get_slices([1324])[1324]
map1324={}
for sigma in SIGMAS:
    row,resp,mask,skel,raw=run_single(img1324,1324,sigma,.7,False)
    rows.append(row); map1324[sigma]=(resp,mask,skel,row,raw)
for name,scales in GROUPS.items():
    raw=np.maximum.reduce([map1324[s][4] for s in scales])
    row,resp,mask,skel,_=stats_response(raw,1324,name,.7,False,0.,scales)
    rows.append(row); map1324[name]=(resp,mask,skel,row)

# CSV and reproducibility configuration.
fields=list(rows[0])
with (OUT/'etude_parametres_sato.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=fields,delimiter=';'); w.writeheader(); w.writerows(rows)
config={
 'objectif':'Sensibilité de Sato aux échelles, au lissage avant filtre et à la polarité; mesures descriptives sans vérité terrain.',
 'source_raw':str(RAW.resolve()),'forme_zyx':[2660,900,900],'type':'uint16 little-endian',
 'coupes_fiji':[400,1000,1600,2200],'coupe_illustration_fiji':1324,
 'normalisation':'percentiles 1 et 99.5 vers [0,1], par coupe',
 'pretraitement_principal':'filtre gaussien 2D sigma 0.7 px avant Sato',
 'single_sigmas_px':SIGMAS,'groupes_multi_echelles':{k:list(v) for k,v in GROUPS.items()},
 'black_ridges_principal':False,'test_polarite':'black_ridges=True sur FIJI 2200, avec sigma 0.7 et échelles 1,2,3,4,6',
 'test_lissage':'FIJI 2200; sigma gaussien avant filtre 0, 0.7, 1.2 px; échelles Sato 1,2,3,4,6',
 'pipeline_aval':'maximum multi-échelle puis division par son maximum; seuil haut Otsu; seuil bas 0.4*Otsu; hystérésis 8-connexe; suppression des composantes <80 px; squelettisation',
 'indicateurs':'pixels de squelette, composantes, jonctions degré>=3, extrémités degré=1; ne mesurent pas la précision archéologique',
 'api':'skimage.filters.sato; mode reflect, cval=0 (cval inactif avec mode reflect)',
 'scikit_image_version':skimage.__version__,
 'verification_agregation_multi_echelle':verification_aggregation,
}
(OUT/'configuration.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

# Figure A: sigma-scale response and scale-set comparison at FIJI 1324.
fig,axs=plt.subplots(3,4,figsize=(18,13),constrained_layout=True)
axs=axs.ravel()
def showmap(ax,img,title,cmap='gray'):
    ax.imshow(img,cmap=cmap,vmin=0,vmax=1 if img.dtype==bool else None)
    ax.set_title(title,fontsize=11); ax.axis('off')
showmap(axs[0],img1324,'Entrée normalisée')
for i,sigma in enumerate(SIGMAS,1):
    resp,mask,skel,row,_=map1324[sigma]
    showmap(axs[i],resp,f'Sato σ={sigma} px\nP={row["pixels_squelette"]}, J={row["jonctions"]}')
for idx,name in zip((7,8,9,10),GROUPS):
    resp,mask,skel,row=map1324[name]
    showmap(axs[idx],resp,f'{name}\nP={row["pixels_squelette"]}, J={row["jonctions"]}')
# Baseline skeleton overlay.
resp,mask,skel,row=map1324['référence (1,2,3,4,6)']
rgb=np.repeat(np.clip(img1324,0,1)[...,None],3,axis=-1)
rgb[ndi.binary_dilation(skel)]=(1.,.08,.08)
axs[11].imshow(rgb); axs[11].set_title('Squelette de référence (rouge)'); axs[11].axis('off')
fig.suptitle('Étude des échelles Sato — coupe RAW FIJI 1324',fontsize=16)
fig.savefig(OUT/'etude_echelles_sato_1324.png',dpi=180,bbox_inches='tight'); plt.close(fig)

# Figure B: per-cut parameter sensitivity with the exact same threshold pipeline.
settings=[f'σ={s}' for s in SIGMAS]+list(GROUPS.keys())
x=np.arange(len(settings))
fig,axs=plt.subplots(1,3,figsize=(18,5),constrained_layout=True)
for ax,metric,label in zip(axs,['pixels_squelette','composantes','jonctions'],['Pixels de squelette','Composantes connexes','Jonctions']):
    for fiji in CUTS:
        vals=[cache[fiji][s][3][metric] for s in SIGMAS]
        vals += [next(r[metric] for r in rows if r['coupe_fiji']==fiji and r['configuration']==name and r['lissage_entree_sigma_px']==.7 and not r['black_ridges']) for name in GROUPS]
        ax.plot(x,vals,marker='o',linewidth=1.3,label=f'FIJI {fiji}')
    ax.axvline(5.5,color='0.6',ls='--',lw=1)
    ax.set_xticks(x,settings,rotation=60,ha='right',fontsize=8)
    ax.set_ylabel(label); ax.grid(True,alpha=.25); ax.set_yscale('log' if metric=='jonctions' else 'linear')
axs[0].legend(fontsize=8)
fig.suptitle('Sensibilité des squelettes Sato aux échelles et à leur agrégation — quatre coupes',fontsize=14)
fig.savefig(OUT/'bilan_sensibilite_sato_4_coupes.png',dpi=180,bbox_inches='tight'); plt.close(fig)

# Figure C: input smoothing and ridge polarity on the difficult slice 2200.
fig,axs=plt.subplots(2,4,figsize=(17,9),constrained_layout=True)
showmap(axs[0,0],img2200,'Coupe 2200 normalisée')
for j,smooth in enumerate((0.,.7,1.2),1):
    resp,mask,skel,row=prep_cache[smooth]
    showmap(axs[0,j],resp,f'Sato, lissage {smooth:g} px\nP={row["pixels_squelette"]}, J={row["jonctions"]}')
for j,smooth in enumerate((0.,.7,1.2)):
    resp,mask,skel,row=prep_cache[smooth]
    rgb=np.repeat(img2200[...,None],3,axis=-1); rgb[ndi.binary_dilation(skel)]=(1.,.08,.08)
    axs[1,j].imshow(rgb); axs[1,j].set_title(f'Squelette, lissage {smooth:g} px\nC={row["composantes"]}'); axs[1,j].axis('off')
resp,mask,skel,row=prep_cache['dark']
showmap(axs[0,3],resp,f'Crêtes sombres (true)\nP={row["pixels_squelette"]}, J={row["jonctions"]}')
rgb=np.repeat(img2200[...,None],3,axis=-1); rgb[ndi.binary_dilation(skel)]=(1.,.08,.08)
axs[1,3].imshow(rgb); axs[1,3].set_title(f'Squelette, crêtes sombres\nC={row["composantes"]}'); axs[1,3].axis('off')
fig.suptitle('Contrôles Sato : pré-lissage et polarité — coupe difficile FIJI 2200',fontsize=14)
fig.savefig(OUT/'etude_lissage_polarite_sato_2200.png',dpi=180,bbox_inches='tight'); plt.close(fig)

print(json.dumps({'sortie':str(OUT),'n_lignes_csv':len(rows),'figures':[p.name for p in OUT.glob('*.png')],'csv':str(OUT/'etude_parametres_sato.csv')},ensure_ascii=False),flush=True)




