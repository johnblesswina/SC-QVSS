"""Second dataset: brain MRI (Cheng, figshare 10.6084/m9.figshare.1512427.v8, CC BY 4.0). Codes, plans, budgets and error rates
are those of the ultrasound experiments; nothing is tuned here. Criteria M1-M3 were written down before the first run.
Needs the 3,064 .mat files in data/brainmri/mat and the h5py package. Writes mri.json and mri.npz."""
import json, os
from multiprocessing import Pool
import h5py
import numpy as np
from PIL import Image
import common, pershare, planner
from common import DEV, RES
from final_exp import BUD, D2, bits_for
from intervals import ci, db, diff, one, bs
from planner import plan_uniform
from qkd_compare import qkd_qubits, PX
from pershare import q1_of
from semantic import llbits
from visuals import RAW, protocol, recover, ssim
ROOT=os.path.join(RES,'../data/brainmri/mat'); FILES=3064
def raw(k):
    with h5py.File(f'{ROOT}/{k}.mat') as f: c=f['cjdata']; return c['image'][()].T,c['tumorMask'][()].T>0,''.join(chr(x) for x in c['PID'][()].ravel()),int(c['label'][()].item())
def load(k):
    a,m,_,_=raw(k); a=a.astype(float); a=np.floor(255/(a.max()-a.min())*(a-a.min())+.5).astype(np.uint8)      # 8-bit rule of the dataset's README
    return np.array(Image.fromarray(a).resize((256,256),Image.LANCZOS)).astype(int),np.array(Image.fromarray(m).resize((256,256),Image.NEAREST))
def info(k): r=raw(k); return r[2],r[3],float(r[1].mean())
def choose(I):              # 200 patients at random, one random slice each
    P={}
    for k,(p,_,_) in enumerate(I,1): P.setdefault(p,[]).append(k)
    rng=np.random.default_rng(2026); return [int(rng.choice(P[p])) for p in rng.permutation(sorted(P))[:200]]
def job(a):
    k,plans,grid,U=a; im,_=load(k); ll=llbits(im); rng=np.random.default_rng([61,k]); o=[]; al=np.ones(im.shape,bool); e2=lambda x:float(((x-im)**2).mean())
    for w in D2:
        for B in BUD: o+=[((w,B,m),e2(x),ssim(im,x)) for m,x in recover(im,w,B,plans,grid,ll,rng).items()]
        x=protocol(im,RAW,q1_of(DEV[D2[w]]),rng)[2]; o.append(((w,8,'unprotected'),e2(x),ssim(im,x)))
    return o,ll,[(d,e2(common.send(im,[(al,c)],DEV[d],rng)[0]),e2(pershare.send(im,[(al,s)],DEV[d],rng)[0])) for d,(c,s) in U.items()]
def uni(d): return plan_uniform(planner.library(DEV[d]),12),plan_uniform(pershare.library(DEV[d]),12)
if __name__=='__main__':
    F=json.load(open(os.path.join(RES,'final.json'))); plans={(k.split('|')[0],int(k.split('|')[1])):c for k,c in F['plans'].items()}; bg=[.1,.25,.5,1,1.5,2,3,4,5,6,8,10,12]
    with Pool(6) as p:
        I=p.map(info,range(1,FILES+1),chunksize=32); ids=choose(I); U=dict(zip(DEV,p.map(uni,DEV,chunksize=1)))
        g=p.starmap(qkd_qubits,[(x*PX,F['q'][w]) for w in D2 for x in bg]); grid={w:[(x,g[i*len(bg)+j]/PX) for j,x in enumerate(bg)] for i,w in enumerate(D2)}
        J=p.map(job,[(k,plans,grid,U) for k in ids],chunksize=4)
    assert len({I[k-1][0] for k in ids})==200
    E={};G={};C={}
    for o,_,c in J:
        for k,e,s in o: E.setdefault(k,[]).append(e); G.setdefault(k,[]).append(s)
        for d,x,y in c: C.setdefault(d,[]).append((x,y))
    E={k:np.array(v) for k,v in E.items()}; G={k:np.array(v) for k,v in G.items()}; C={d:np.array(v) for d,v in C.items()}; ll=np.array([x for _,x,_ in J]); n='|'.join
    out=dict(patients=len({i[0] for i in I}),slices=ids,labels={str(t):sum(I[k-1][1]==t for k in ids) for t in (1,2,3)},curves={n(map(str,k)):one(v) for k,v in E.items()},exact={n(map(str,k)):float((v==0).mean()) for k,v in E.items()},
      ssim={n(map(str,k)):dict(ssim=float(v.mean()),ci=ci(v[bs].mean(1))) for k,v in G.items()},check_gain={d:diff(v[:,1],v[:,0]) for d,v in C.items()},
      direct_minus_raw={f'{w}|{B}':diff(E[w,B,'direct'],E[w,B,'qkd_raw']) for w in D2 for B in BUD},lossless_bpp=dict(mean=float(ll.mean()),ci=ci(ll[bs].mean(1)),max=float(ll.max())),qkd_lossless={w:qkd_qubits(ll.mean()*PX,F['q'][w])/PX for w in D2})
    m=lambda w,B,k:E[w,B,k].mean(); BB=[(w,B) for w in D2 for B in BUD]
    out['criteria']=dict(M1=sum(v['gain']>0 for v in out['check_gain'].values()),M2=all(m(w,B,'qkd_jp2')<m(w,B,'direct') for w,B in BB if m(w,B,'direct')>0),M3={f'{w}|{B}':bool(m(w,B,'direct')<m(w,B,'qkd_raw')) for w in D2 for B in (4,6,8,10,12)})
    # examples for the figure: in each tumour type, the chosen slice whose tumour area is closest to the median of that type
    N={}; ex=[]
    for t in (1,2,3):
        T=[k for k in ids if I[k-1][1]==t]; a=np.array([I[k-1][2] for k in T]); k=T[int(np.argmin(abs(a-np.median(a))))]; ex.append(k); im,_=load(k); rng=np.random.default_rng([62,k]); N[f'mri{k}|im']=im
        for q,x in recover(im,'worst',8,plans,grid,llbits(im),rng).items(): N[f'mri{k}|worst|8|{q}']=x
        N[f'mri{k}|worst|8|unprotected']=protocol(im,RAW,F['q']['worst'],rng)[2]
    out['examples']=[f'mri{k}' for k in ex]; np.savez_compressed(os.path.join(RES,'mri.npz'),**N); nan=lambda v:{k:nan(x) for k,x in v.items()} if isinstance(v,dict) else [nan(x) for x in v] if isinstance(v,list) else None if isinstance(v,float) and not np.isfinite(v) else v
    json.dump(nan(out),open(os.path.join(RES,'mri.json'),'w'),indent=1)      # null: no finite limit, because some resamples contain exact images only
    f=lambda r:'exact' if r is None else f"{r.get('psnr',r.get('gain',r.get('ssim'))):.2f} [{r['ci'][0]:.2f},{r['ci'][1]:.2f}]"
    for w in D2:
        for q in ('direct','qkd_raw','qkd_jp2'): print(w,q,' '.join(f'{B}:'+f(out['curves'][f'{w}|{B}|{q}']) for B in BUD)); print('   SSIM',' '.join(f"{B}:{out['ssim'][f'{w}|{B}|{q}']['ssim']:.4f}" for B in BUD))
        print(w,'direct-raw',' '.join(f'{B}:'+f(out['direct_minus_raw'][f'{w}|{B}']) for B in BUD),'unprotected',f(out['curves'][f'{w}|8|unprotected']))
    print('check gain',{d:f(v) for d,v in out['check_gain'].items()}); print({k:out[k] for k in ('patients','labels','lossless_bpp','qkd_lossless','criteria','examples')})
