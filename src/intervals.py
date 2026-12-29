"""95% confidence intervals across patients (percentile bootstrap, 10,000 resamples of patients, the same resample for both
methods in a difference). Repeats final_exp.py with the same seeds to obtain the error of every patient. Writes intervals.json."""
import json, os
from multiprocessing import Pool
import numpy as np
from common import DEV, RES
from final_exp import BUD, D2, job
from visuals import job as vjob
from pershare import send
from qkd_compare import qkd_qubits, PX
bs=np.random.default_rng(7).integers(0,200,(10000,200))
def db(x): 
    with np.errstate(divide='ignore'): return 10*np.log10(65025/x)
def ci(v): return [float(x) for x in np.percentile(v,[2.5,97.5])]
def one(x): return dict(psnr=float(db(x.mean())),ci=ci(db(x[bs].mean(1)))) if x.max()>0 else None
def diff(x,y): return dict(gain=float(db(x.mean())-db(y.mean())),ci=ci(db(x[bs].mean(1))-db(y[bs].mean(1)))) if x.max()>0 and y.max()>0 else None
def again(a):          # the same setting with another random seed: size of the simulation noise
    from tumour_exp import load
    i,c,s=a; im=load(i)[0]; return float(((send(im,[(np.ones(im.shape,bool),c)],DEV[D2['worst']],np.random.default_rng([s,88]+list(map(ord,i))))[0]-im)**2).mean())
if __name__=='__main__':
    F=json.load(open(os.path.join(RES,'final.json'))); a,b=(json.load(open(os.path.join(RES,f'tumour_results{t}.json'))) for t in ('','_pershare')); out={'curves':{},'direct_minus_raw':{},'jp2_minus_direct':{},'check_gain':{}}
    plans={(k.split('|')[0],int(k.split('|')[1])):c for k,c in F['plans'].items()}; bg=[.1,.25,.5,1,1.5,2,3,4,5,6,8,10,12]
    with Pool(6) as p:
        g=p.starmap(qkd_qubits,[(x*PX,F['q'][w]) for w in D2 for x in bg]); grid={w:[(x,g[i*len(bg)+j]/PX) for j,x in enumerate(bg)] for i,w in enumerate(D2)}
        J=p.map(job,[('us',i,plans,grid) for i in a['test']],chunksize=4)
        out['repeats_worst_10']=[float(db(np.mean(p.map(again,[(i,plans['worst',10],s) for i in a['test']],chunksize=4)))) for s in range(4)]
        V=p.map(vjob,[('us',i,plans,grid) for i in a['test']],chunksize=4)
    G={}; vis=json.load(open(os.path.join(RES,'visuals.json')))['curves']; out['ssim']={}; out['ssim_direct_minus_raw']={}
    for o,_ in V:
        for _,w,B,m,_,x in o: G.setdefault((w,B,m),[]).append(x)
    G={k:np.array(v) for k,v in G.items()}
    for (w,B,m),x in G.items(): assert abs(x.mean()-vis[f'us|{w}|{B}|{m}']['ssim'])<1e-9; out['ssim'][f'{w}|{B}|{m}']=dict(ssim=float(x.mean()),ci=ci(x[bs].mean(1)))
    for w in D2:
        for B in BUD: d=G[w,B,'direct']-G[w,B,'qkd_raw']; out['ssim_direct_minus_raw'][f'{w}|{B}']=dict(gain=float(d.mean()),ci=ci(d[bs].mean(1)))
    E={}
    for o,_ in J:
        for _,w,B,m,e in o: E.setdefault((w,B,m),[]).append(e)
    E={k:np.array(v) for k,v in E.items()}
    for (w,B,m),x in E.items():
        r=one(x); s=F['curves'][f'us|{w}|{B}|{m}']['psnr']; assert (r is None)==(s is None) and (r is None or abs(r['psnr']-s)<1e-9); out['curves'][f'{w}|{B}|{m}']=r   # must equal Table 2
    for w in D2:
        for B in BUD: out['direct_minus_raw'][f'{w}|{B}']=diff(E[w,B,'direct'],E[w,B,'qkd_raw']); out['jp2_minus_direct'][f'{w}|{B}']=diff(E[w,B,'qkd_jp2'],E[w,B,'direct'])
    def rows(R,d): return np.array([x for _,x in sorted((r[3],r[5]) for r in R['rows'] if r[:3]==[d,12,'uniform'])])
    for d in DEV: out['check_gain'][d]=diff(rows(b,d),rows(a,d))
    ll=np.array([x for _,(_,x) in J]); out['lossless_bpp']=dict(mean=float(ll.mean()),ci=ci(ll[bs].mean(1)))
    json.dump(out,open(os.path.join(RES,'intervals.json'),'w'),indent=1)
    f=lambda r:'exact' if r is None else ' '.join(f'{x:.4f}' for x in ([r.get('psnr',r.get('ssim',r.get('gain')))]+r['ci']))
    for t in out:
        if isinstance(out[t],dict) and t!='lossless_bpp': print(t); [print('  ',k,f(v)) for k,v in out[t].items()]
    print('repeats at 10 qubits, highest error rate',np.round(out['repeats_worst_10'],2))
