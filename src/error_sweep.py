"""Main comparison over a range of single-qubit error rates, without loss. Codes are searched again for every rate.
Writes error_sweep.json."""
import json, os
from multiprocessing import Pool
import numpy as np
from common import RES
from pershare import library, send
from final_exp import direct_cost, bits_for
from qkd_compare import qkd_qubits, jp2, PX
from semantic import llbits
ERR=(.001,.0025,.005,.01,.02,.03,.04,.05); BUD=(8,12,16,20); BG=[.1,.25,.5,1,1.5,2,3,4,5,6,8,10,12]; par=lambda e:(1-(1-2*e)**3)/2
def lib(e): return library(par(e))
def job(a):
    from tumour_exp import load
    i,plans,grid=a; im,_=load(i); ll=llbits(im); o=[]; rng=np.random.default_rng([55]+list(map(ord,i))); al=np.ones(im.shape,bool)
    for (e,B),c in plans.items():
        b=bits_for(B,None,grid[e]); k=min(8,int(b)); st=2**(8-k); z=(im//st)*st+(st-1)/2
        o.append((e,B)+tuple(float(((x-im)**2).mean()) for x in (send(im,[(al,c)],par(e),rng)[0],z,im if ll<=b else jp2(im,b*PX)[0])))
    return o,ll
if __name__=='__main__':
    test=json.load(open(os.path.join(RES,'tumour_results.json')))['test']
    with Pool(6) as p:
        Lb=p.map_async(lib,ERR,chunksize=1); g=p.starmap(qkd_qubits,[(b*PX,e) for e in ERR for b in BG]); Lb=dict(zip(ERR,Lb.get()))
        grid={e:[(b,g[i*len(BG)+j]/PX) for j,b in enumerate(BG)] for i,e in enumerate(ERR)}
        plans={(e,B):min((c for c in Lb[e] if direct_cost(c,1.,B)<=B),key=lambda c:c['D']) for e in ERR for B in BUD}
        J=p.map(job,[(i,plans,grid) for i in test],chunksize=4)
    ll=float(np.mean([x for _,x in J])); out={'psnr':{},'cost':{}}; db=lambda m:None if m==0 else float(10*np.log10(65025/m)); A={}
    for o,_ in J:
        for r in o: A.setdefault(r[:2],[]).append(r[2:])
    for (e,B),v in A.items(): out['psnr'][f'{e}|{B}']=[db(x) for x in np.mean(v,0)]
    for e in ERR: out['cost'][e]=[min((direct_cost(c,1.) for c in Lb[e] if 10*np.log10(65025/c['D'])>=t),default=None) for t in (40,50)]+[qkd_qubits(b*PX,e)/PX for b in (ll,8)]
    json.dump(out,open(os.path.join(RES,'error_sweep.json'),'w'),indent=1); f=lambda r:'  '.join('  -- ' if x is None else f'{x:5.1f}' for x in r)
    print('PSNR direct, QKD raw, QKD compressed (-- exact)'); [print(' ',k,f(v)) for k,v in out['psnr'].items()]; print('cost: direct 40, 50 dB, QKD lossless, QKD raw'); [print(' ',k,f(v)) for k,v in out['cost'].items()]
