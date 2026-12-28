"""Final comparison. Neither side gets quantum memory: receivers choose the basis at random.
Direct: basis chosen per codeword, 2048 matched X blocks' worth of test qubits + 2048 Z tests.
Loss: a mask codeword with any lost qubit must be discarded (resending the same mask value would hand a
spy who stole the 'lost' qubit an undetected copy); share 3 may be resent qubit by qubit."""
import json, os
from multiprocessing import Pool
import numpy as np
from common import DEV, RES
from common import IMG, load as loadn
from pershare import library, send, q1_of
from qkd_compare import qkd_qubits, jp2, PX
from semantic import llbits
BUD=(4,6,8,10,12,14,16,20,24); D2={'best':min(DEV,key=DEV.get),'worst':max(DEV,key=DEV.get)}; KM=(0,1,2,5,10,20,50)
def basis_eff(B): p=(2048/(B*PX))**.5; return (1-p)**2, 2048/PX
def direct_cost(c,eta,B=12):
    e,z=basis_eff(B); return c['C']*((2/eta**c['b']+1/eta)/3)/e+z
def lib(d): return library(DEV[d])
def bits_for(B,Q,grid): return float(np.interp(B,[g[1] for g in grid],[g[0] for g in grid]))
def job(a):
    kind,i,plans,grid=a
    if kind=='us':
        from tumour_exp import load
        im,mk=load(i)
    else: im,mk=loadn(IMG[i]),None
    ll=llbits(im); o=[]; rng=np.random.default_rng(sum(map(ord,i)))
    for w,d in D2.items():
        for B in BUD:
            c=plans[w,B]
            if c: x,_=send(im,[(np.ones(im.shape,bool),c)],DEV[d],rng); o.append((kind,w,B,'direct',float(((x-im)**2).mean())))
            b=bits_for(B,None,grid[w]); y=im if ll<=b else jp2(im,b*PX)[0]; o.append((kind,w,B,'qkd_jp2',float(((y-im)**2).mean())))
            k=min(8,int(b)); st=2**(8-k); z=(im//st)*st+(st-1)/2 if k else np.full(im.shape,127.5); o.append((kind,w,B,'qkd_raw',float(((z-im)**2).mean())))
    return o,(kind,ll)
if __name__=='__main__':
    test=json.load(open(os.path.join(RES,'tumour_results.json')))['test']; out={}
    with Pool(6) as p:
        L=dict(zip(DEV,p.map(lib,DEV,chunksize=1)))
        bg=[.1,.25,.5,1,1.5,2,3,4,5,6,8,10,12]; Q={w:q1_of(DEV[d]) for w,d in D2.items()}
        g=p.starmap(qkd_qubits,[(b*PX,Q[w]) for w in D2 for b in bg]); grid={w:[(b,g[i*len(bg)+j]/PX) for j,b in enumerate(bg)] for i,w in enumerate(D2)}
        plans={}
        for w,d in D2.items():
            for B in BUD:
                ok=[c for c in L[d] if direct_cost(c,1.,B)<=B]; plans[w,B]=min(ok,key=lambda c:c['D']) if ok else None
        J=p.map(job,[('us',i,plans,grid) for i in test]+[('nat',i,plans,grid) for i in sorted(IMG)],chunksize=4)
    A={}
    for o,_ in J:
        for k,w,B,m,e in o: A.setdefault((k,w,B,m),[]).append(e)
    lls={k:[x for _,(q,x) in J if q==k] for k in ('us','nat')}
    P=lambda e:None if np.mean(e)==0 else float(10*np.log10(65025/np.mean(e)))
    out['curves']={'|'.join(map(str,k)):dict(psnr=P(v),exact=float(np.mean(np.array(v)==0))) for k,v in A.items()}; out['lossless_bpp']={k:[float(np.mean(v)),float(max(v))] for k,v in lls.items()}
    for w in D2:
        print(f'{w} device ({D2[w][4:]}, qubit error {Q[w]:.2%}); PSNR of mean error, % exact images')
        for k in ('us','nat'):
            for m in ('direct','qkd_raw','qkd_jp2'):
                print(f'  {k:3s} {m:8s}','  '.join(f"{B}:{'--' if (k,w,B,m) not in A else 'exact' if P(A[k,w,B,m]) is None else format(P(A[k,w,B,m]),'.1f')}({np.mean(np.array(A.get((k,w,B,m),[1]))==0):.0%})" for B in BUD))
    print('lossless bits/pixel mean,max',out['lossless_bpp']); out['loss']={}
    print('fibre 0.2 dB/km, qubits per pixel per share: direct (cheapest plan >=40 dB / >=50 dB) | QKD lossless JPEG2000 | QKD raw')
    ll=np.mean(lls['us'])
    for w,d in D2.items():
        for km in KM:
            eta=10**(-.02*km); r={}
            for t in (40,50): r[t]=min((direct_cost(c,eta) for c in L[d] if 10*np.log10(65025/c['D'])>=t),default=None)
            a,b=(qkd_qubits(x*PX,Q[w])/PX/eta for x in (ll,8)); out['loss'][f'{w}|{km}']=[r[40],r[50],a,b]; print(f"  {w:5s} {km:3d} km eta {eta:.2f}: {r[40]:.1f} / {r[50]:.1f} | {a:.1f} | {b:.1f}")
    # Monte Carlo check of sifting and error estimate against the formula
    rng=np.random.default_rng(4); b=ll*PX; N=int(qkd_qubits(b,Q['worst'])); best=None
    from qkd_compare import h
    def L_(n,k,q): mu=np.sqrt((n+k)/(n*k)*(k+1)/k*np.log(2e10)); return n*(1-h(q+mu)-1.16*h(q))-np.log2(2/(1e-20*1e-10))
    p=max(np.geomspace(.01,.4,60),key=lambda p:L_(N*(1-p)**2,N*p*p,Q['worst'])); ok=[]
    for _ in range(300):
        s,t=rng.random(N)<p,rng.random(N)<p; x=s&t; zz=~s&~t; e=rng.random(N)<Q['worst']; ok.append(L_(zz.sum(),x.sum(),max(e[x].mean(),e[zz].mean()))/b)
    out['qkd_mc']=dict(N=N,p=float(p),key_over_need_mean=float(np.mean(ok)),min=float(np.min(ok))); print('QKD Monte Carlo, delivered/needed key:',out['qkd_mc'])
    out['q']=Q; out['plans']={f'{w}|{B}':c for (w,B),c in plans.items()}; json.dump(out,open(os.path.join(RES,'final.json'),'w'),indent=1)
