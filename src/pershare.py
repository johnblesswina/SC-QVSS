"""Per-share checking: r1,r2 random codewords, r3=x^r1^r2 is a codeword too (linear code), so each
party checks and re-requests only its own share. Planner and sender for that protocol."""
import numpy as np
import planner as pl
from planner import tables, levels, E2, POP, FILL
def q1_of(q): return (1-(1-2*q)**(1/3))/2       # single-share flip rate giving parity flip rate q
def wht(a):
    a=a.copy(); h=1
    while h<a.size:
        a=a.reshape(-1,2,h); a=np.stack([a[:,0]+a[:,1],a[:,0]-a[:,1]],1).reshape(-1); h*=2
    return a
def library(q,trials=120,seed=0):
    q=q1_of(q); rng=np.random.default_rng(seed); lib=[]
    for k in range(3,9):
        for r in range(0,min(7,15-k)):
            b=k+r; pr=q**POP[:1<<b]*(1-q)**(b-POP[:1<<b])
            for mode in ('detect','correct') if r>1 else ('detect',):
                best=None
                for t in range(trials if r>1 else 1):
                    n=(1<<r)-1; cand=np.array([c for c in range(1,n+1) if POP[c]>=2]) if r>1 else np.array([n])
                    if t%2 and r>3: cand=cand[POP[cand]%2==1]
                    cols=rng.choice(cand,k,replace=len(cand)<k) if r else [0]*k
                    eff=tables(k,r,cols,mode); ok=eff>=0; P=np.bincount(eff[ok],pr[ok],2**k); acc=P.sum()
                    P=np.maximum(wht(wht(P/acc)**3)/2**k,0); D=(P*E2[k]).sum()
                    if best is None or D<best[0]: best=(D,acc,[int(c) for c in cols])
                D,acc,cols=best
                for T in (1,2,3,4,6,8):
                    f=1-(1-(1-acc)**T)**3
                    lib.append(dict(k=k,r=r,b=b,cols=cols,mode=mode,T=T,acc=float(acc),D=float(D*(1-f)+FILL*f),C=float(b*(1-(1-acc)**T)/acc)))
                    if acc>.9999: break
    lib.sort(key=lambda c:(c['C'],c['D'])); out=[]
    for c in lib:
        if not out or c['D']<out[-1]['D']: out.append(c)
    return out
def send(im,alloc,q,rng):
    q=q1_of(q); out=np.full(im.shape,np.nan); used=0
    for mask,c in alloc:
        idx,rec=levels(c['k']); d=idx[im[mask]]; eff=tables(c['k'],c['r'],c['cols'],c['mode']); tot=np.zeros(d.size,int); good=np.ones(d.size,bool)
        for _ in range(3):                       # three independent shares
            todo=np.arange(d.size)
            for _ in range(c['T']):
                if not todo.size: break
                e=((rng.random((todo.size,c['b']))<q)<<np.arange(c['b'])).sum(1); used+=c['b']*todo.size/3
                x=eff[e]; ok=x>=0; tot[todo[ok]]^=x[ok]; todo=todo[~ok]
            good[todo]=False
        res=np.full(d.size,np.nan); res[good]=rec[(d^tot)[good]]; out[mask]=res
    bad=np.isnan(out)
    if bad.any():
        P=np.pad(out,2,constant_values=np.nan); y,x=np.where(bad)
        N=np.stack([P[y+2+a,x+2+c] for a in range(-2,3) for c in range(-2,3)]); N[:,np.isnan(N).all(0)]=128
        out[bad]=np.nanmedian(N,0)
    return out,used/im.size
def mapcost(lib):     # 1024 map bits + 128-bit order key + 128-bit tag
    c=min((c for c in lib if c['k']==8 and c['T']==8),key=lambda c:c['D'],default=lib[-1]); return 1280/65536*c['C']/c['k']
