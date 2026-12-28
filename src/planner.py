"""Noise-aware code planner: exact distortion/cost for a library of systematic linear codes,
then the best uniform code or best (region, background) pair within a qubit budget."""
import numpy as np
V=np.arange(256); FILL=300.   # planning-only MSE for pixels that never arrive
POP=np.array([bin(x).count('1') for x in range(1<<14)])
def levels(k):
    st=2**(8-k); return V//st, np.arange(2**k)*st+(st-1)/2
E2={}
for k in range(3,9):
    i,r=levels(k); E2[k]=np.array([((r[i^e]-V)**2).mean() for e in range(2**k)])
def tables(k,r,cols,mode):
    """effective data error of every b-bit pattern, -1 = detected"""
    x=np.arange(1<<(k+r)); e=x&((1<<k)-1); s=x>>k
    for i in range(k): s=s^np.where(x>>i&1,cols[i],0)
    fix=np.full(1<<r,-1); 
    if mode=='correct':
        for i in range(r): fix[1<<i]=0
        for i in range(k-1,-1,-1): fix[cols[i]]=1<<i     # ties go to the lowest bit
    fix[0]=0; f=fix[s]; return np.where(f>=0,e^np.maximum(f,0),-1)
def library(q,trials=120,seed=0):
    rng=np.random.default_rng(seed); lib=[]
    for k in range(3,9):
        for r in range(0,min(7,15-k)):
            b=k+r; pr=q**POP[:1<<b]*(1-q)**(b-POP[:1<<b])
            for mode in ('detect','correct') if r>1 else ('detect',):
                best=None
                for t in range(trials if r>1 else 1):
                    n=(1<<r)-1
                    cand=np.array([c for c in range(1,n+1) if POP[c]>=2]) if r>1 else np.array([n])
                    if t%2 and r>3: cand=cand[POP[cand]%2==1]          # odd columns: distance 4
                    cols=rng.choice(cand,k,replace=len(cand)<k) if r else [0]*k
                    eff=tables(k,r,cols,mode); ok=eff>=0
                    P=np.bincount(eff[ok],pr[ok],2**k); acc=P.sum(); D=(P*E2[k]).sum()/acc
                    if best is None or D<best[0]: best=(D,acc,[int(c) for c in cols])
                D,acc,cols=best
                for T in (1,2,3,4,6,8):
                    f=(1-acc)**T
                    lib.append(dict(k=k,r=r,b=b,cols=cols,mode=mode,T=T,acc=float(acc),D=float(D*(1-f)+FILL*f),C=float(b*(1-f)/acc)))
                    if acc>.9999: break
    # Pareto front
    lib.sort(key=lambda c:(c['C'],c['D'])); out=[]
    for c in lib:
        if not out or c['D']<out[-1]['D']: out.append(c)
    return out
def plan_uniform(lib,B): return min((c for c in lib if c['C']<=B),key=lambda c:c['D'])
def plan_pair(lib,B,f,w):
    """min f*w*D_hi+(1-f)*D_lo subject to f*C_hi+(1-f)*C_lo<=B  (w=1: best two-code mix)"""
    best=None
    for h in lib:
        for l in lib:
            if f*h['C']+(1-f)*l['C']<=B:
                J=f*w*h['D']+(1-f)*l['D']
                if best is None or J<best[0]: best=(J,h,l)
    return best[1],best[2]
