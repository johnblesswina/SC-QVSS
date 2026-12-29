"""Why the dealer shuffles the kept mask qubits. Simulates the mask stage qubit by qubit (bases, loss, noise, test qubits,
grouping, syndrome, checks, replacement of failed blocks from the same supply) and an eavesdropper who measures one connected
stretch, at the same place, of both masks. She is also given the whole third share. Leakage is exact: the number of independent
linear functions of a pixel's codeword that she knows. Then runs complete images with the shuffle. Writes shuffle.json."""
import json, os
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
from common import RES
from planner import levels, tables
from visuals import encode, fill, ssim, getim
from loss_tolerant import share, syndrome, L
from qkd_compare import PX
M=2048; f_=lambda B:(M/(B*PX))**.5
def supply(c,eta,B,z=5):
    """average blocks used, and qubits to send so that a shortage is a z-sigma event at each of two steps"""
    p,T=c['acc'],c['T']; use=PX*(1-(1-p)**T)/p; blocks=use+z*(PX*(1-p))**.5/p if T>1 else PX; keep=eta*(1-f_(B))**2; need=blocks*c['b']+M
    return use,int((need+z*(need*(1-keep))**.5)/keep)
def mask(c,q,eta,B,rng,shuffle,a=0.,start=.4):
    """one mask for every pixel. Returns dealer's and receiver's data bits, success, Eve's known positions, test error, qubits sent"""
    b,T,k=c['b'],c['T'],c['k']; f=f_(B); n=supply(c,eta,B)[1]; bit=rng.integers(0,2,n,dtype=np.int8); td,tr=rng.random(n)<f,rng.random(n)<f
    eve=np.zeros(n,bool); i=int(start*n); eve[i:i+round(a*n)]=True
    err=(rng.random(n)<q)^(eve&td&(rng.random(n)<.5))              # her data-basis measurement randomises test-basis qubits only
    here=rng.random(n)<eta; X=here&td&tr; Z=np.flatnonzero(here&~td&~tr); pick=np.zeros(Z.size,bool); pick[rng.choice(Z.size,M,replace=False)]=True; xerr=err[X].mean(); Z=Z[~pick]
    if shuffle: Z=rng.permutation(Z)                               # announced only after arrival
    m=Z.size//b; Z=Z[:m*b].reshape(m,b); w=lambda v:(v[Z].astype(int)<<np.arange(b)).sum(1); A,E,K=w(bit),w(err),w(eve)
    t=syndrome(A,c); s=A^L(t,c); got=(A^E)^L(t,c); assert (syndrome(s,c)==0).all(); d=tables(k,c['r'],c['cols'],c['mode'])[got]
    blk=np.full(PX,-1); todo=np.arange(PX); u=0; done=np.zeros(PX,bool)
    for _ in range(T):
        if not todo.size: break
        assert u+todo.size<=m,'supply too small'; j=np.arange(u,u+todo.size); u+=todo.size; blk[todo]=j; ok=d[j]>=0; done[todo[ok]]=True; todo=todo[~ok]
    return s[blk]&(2**k-1),np.maximum(d[blk],0),done,K[blk],xerr,n
def rank(v):
    v=list(v); r=0
    while v:
        p=v.pop()
        if p: r+=1; l=p&-p; v=[x^p if x&l else x for x in v]
    return r
def leak(c,K1,K2):        # bits of each pixel's codeword that follow from the known positions of both masks
    k=c['k']; F=[1<<i for i in range(k)]+[sum(1<<i for i in range(k) if c['cols'][i]>>j&1) for j in range(c['r'])]
    @lru_cache(None)
    def g(a,b): S=lambda K:[F[i] for i in range(c['b']) if K>>i&1]; return rank(S(a))+rank(S(b))-rank(S(a)+S(b))
    out=np.zeros(K1.size,int); i=np.flatnonzero((K1>0)&(K2>0)); out[i]=[g(int(x),int(y)) for x,y in zip(K1[i],K2[i])]; return out
def attack(a):
    c,q,B,eta,frac,sh,seed=a; rng=np.random.default_rng([91,seed,B,int(1e4*frac),sh]); r=[mask(c,q,eta,B,rng,sh,frac) for _ in '12']; l=leak(c,r[0][3],r[1][3])
    return float((l==c['k']).sum()),float(l.sum()),float(np.mean([x[4] for x in r]))
def image(a):
    i,c,q,B,eta=a; im=getim('us',i); rng=np.random.default_rng([92,B]+list(map(ord,i))); idx,rec=levels(c['k']); d=idx[im].ravel()
    m1,h1,o1,_,_,n1=mask(c,q,eta,B,rng,True); m2,h2,o2,_,_,n2=mask(c,q,eta,B,rng,True); _,h3,o3,n3=share(c,q,eta,f_(B),PX,rng,encode(d,c)^encode(m1,c)^encode(m2,c))
    x=np.full(PX,np.nan); g=o1&o2&o3; x[g]=rec[(h1^h2^h3)[g]]; x=fill(x.reshape(im.shape)); return float(((x-im)**2).mean()),ssim(im,x),(n1+n2+n3)/3/PX
if __name__=='__main__':
    F=json.load(open(os.path.join(RES,'final.json'))); q=F['q']['worst']; eta=10**-.2; out={'attack':{},'images':{},'supply':{}}; R=5
    test=json.load(open(os.path.join(RES,'tumour_results.json')))['test']; P={B:F['plans'][f'worst|{B}'] for B in (10,20)}
    for B,c in P.items():
        use,n=supply(c,eta,B); avg=(use*c['b']+M)/(eta*(1-f_(B))**2); out['supply'][B]=n/avg-1; print(B,'reserve above average cost',out['supply'][B])
    J=[(P[B],q,B,eta,a,sh,s) for B in P for a in (.01,.02,.0445) for sh in (False,True) for s in range(R)]; I=[(i,P[B],q,B,eta) for B in P for i in test]
    with Pool(6) as p: A=p.map(attack,J,chunksize=1); V=p.map(image,I,chunksize=2)
    for j in range(0,len(J),R):
        c,_,B,_,a,sh,_=J[j]; w,l,e=np.mean(A[j:j+R],0); key=f"{B}|{a}|{'shuffled' if sh else 'in order'}"; out['attack'][key]=dict(whole_pixels=w,bits=l,share_of_bits=l/PX/c['k'],test_error=e); print(key,out['attack'][key])
    for n,B in enumerate(P):
        v=np.array(V[n*len(test):(n+1)*len(test)]); out['images'][B]=dict(psnr=float(10*np.log10(65025/v[:,0].mean())),ssim=float(v[:,1].mean()),qubits=float(v[:,2].mean())); print(B,out['images'][B])
    json.dump(out,open(os.path.join(RES,'shuffle.json'),'w'),indent=1)
