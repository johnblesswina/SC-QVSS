"""Loss-tolerant sending for SC-QVSS. The dealer sends uniform random qubits; blocks are formed only from qubits that
arrived in a matching basis. The dealer announces the syndrome t of each mask block a, which turns it into the codeword
s = a xor L(t). Checks the secrecy claims by exact enumeration, simulates the scheme qubit by qubit with loss and noise,
and recomputes cost against fibre length. Writes loss_tolerant.json."""
import itertools, json, os
from collections import Counter
from multiprocessing import Pool
import numpy as np
from common import DEV, RES
from planner import levels, tables
from pershare import q1_of
from final_exp import BUD, D2, KM, basis_eff, direct_cost, lib
from visuals import encode, fill, ssim, getim
from qkd_compare import PX
def syndrome(v,c):        # r-bit syndrome of a b-bit word
    k=c['k']; s=v>>k
    for i in range(k): s=s^np.where(v>>i&1,c['cols'][i],0)
    return s
L=lambda t,c:t<<c['k']    # coset leader with syndrome t: the check bits alone
def exact(c):
    """all secrets, masks and announcements for a small code: is every two-share view, with both syndromes, independent of the secret?"""
    k,r=c['k'],c['r']; W=np.arange(2**(k+r)); C=[int(encode(np.array(d),c)) for d in range(2**k)]; ref=None; ok=True
    A=np.array(list(itertools.product(W,W))); t1,t2=syndrome(A[:,0],c),syndrome(A[:,1],c); s1,s2=A[:,0]^L(t1,c),A[:,1]^L(t2,c)
    ok&=set(s1.tolist())<=set(C)
    ind=Counter(zip(t1.tolist(),s1.tolist())); unif=len(set(ind.values()))==1 and len(ind)==2**(k+r)     # (t,s) uniform on all pairs, so s is independent of t
    for x in C:
        s3=x^s1^s2; v=[Counter(zip(t1.tolist(),t2.tolist(),a.tolist(),b.tolist())) for a,b in ((s1,s2),(s1,s3),(s2,s3))]
        if ref is None: ref=v
        ok&=v==ref
    return bool(ok),bool(unif)
def share(c,q,eta,p,n,rng,codeword=None):
    """deliver n codewords to one receiver, qubit by qubit; returns dealer's data bits, receiver's data bits, success flag, qubits sent"""
    b,T,M=c['b'],c['T'],2**c['k']; eff=tables(c['k'],c['r'],c['cols'],c['mode']); mine=np.zeros(n,int); his=np.zeros(n,int); done=np.zeros(n,bool); sent=0; todo=np.arange(n)
    for _ in range(T):
        if not todo.size: break
        need=todo.size*b; cnt=rng.negative_binomial(need,eta*(1-p)**2)+need; sent+=int(cnt)      # qubits sent until `need` arrive with both sides in the data basis
        flip=(rng.random((todo.size,b))<q).astype(int); e=(flip<<np.arange(b)).sum(1)
        if codeword is None:
            a=rng.integers(0,1<<b,todo.size); t=syndrome(a,c); s=a^L(t,c); got=(a^e)^L(t,c)      # receiver uses the announced t
        else: s=codeword[todo]; got=s^e                                                         # share 3: every lost position is simply sent again
        assert (syndrome(s,c)==0).all(); x=eff[syndrome(got,c)<<c['k']]                          # correction, or -1, depends on the syndrome alone
        good=tables(c['k'],c['r'],c['cols'],c['mode'])[got]>=0; data=tables(c['k'],c['r'],c['cols'],c['mode'])[got]
        i=todo[good]; mine[i]=s[good]&(M-1); his[i]=data[good]; done[i]=True; todo=todo[~good]
        if codeword is None: mine[todo]=s[~good]&(M-1)
    return mine,his,done,sent
def scheme(im,c,q,eta,p,rng):
    idx,rec=levels(c['k']); d=idx[im].ravel(); n=d.size
    m1,h1,o1,n1=share(c,q,eta,p,n,rng); m2,h2,o2,n2=share(c,q,eta,p,n,rng)
    s3=encode(d,c)^encode(m1,c)^encode(m2,c); _,h3,o3,n3=share(c,q,eta,p,n,rng,s3)
    out=np.full(n,np.nan); g=o1&o2&o3; out[g]=rec[(h1^h2^h3)[g]]; return fill(out.reshape(im.shape)),(n1+n2+n3)/3/n
def job(a):
    i,B,km,c,q=a; im=getim('us',i); rng=np.random.default_rng([77,km,B]+list(map(ord,i))); p=(2048/(B*PX))**.5
    x,n=scheme(im,c,q,10**(-.02*km),p,rng); return B,km,float(((x-im)**2).mean()),n,ssim(im,x)
def lt_cost(c,eta,B=12): e,z=basis_eff(B); return (c['C']/e+z)/eta     # test qubits can be lost too
if __name__=='__main__':
    out={}; small=dict(k=3,r=2,b=5,cols=[3,1,2]); out['exact']=dict(two_share_view_independent=exact(small)[0],codeword_independent_of_syndrome=exact(small)[1]); print(out)
    assert all(out['exact'].values())
    F=json.load(open(os.path.join(RES,'final.json'))); test=json.load(open(os.path.join(RES,'tumour_results.json')))['test']
    J=[(i,B,km,F['plans'][f'worst|{B}'],F['q']['worst']) for B,km in ((10,0),(10,10),(10,20),(16,10)) for i in test[:50]]
    with Pool(6) as p: Lb=dict(zip(D2,p.map(lib,D2.values()))); R=p.map(job,J,chunksize=4)
    A={}
    for B,km,e,n,s in R: A.setdefault((B,km),[]).append((e,n,s))
    out['simulation']={f'{B}|{km}':dict(psnr=float(10*np.log10(65025/np.mean([x[0] for x in v]))),qubits=float(np.mean([x[1] for x in v])),formula=F['plans'][f'worst|{B}']['C']/basis_eff(B)[0]/10**(-.02*km),ssim=float(np.mean([x[2] for x in v]))) for (B,km),v in A.items()}
    for k,v in out['simulation'].items(): print(k,v)
    out['cost']={}
    for w in D2:
        for km in KM:
            eta=10**(-.02*km); r=[min((lt_cost(c,eta) for c in Lb[w] if 10*np.log10(65025/c['D'])>=t),default=None) for t in (40,50)]; o=F['loss'][f'{w}|{km}']; out['cost'][f'{w}|{km}']=r; print(w,km,'loss-tolerant %.1f / %.1f'%tuple(r),'| whole-block %.1f / %.1f | QKD compressed %.1f raw %.1f'%tuple(o))
    json.dump(out,open(os.path.join(RES,'loss_tolerant.json'),'w'),indent=1)
