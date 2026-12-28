"""A: our direct protocol vs BB84 keys + classical one-time-pad shares, per share per pixel.
B: if QKD key bits are scarce, does region protection still help? Rival: uniform JPEG 2000."""
import io, json, os, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image
from pershare import library, q1_of
from common import DEV, RES
h=lambda x:0. if x<=0 else 1. if x>=.5 else float(-x*np.log2(x)-(1-x)*np.log2(1-x))
PX=65536
def qkd_qubits(bits,Q,eps=1e-10):
    """fewest qubits sent for `bits` secret bits: biased-basis BB84, sifting loss, error correction 1.16h(Q),
    finite-key penalty after Tomamichel et al. 2012"""
    def key(N,p):
        n=N*(1-p)**2; k=N*p*p
        if k<50: return -1
        mu=np.sqrt((n+k)/(n*k)*(k+1)/k*np.log(2/eps)); return n*(1-h(Q+mu)-1.16*h(Q))-np.log2(2/(eps**2*1e-10))
    best=np.inf
    for p in np.geomspace(.01,.4,60):
        lo,hi=bits,bits*1000
        if key(hi,p)<bits: continue
        while hi/lo>1.0005:
            m=(lo*hi)**.5
            if key(m,p)>=bits: hi=m
            else: lo=m
        best=min(best,hi)
    return best
def ours(q1):       # cheapest plan reaching 50 / 60 dB, ideal decoys and quantum memory granted for free
    lib=library((1-(1-2*q1)**3)/2,trials=60)
    return {t:min((c['C'] for c in lib if 10*np.log10(65025/c['D'])>=t),default=None) for t in (50,60)}
def jp2(im,bits):
    b=io.BytesIO(); Image.fromarray(im.astype(np.uint8)).save(b,'JPEG2000',irreversible=True,quality_mode='rates',quality_layers=[max(1.,im.size*8/bits)],no_jp2=True)
    n=len(b.getvalue())*8; b.seek(0); return np.array(Image.open(b)).astype(int),n
def ent(v):
    c=np.unique(v,return_counts=True)[1]; p=c/c.sum(); return float(-(c*np.log2(p)).sum())+16*c.size   # table cost
def region(im,m,bits):
    """JPEG2000 base + entropy-coded quantised residual inside the region; background may lose <=1 dB overall"""
    ref,_=jp2(im,bits); e0=((ref-im)**2).mean(); best=(ref,None)
    bestr=((ref-im)[m]**2).mean()
    for frac in (.95,.9,.85,.8,.75,.7,.6,.5):
        base,n=jp2(im,bits*frac-1280)
        for s in (1,3,5,7,9,13):
            r=np.round((im-base)[m]/s).astype(int)
            if n+1280+ent(r)<=bits:
                o=base.copy(); o[m]=np.clip(base[m]+r*s,0,255); a=((o-im)**2).mean()
                if a<=e0*10**.1 and ((o-im)[m]**2).mean()<bestr: bestr=((o-im)[m]**2).mean(); best=(o,(frac,s))
                break
    return best
def job(a):
    from tumour_exp import load,detect,up
    i=a; im,mk=load(i); D=up(detect(im,4,.15,.35,.25)); E=up(mk.reshape(32,8,32,8).any((1,3))); R=up(np.random.default_rng(int(i[4:8])).permutation(1024).reshape(32,32)<256); o=[]
    ll=io.BytesIO(); Image.fromarray(im.astype(np.uint8)).save(ll,'JPEG2000',irreversible=False,no_jp2=True)
    for bpp in (.5,1,2,3):
        B=bpp*PX; u,_=jp2(im,B); row={'uniform':u}
        for k,m in (('detector',D),('expert',E),('random',R)): row[k]=region(im,m,B)[0]
        o+=[(bpp,k,float(((x-im)[mk]**2).mean()),float(((x-im)**2).mean())) for k,x in row.items()]
    return o,len(ll.getvalue())*8/PX
if __name__=='__main__':
    out={}; Q1={d:q1_of(q) for d,q in sorted(DEV.items(),key=lambda t:t[1])}; sw=[.002,.02,.03,.05,.07]
    test=json.load(open(os.path.join(RES,'tumour_results.json')))['test']
    with Pool(6) as p:
        O=p.map(ours,list(Q1.values())+sw,chunksize=1); J=p.map(job,test,chunksize=4)
    print('A. qubits per pixel per share'); 
    for n,q,o in zip(list(Q1)+['sweep']*len(sw),list(Q1.values())+sw,O):
        k=qkd_qubits(8*PX,q)/PX; out[f'{n}|{q:.4f}']=dict(qkd_lossless=k,ours=o)
        print(f"  {n:14s} qubit error {q:.2%}: QKD lossless {k:6.2f} | ours for 50 dB {o[50] and round(o[50],2)}, 60 dB {o[60] and round(o[60],2)}")
    ll=np.mean([x for _,x in J]); q=max(Q1.values()); c=qkd_qubits(ll*PX,q)/PX; a=qkd_qubits(256,q)
    print(f'  lossless JPEG2000 {ll:.2f} bits/pixel -> QKD {c:.2f} qubits/pixel (worst device); 256-bit AES key: {a:.0f} qubits for the whole image')
    out.update(lossless_bpp=ll,qkd_after_lossless=c,aes_key_qubits=a)
    print('B. scarce key bits, 200 test patients: tumour gain [95% CI] / whole change vs uniform JPEG2000')
    A={}
    for n,(o,_) in enumerate(J):
        for b,k,t,w in o: A.setdefault((b,k),[]).append((t,w))
    A={k:np.array(v) for k,v in A.items()}; bs=np.random.default_rng(1).integers(0,len(test),(1000,len(test))); db=lambda x,y:10*np.log10(y/x)
    for b in (.5,1,2,3):
        U=A[b,'uniform']; print(f"  {b} key bits/pixel ({qkd_qubits(b*PX,q)/PX:.2f} qubits): uniform tumour {10*np.log10(65025/U[:,0].mean()):.1f} whole {10*np.log10(65025/U[:,1].mean()):.1f} dB")
        for k in ('detector','expert','random'):
            x=A[b,k]; g=db(x[:,0].mean(),U[:,0].mean()); w=db(x[:,1].mean(),U[:,1].mean()); ci=np.percentile(db(x[bs,0].mean(1),U[bs,0].mean(1)),[2.5,97.5])
            out[f'B|{b}|{k}']=dict(gain=g,whole=w,ci=ci.tolist()); print(f"     {k:9s} {g:+.1f} [{ci[0]:.1f},{ci[1]:.1f}] / {w:+.1f}{'  PASS' if g>=3 and w>=-1 else ''}")
    json.dump(out,open(os.path.join(RES,'qkd_compare.json'),'w'),indent=1)
