"""Masked semantic shares: pixel = 81a + 9b + r with a in 0..3 and b, r in 0..8, each shared additively
with fresh uniform masks, and the QKD cost of each representation (Supplementary Table S5)."""
import io, json, os
from multiprocessing import Pool
import numpy as np
from PIL import Image
from common import DEV, RES
from pershare import q1_of
from qkd_compare import qkd_qubits, jp2, PX
M=(4,9,9)
def split(v): return v//81,(v//9)%9,v%9
def share(v,rng):
    x=split(v); a,b=[[rng.integers(0,q,v.shape) for q in M] for _ in range(2)]
    return a,b,[(s-i-j)%q for s,i,j,q in zip(x,a,b,M)]
def combine(a,b,c): x=[(i+j+k)%q for i,j,k,q in zip(a,b,c,M)]; return 81*x[0]+9*x[1]+x[2]
def psnr(a,b): m=((a-b)**2).mean(); return 99. if m==0 else float(10*np.log10(65025/m))
def llbits(a):
    b=io.BytesIO(); Image.fromarray(a.astype(np.uint8)).save(b,'JPEG2000',irreversible=False,no_jp2=True); return len(b.getvalue())*8/PX
def job(i):
    from tumour_exp import load
    im,_=load(i); c=np.minimum(np.round(im/9),28).astype(int); b=llbits(c)
    return b,psnr(im,9*c),psnr(im,jp2(im,b*PX)[0]),llbits(im)
if __name__=='__main__':
    v=np.repeat(np.arange(256),40); assert (combine(*share(v,np.random.default_rng(3)))==v).all()
    assert all(sorted((a,(x-a-b)%q) for a in range(q) for b in range(q))==sorted((a,(-a-b)%q) for a in range(q) for b in range(q)) for q in M for x in range(q))
    print('exact recovery and two-share secrecy: OK')
    test=json.load(open(os.path.join(RES,'tumour_results.json')))['test']
    with Pool(6) as p: b,s,j,ll=np.mean(p.map(job,test,chunksize=4),0)
    Q=max(q1_of(q) for q in DEV.values()); c=lambda k:qkd_qubits(k*PX,Q)/PX
    T=[('semantic layer, compressed',b,s),('JPEG 2000, lossy',b,j),('JPEG 2000, lossless',ll,None),('uncompressed pixels',8,None),('semantic layer and remainder',2+2*np.log2(9),None)]
    out=[dict(name=n,key_bits=float(k),qubits=c(k),psnr=None if p is None else float(p)) for n,k,p in T]
    for o in out: print(f"{o['name']:30s} {o['key_bits']:.2f} key bits  {o['qubits']:.2f} qubits  {'exact' if o['psnr'] is None else round(o['psnr'],1)}")
    json.dump(out,open(os.path.join(RES,'semantic.json'),'w'),indent=1)
