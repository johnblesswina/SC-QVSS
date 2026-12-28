"""Shared settings, image loading, saliency blocks and the check-after-combining sender."""
import json, os
import numpy as np
import skimage
from PIL import Image
from planner import levels, tables
HERE=os.path.dirname(os.path.abspath(__file__)); RES=os.path.join(HERE,'..',os.environ.get('RESULTS_DIR','results'))
SK=os.path.join(os.path.dirname(skimage.__file__),'data')
IMG={n:os.path.join(SK,n+e) for n,e in dict(camera='.png',coins='.png',moon='.png',astronaut='.png',brick='.png',cell='.png',microaneurysms='.png',retina='.jpg').items()}
def load(p): return np.array(Image.open(p).convert('L').resize((256,256),Image.LANCZOS)).astype(int)
def salient(im,frac=.25,bs=8):
    """top `frac` 8x8 blocks by spectral-residual saliency x local contrast"""
    F=np.fft.fft2(im); L=np.log(abs(F)+1e-9)
    from scipy.ndimage import uniform_filter, gaussian_filter
    s=gaussian_filter(abs(np.fft.ifft2(np.exp(L-uniform_filter(L,3)+1j*np.angle(F))))**2,3)
    n=im.shape[0]//bs; blk=lambda a:a.reshape(n,bs,n,bs)
    z=blk(s).mean((1,3))*(1+blk(im.astype(float)).std((1,3))); m=np.zeros(n*n,bool)
    m[np.argsort(-z.ravel(),kind='stable')[:int(frac*n*n)]]=1
    return np.kron(m.reshape(n,n),np.ones((bs,bs),int)).astype(bool), m
DEV={k:v['mean'] for k,v in json.load(open(os.path.join(RES,'device_noise.json'))).items()}
def mapcost(lib):   # region map: 1 bit per 64 px, strongest code sent up to 8 times
    c=min((c for c in lib if c['k']==8 and c['T']==8),key=lambda c:c['D'],default=lib[-1]); return c['C']/c['k']/64
def send(im,alloc,q,rng):
    out=np.full(im.shape,np.nan); used=0
    for mask,c in alloc:
        idx,rec=levels(c['k']); d=idx[im[mask]]; eff=tables(c['k'],c['r'],c['cols'],c['mode']); res=np.full(d.size,np.nan); todo=np.arange(d.size)
        for _ in range(c['T']):
            if not todo.size: break
            e=((rng.random((todo.size,c['b']))<q)<<np.arange(c['b'])).sum(1); used+=c['b']*todo.size
            x=eff[e]; ok=x>=0; res[todo[ok]]=rec[d[todo[ok]]^x[ok]]; todo=todo[~ok]
        out[mask]=res
    bad=np.isnan(out)
    if bad.any():
        P=np.pad(out,2,constant_values=np.nan); y,x=np.where(bad)
        N=np.stack([P[y+2+a,x+2+c] for a in range(-2,3) for c in range(-2,3)]); N[:,np.isnan(N).all(0)]=128
        out[bad]=np.nanmedian(N,0)
    return out,used/im.size
