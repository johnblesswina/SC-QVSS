"""Image-level results: secret, shares, partial and full recovery, SSIM of every method, share statistics.
Uses the plans, budgets and noise of final_exp.py; writes visuals.json and visuals.npz for figures.py."""
import json, os
from multiprocessing import Pool
import numpy as np
from skimage.metrics import structural_similarity
from common import DEV, IMG, RES, load as loadn
from planner import levels, tables
from pershare import q1_of
from final_exp import BUD, D2, bits_for, lib, direct_cost
from qkd_compare import qkd_qubits, jp2, PX
from semantic import llbits
RAW=dict(k=8,r=0,b=8,cols=[0]*8,mode='detect',T=1)
db=lambda e:None if e==0 else float(10*np.log10(65025/e))
ssim=lambda a,b:float(structural_similarity(a.astype(float),b.astype(float),data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
def encode(d,c):          # systematic codeword: data bits, then check bits
    s=np.zeros_like(d)
    for i in range(c['k']): s=s^np.where(d>>i&1,c['cols'][i],0)
    return d|s<<c['k']
def fill(out):            # same median filling as pershare.send
    bad=np.isnan(out)
    if bad.any():
        P=np.pad(out,2,constant_values=np.nan); y,x=np.where(bad)
        N=np.stack([P[y+2+a,x+2+c] for a in range(-2,3) for c in range(-2,3)]); N[:,np.isnan(N).all(0)]=128
        out[bad]=np.nanmedian(N,0)
    return out
def protocol(im,c,q,rng):
    """the direct protocol with explicit shares: draw masks, send, check each share, combine"""
    idx,rec=levels(c['k']); eff=tables(c['k'],c['r'],c['cols'],c['mode']); d=idx[im].ravel(); M=2**c['k']
    s1,s2=(encode(rng.integers(0,M,d.size),c) for _ in range(2)); s3=encode(d,c)^s1^s2; got=[]; good=np.ones(d.size,bool)
    assert all((tables(c['k'],c['r'],c['cols'],'detect')[s]==(s&(M-1))).all() for s in (s1,s2,s3))    # every share is a codeword
    for s in (s1,s2,s3):
        r=np.zeros(d.size,int); todo=np.arange(d.size)
        for _ in range(c['T']):
            if not todo.size: break
            e=((rng.random((todo.size,c['b']))<q)<<np.arange(c['b'])).sum(1); x=eff[e]; ok=x>=0; r[todo[ok]]=(s[todo[ok]]&(M-1))^x[ok]; todo=todo[~ok]
        good[todo]=False; got.append(r)
    f=lambda v:rec[v].reshape(im.shape); out=np.full(d.size,np.nan); out[good]=rec[(got[0]^got[1]^got[2])[good]]
    return [f(g) for g in got],{'12':f(got[0]^got[1]),'13':f(got[0]^got[2]),'23':f(got[1]^got[2])},fill(out.reshape(im.shape))
def stats(a):             # 8-bit image: entropy, chi-square against uniform, neighbour correlation
    v=np.bincount(a.astype(int).ravel(),minlength=256); p=v[v>0]/a.size; r=lambda x,y:float(np.corrcoef(x.ravel(),y.ravel())[0,1])
    return [float(-(p*np.log2(p)).sum()),float(((v-a.size/256)**2/(a.size/256)).sum()),r(a[:,:-1],a[:,1:]),r(a[:-1],a[1:]),r(a[:-1,:-1],a[1:,1:])]
def getim(kind,i):
    if kind=='nat': return loadn(IMG[i])
    from tumour_exp import load
    return load(i)[0]
def recover(im,w,B,plans,grid,ll,rng):
    q=q1_of(DEV[D2[w]]); b=bits_for(B,None,grid[w]); k=min(8,int(b)); st=2**(8-k)
    return dict(direct=protocol(im,plans[w,B],q,rng)[2],qkd_jp2=im if ll<=b else jp2(im,b*PX)[0],qkd_raw=(im//st)*st+(st-1)/2)
def job(a):
    kind,i,plans,grid=a; im=getim(kind,i); ll=llbits(im); rng=np.random.default_rng([31]+list(map(ord,i))); o=[]
    for w in D2:
        for B in BUD: o+=[(kind,w,B,m,float(((x-im)**2).mean()),ssim(im,x)) for m,x in recover(im,w,B,plans,grid,ll,rng).items()]
        x=protocol(im,RAW,q1_of(DEV[D2[w]]),rng)[2]; o.append((kind,w,8,'unprotected',float(((x-im)**2).mean()),ssim(im,x)))
    c=max((p for p in plans.values() if p['k']==8),key=lambda p:p['b']); sh,pairs,_=protocol(im,c,0.,rng); X=sh+list(pairs.values())
    st=[stats(im)]+[stats(s) for s in X]; cc=[abs(float(np.corrcoef(im.ravel(),s.ravel())[0,1])) for s in X]
    return o,(kind,st,cc,[ssim(im,s) for s in X])
if __name__=='__main__':
    F=json.load(open(os.path.join(RES,'final.json'))); test=json.load(open(os.path.join(RES,'tumour_results.json')))['test']
    bg=[.1,.25,.5,1,1.5,2,3,4,5,6,8,10,12]; plans={(k.split('|')[0],int(k.split('|')[1])):c for k,c in F['plans'].items()}
    with Pool(6) as p:
        g=p.starmap(qkd_qubits,[(b*PX,F['q'][w]) for w in D2 for b in bg]); grid={w:[(b,g[i*len(bg)+j]/PX) for j,b in enumerate(bg)] for i,w in enumerate(D2)}
        J=p.map(job,[('us',i,plans,grid) for i in test]+[('nat',i,plans,grid) for i in sorted(IMG)],chunksize=4)
    A={}
    for o,_ in J:
        for k,w,B,m,e,s in o: A.setdefault(f'{k}|{w}|{B}|{m}',[]).append((e,s))
    out={'curves':{k:dict(psnr=db(np.mean([x[0] for x in v])),ssim=float(np.mean([x[1] for x in v])),ssim_min=float(min(x[1] for x in v))) for k,v in A.items()}}
    # the explicit-share run must agree with final_exp.py, which simulates errors only
    dif=[abs(out['curves'][k]['psnr']-v['psnr']) for k,v in F['curves'].items() if v['psnr'] is not None and out['curves'][k]['psnr'] is not None and k.startswith('us') and k.split('|')[3]=='direct' and v['psnr']<60]
    out['max_psnr_difference_from_final']=max(dif); print('largest PSNR difference from final_exp (direct, below 60 dB):',round(max(dif),2))
    for w in D2:
        for m in ('direct','qkd_raw','qkd_jp2'): print(w,m,'  '.join(f"{B}:{out['curves'][f'us|{w}|{B}|{m}']['ssim']:.4f}" for B in BUD))
        print(w,'unprotected',out['curves'][f'us|{w}|8|unprotected'])
    names=['image','share1','share2','share3','shares12','shares13','shares23']
    for kind in ('us','nat'):
        S=np.array([x[1] for _,x in J if x[0]==kind]); C=np.array([x[2] for _,x in J if x[0]==kind]); Z=np.array([x[3] for _,x in J if x[0]==kind])
        out['stats_'+kind]={n:dict(entropy=float(S[:,j,0].mean()),chi2=float(S[:,j,1].mean()),chi2_pass=float((S[:,j,1]<293.25).mean()),corr=[float(S[:,j,2+t].mean()) for t in range(3)],corr_absmax=float(abs(S[:,j,2:]).max()),corr_with_image=None if j==0 else float(C[:,j-1].mean()),corr_with_image_max=None if j==0 else float(C[:,j-1].max()),ssim=None if j==0 else float(Z[:,j-1].mean())) for j,n in enumerate(names)}
        for n,v in out['stats_'+kind].items(): print(kind,n,{k:np.round(x,4).tolist() for k,x in v.items() if x is not None})
    # images for the figures: patient whose tumour area is closest to the group median (rule fixed in code), and all general images
    from tumour_exp import load
    ar=np.array([load(i)[1].mean() for i in test]); order=np.argsort(abs(ar-np.median(ar)),kind='stable'); pick=[test[j] for j in order[:4]]; out['example_patients']=pick
    N={}
    for kind,i in [('us',i) for i in pick]+[('nat',i) for i in sorted(IMG)]:
        im=getim(kind,i); ll=llbits(im); rng=np.random.default_rng([32]+list(map(ord,i))); N[f'{i}|im']=im
        if kind=='us': N[f'{i}|mask']=load(i)[1]
        for w in D2:
            for B in (4,8,12):
                for m,x in recover(im,w,B,plans,grid,ll,rng).items(): N[f'{i}|{w}|{B}|{m}']=x
            N[f'{i}|{w}|8|unprotected']=protocol(im,RAW,q1_of(DEV[D2[w]]),rng)[2]
        c=max((plans['worst',B] for B in BUD if plans['worst',B]['k']==8),key=lambda p:-p['C']); sh,pr,x=protocol(im,c,q1_of(DEV[D2['worst']]),rng)
        for t,s in list(zip(('s1','s2','s3'),sh))+[('p'+k,v) for k,v in pr.items()]+[('all',x)]: N[f'{i}|{t}']=s
        out['walk_plan']={k:c[k] for k in ('k','r','mode','T','C')}; out['walk_budget']=[B for B in BUD if plans['worst',B]==c]
    np.savez_compressed(os.path.join(RES,'visuals.npz'),**N); json.dump(out,open(os.path.join(RES,'visuals.json'),'w'),indent=1); print(out['walk_plan'],out['walk_budget'],pick)
