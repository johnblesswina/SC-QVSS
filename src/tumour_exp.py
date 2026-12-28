"""Tumour-region test on BUS-BRA. Settings chosen on 100 tuning patients (exact expected error),
then fixed and simulated once on 200 different patients."""
import csv, itertools, json, os
from multiprocessing import Pool
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from common import salient, DEV, RES, send, mapcost
from planner import *
ROOT=os.path.join(RES,'../data/busbra/BUSBRA'); BUD=(12,16); N=32; FG=np.round(np.arange(.05,1.0,.05),2)
def patients():
    first={}
    for r in csv.DictReader(open(os.path.join(ROOT,'bus_data.csv'))): first.setdefault(int(r['Case']),r['ID'])
    ids=[first[c] for c in sorted(first)]; p=np.random.default_rng(2026).permutation(len(ids)); ids=[ids[i] for i in p]
    s=int(os.environ.get('TEST_START',100)); return ids[:100],ids[s:s+200]     # 300: confirmation patients
def load(i):
    im=Image.open(f'{ROOT}/Images/{i}.png').convert('L').resize((256,256),Image.LANCZOS)
    mk=Image.open(f"{ROOT}/Masks/{i.replace('bus','mask',1)}.png").convert('L').resize((256,256),Image.NEAREST)
    return np.array(im).astype(int),np.array(mk)>127
blk=lambda a:a.reshape(N,8,N,8)
up=lambda m:np.kron(m,np.ones((8,8),int)).astype(bool)
def detect(im,s,cw,cy,frac):
    """dark, roughly central blocks: smoothing + one threshold"""
    g=blk(gaussian_filter(im.astype(float),s)).mean((1,3)); y,x=(np.mgrid[:N,:N]+.5)/N
    z=(g.mean()-g)/(g.std()+1e-9)-((x-.5)**2+(y-cy)**2)/(2*cw*cw)
    m=np.zeros(N*N,bool); m[np.argsort(-z.ravel(),kind='stable')[:int(round(frac*N*N))]]=1; return m.reshape(N,N)
def fkey(f): return float(FG[min(np.searchsorted(FG,f-1e-9),len(FG)-1)])     # round up
def plan(dev):
    lib=library(DEV[dev]); mc=mapcost(lib); P={}
    for B in BUD:
        P[B,'uniform']=plan_uniform(lib,B); P[B,'mix']=plan_pair(lib,B-mc,.25,1)
        for w in (3,10,30):
            for f in FG: P[B,w,float(f)]=plan_pair(lib,B-mc,float(f),w)
    return P,mc
db=lambda new,old:10*np.log10(np.maximum(old,1e-9)/np.maximum(new,1e-9))
def expected(plans,w,B,stats):
    """stats: per image (protected fraction, tumour coverage) -> per device (ROI gain, whole change) vs mix"""
    o=[]
    for d,(P,_) in plans.items():
        h,l=P[B,'mix']; mix=.25*h['D']+.75*l['D']; r=[];a=[]
        for f,c in stats:
            h,l=P[B,w,fkey(f)]; r.append(c*h['D']+(1-c)*l['D']); a.append(f*h['D']+(1-f)*l['D'])
        o.append((db(np.mean(r),mix),db(np.mean(a),mix)))
    o=np.array(o); return int(((o[:,0]>=3)&(o[:,1]>=-1)).sum()),float(np.minimum(o[:,0],10).mean()),o.round(1).tolist()
def test_job(a):
    n,i,plans,cfg=a; im,mk=load(i); rows=[]; rng=np.random.default_rng([2027,n])
    M=dict(expert=blk(mk).any((1,3)),saliency=salient(im)[1].reshape(N,N),darkness=detect(im,*cfg['det']))
    rnd=rng.permutation(np.arange(N*N)<N*N//4).reshape(N,N)
    for d,(P,mc) in plans.items():
        for B in BUD:
            S={'uniform':[(np.ones_like(mk),P[B,'uniform'])],'mix':[(up(rnd),P[B,'mix'][0]),(~up(rnd),P[B,'mix'][1])]}
            for k,m in M.items():
                h,l=P[B,cfg['w_'+k],fkey(m.mean())]; S[k]=[(up(m),h),(~up(m),l)]
            for k,al in S.items():
                o,c=send(im,[x for x in al if x[0].any()],DEV[d],rng); e=(o-im)**2
                rows.append((d,B,k,n,e[mk].mean(),e.mean(),c+(0 if k=='uniform' else mc)))
    cov={k:(float(m.mean()),float(up(m)[mk].mean())) for k,m in M.items()}
    return rows,cov
def main(tag=''):
    tune,test=patients()
    with Pool(6) as p:
        plans=dict(zip(DEV,p.map(plan,DEV))); T=p.map(load,tune)
        cfg={}; best=max(((w,)+expected(plans,w,12,[(m.mean(),1.) for m in (blk(k).any((1,3)) for _,k in T)]) for w in (3,10,30)),key=lambda t:t[1:3]); cfg['w_expert']=best[0]; print('tuning expert: w,passes,gain',best[:3])
        S=[(m.mean(),up(m)[k].mean()) for (im,k) in T for m in [salient(im)[1].reshape(N,N)]]
        best=max(((w,)+expected(plans,w,12,S) for w in (3,10,30)),key=lambda t:t[1:3]); cfg['w_saliency']=best[0]; print('tuning saliency:',best[:3])
        c=None
        for g in itertools.product((4,8,12),(.15,.2,.3,.5),(.35,.45,.5),(.15,.25,.35,.45)):
            S=[(m.mean(),up(m)[k].mean()) for im,k in T for m in [detect(im,*g)]]
            for w in (3,10,30):
                r=expected(plans,w,12,S)
                if c is None or r[:2]>c[0][:2]: c=(r,g,w,np.mean([s[1] for s in S]))
        cfg['det'],cfg['w_darkness']=c[1],c[2]; print('tuning darkness: (sigma,centre width,centre y,fraction)',c[1],'w',c[2],'passes',c[0][0],'coverage',round(c[3],2))
        out=p.map(test_job,[(n,i,plans,cfg) for n,i in enumerate(test)],chunksize=4)
    R=[r for o,_ in out for r in o]; json.dump(dict(cfg=cfg,tune=tune,test=test,rows=R,cov=[c for _,c in out]),open(os.path.join(RES,f'tumour_results{tag}.json'),'w'))
    print('\nTEST, 200 new patients'); tf=[load(i)[1].mean() for i in test]; print(f'tumour area: median {np.median(tf):.0%} of image')
    for k in ('expert','saliency','darkness'):
        v=np.array([c[k] for _,c in out]); print(f'{k:9s} protects {v[:,0].mean():.0%} of image, covers {v[:,1].mean():.0%} of tumour (median {np.median(v[:,1]):.0%})')
    A={}
    for d,B,k,n,r,a,c in R: A.setdefault((d,B,k),{})[n]=(r,a,c)
    A={k:np.array([v[n] for n in sorted(v)]) for k,v in A.items()}; bs=np.random.default_rng(1).integers(0,200,(1000,200))
    for B in BUD:
        for riv in ('uniform','mix'):
            for k in ('expert','saliency','darkness'):
                n=0;t=[]
                for d in sorted(DEV,key=DEV.get):
                    x,y=A[d,B,k],A[d,B,riv]; r=db(x[:,0].mean(),y[:,0].mean()); a=db(x[:,1].mean(),y[:,1].mean())
                    lo,hi=np.percentile(db(x[bs,0].mean(1),y[bs,0].mean(1)),[2.5,97.5]); ok=r>=3 and a>=-1; n+=ok
                    t.append(f"{d[4:8]} {r:+.1f}[{lo:.1f},{hi:.1f}]/{a:+.1f}{'*' if ok else ''}")
                print(f'B={B} {k:9s} vs {riv:7s} {n}/6  '+'  '.join(t))
    print('max mean cost',{B:round(max(v[:,2].mean() for (d,b,k),v in A.items() if b==B),2) for B in BUD})
if __name__=='__main__': main()
