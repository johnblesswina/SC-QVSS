"""Classical work of SC-QVSS: exact XOR counts per pixel and run time against image size (one thread, numpy, one attempt per
codeword). Images are processed 4,096 pixels at a time. Random bits, quantum operations and communication are not timed. Writes complexity.json; times depend on the computer."""
import json, os, platform, time
import numpy as np
from common import RES
U=np.uint16
def checks(v,c):               # r check bits of the data part
    s=np.zeros_like(v)
    for i,h in enumerate(c['cols']): s^=(v>>U(i)&U(1))*U(h)
    return s
syn=lambda v,c:checks(v,c)^(v>>U(c['k']))
def dealer(d,a1,a2,c):
    k=U(c['k']); t1,t2=syn(a1,c),syn(a2,c); s1,s2=a1^(t1<<k),a2^(t2<<k); x=d|(checks(d,c)<<k); return t1,t2,x^s1^s2
def receiver(a,t,c): s=a^(t<<U(c['k'])); return s,bool((syn(s,c)==0).all())
def combine(s1,s2,s3,c): return (s1^s2^s3)&U(2**c['k']-1)
def xors(c):                   # w = ones in the data part of the parity-check matrix
    w=sum(bin(h).count('1') for h in c['cols']); k,r,b=c['k'],c['r'],c['b']
    return dict(dealer=2*(w+r)+(w-r)+2*b,receiver=w+r,combine=2*k)
BL=4096
def tiles(f,*v):              # apply f to 4,096 pixels at a time
    for i in range(0,v[0].size,BL): f(*(x[i:i+BL] for x in v))
def med(f,reps):
    e=time.perf_counter()+.4          # warm up, so that the processor reaches its normal speed
    while time.perf_counter()<e: f()
    t=[]
    for _ in range(reps): s=time.perf_counter(); f(); t.append(time.perf_counter()-s)
    return 1e3*float(np.median(t))
if __name__=='__main__':
    P=json.load(open(os.path.join(RES,'final.json')))['plans']; rng=np.random.default_rng(5); S=(256,512,1024,2048); out={'machine':platform.machine(),'sizes':S}
    for name in ('worst|12','worst|20'):
        c=P[name]; T={'dealer':[],'receiver':[],'combine':[]}
        for n in S:
            d=rng.integers(0,2**c['k'],n*n,dtype=U); a1,a2=(rng.integers(0,2**c['b'],n*n,dtype=U) for _ in '12')
            t1,t2,s3=dealer(d,a1,a2,c); (s1,o1),(s2,o2)=receiver(a1,t1,c),receiver(a2,t2,c); assert o1 and o2 and (syn(s3,c)==0).all() and (combine(s1,s2,s3,c)==d).all()
            q=201 if n<1024 else 41 if n<2048 else 21
            T['dealer'].append(med(lambda:tiles(lambda *v:dealer(*v,c),d,a1,a2),q)); T['receiver'].append(med(lambda:tiles(lambda *v:receiver(*v,c),a1,t1),q)); T['combine'].append(med(lambda:tiles(lambda *v:combine(*v,c),s1,s2,s3),q))
        out[name]=dict(k=c['k'],r=c['r'],b=c['b'],xors=xors(c),attempts=c['C']/c['b'],ms=T,exponent={p:float(np.polyfit(np.log([n*n for n in S]),np.log(v),1)[0]) for p,v in T.items()})
        print(name,out[name])
    json.dump(out,open(os.path.join(RES,'complexity.json'),'w'),indent=1)
