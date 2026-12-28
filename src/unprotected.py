"""Unprotected bitwise XOR sharing (one qubit per bit per share, as in published n-qubit parity schemes, 8 bit planes)."""
import json,os
import numpy as np
from multiprocessing import Pool
from common import DEV,RES
from pershare import send
C=dict(k=8,r=0,b=8,cols=[0]*8,mode='detect',T=1)
def job(a):
    from tumour_exp import load
    n,i=a; im,_=load(i); return [float(((send(im,[(np.ones(im.shape,bool),C)],DEV[d],np.random.default_rng([9,n]))[0]-im)**2).mean()) for d in DEV]
if __name__=='__main__':
    t=json.load(open(os.path.join(RES,'tumour_results.json')))['test']
    with Pool(6) as p: m=np.mean(p.map(job,list(enumerate(t))),0)
    o={d:float(10*np.log10(65025/x)) for d,x in zip(DEV,m)}; json.dump(o,open(os.path.join(RES,'unprotected.json'),'w')); print({k:round(v,1) for k,v in o.items()})
