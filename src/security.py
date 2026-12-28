import json, os, secrets
import numpy as np
from scipy.stats import binom, rankdata
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
from pershare import library, q1_of, tables
from common import DEV, RES
out={}; rng=np.random.default_rng(11)
# 1. secrecy of codeword shares: exact enumeration on a small linear code (k=3,r=2)
k,r,cols=3,2,[3,1,2]
W=[d|((cols[0]*(d&1)^cols[1]*(d>>1&1)^cols[2]*(d>>2&1))<<k) for d in range(8)]
views={x:{p:sorted((s[p[0]],s[p[1]]) for a in W for b in W for s in [(a,b,x^a^b)]) for p in ((0,1),(0,2),(1,2))} for x in W}
out['two_share_views_identical_for_all_secrets']=all(views[x]==views[W[0]] for x in W); out['third_share_always_codeword']=all(x^a^b in W for x in W for a in W for b in W)
# 2. decoys on Aer: state prep -> optional attack -> noisy channel -> basis measurement
def noise(e):       # single-qubit error e split between channel and readout
    m=NoiseModel(); m.add_all_qubit_quantum_error(depolarizing_error(e,1),['id']); m.add_all_qubit_readout_error(ReadoutError([[1-e/2,e/2],[e/2,1-e/2]]),[0]); return m
def decoy(basis,bit,attack,e,shots,seed):
    q=QuantumRegister(1); a=ClassicalRegister(1,'eve'); b=ClassicalRegister(1,'bob'); c=QuantumCircuit(q,a,b)
    if bit: c.x(0)
    if basis: c.h(0)
    if attack=='Z': c.measure(0,a[0])
    if attack=='X': c.h(0); c.measure(0,a[0]); c.h(0)
    if attack=='flip': c.x(0)
    c.id(0)
    if basis: c.h(0)
    c.measure(0,b[0])
    r=AerSimulator(method='stabilizer',noise_model=noise(e)).run(c,shots=shots,seed_simulator=seed).result().get_counts()
    return sum(v for s,v in r.items() if int(s.split()[0])!=bit)/shots
E0={d:q1_of(q) for d,q in DEV.items()}; e=max(E0.values())
tab={at:{b:float(np.mean([decoy(i,bit,at,e,20000,5+bit) for bit in (0,1)])) for i,b in enumerate('ZX')} for at in ('none','Z','X','flip')}
out['decoy_error_worst_device']=tab
# 3. detection power: n decoys per share, half per basis, each basis tested; Z-basis spy on fraction g
def thr(n,e,fa): return int(binom.isf(fa,n,e))
pw={}
for n in (1024,4096,16384):
    t=thr(n//2,e,2.5e-4)                 # 4 tests before release -> about 0.1% false aborts
    f=lambda g:float(binom.sf(t,n//2,e+g*(tab['Z']['X']-tab['none']['X'])))
    gs=np.linspace(0,1,2001); g=float(gs[np.argmax([f(x)>=.999 for x in gs])])
    a=t/(n//2); delta=4*a*(1-a); h=(1+delta)/2; I=1+h*np.log2(h)+(1-h)*np.log2(1-h)
    pw[n]=dict(threshold=a,min_fraction_caught_99_9=g,bits_exposed_at_that_fraction=g*g,individual_attack_info_at_threshold=float(I),overhead_qubits_per_pixel=n/65536,power_5pct=f(.05),power_10pct=f(.1),power_full=f(1.))
out['decoy_test']=pw
# Monte Carlo of the staged protocol with 4096 decoys
n=2048; t=thr(n,e,2.5e-4)
def session(g):
    for s in range(2):
        hit=rng.binomial(n,g); 
        if rng.binomial(hit,tab['Z']['X'])+rng.binomial(n-hit,tab['none']['X'])>t or rng.binomial(n,tab['none']['Z'])>t: return 1
    return 0
out['staged_abort_rate']={str(g):sum(session(g) for _ in range(20000))/20000 for g in (0,.02,.05,.1,1.)}
# 4. region map: one-time polynomial MAC and side channel
P=(1<<127)-1
def mac(msg,r,s):
    h=0
    for i in range(0,len(msg),15): h=(h+int.from_bytes(msg[i:i+15]+b'\1','little'))*r%P
    return (h+s)%P
bad=0
for _ in range(20000):
    m=secrets.token_bytes(144); r,s=secrets.randbelow(P),secrets.randbelow(P); i=secrets.randbelow(1152); x=bytearray(m); x[i//8]^=1<<(i%8); bad+=mac(m,r,s)==mac(bytes(x),r,s)
out['mac_forgeries_accepted']=f'{bad}/20000'
R=json.load(open(os.path.join(RES,'tumour_results.json')))
def auc(s,y): k=rankdata(s); p=y.sum(); return float((k[y].sum()-p*(p+1)/2)/(p*(~y).sum()))
fr={}
for d in DEV:
    q=E0[d]; lib=library(DEV[d]); c=min((c for c in lib if c['k']==8 and c['T']==8),key=lambda c:c['D'],default=None)
    if c is None: fr[d]='no 8-bit code'; continue
    eff=tables(8,c['r'],c['cols'],c['mode']); F=20000; miss=np.zeros(F,bool); wrong=np.zeros(F,bool)
    p=np.bincount(eff[eff>=0],(q**np.array([bin(x).count('1') for x in range(1<<c['b'])])*(1-q)**(c['b']-np.array([bin(x).count('1') for x in range(1<<c['b'])])))[eff>=0],256)
    a=p.sum(); fr[d]=dict(code=f"8+{c['r']} {c['mode']}",frame_ok_first_try=float(((1-(1-a)**8)*p[0]/a)**(480)))   # 160 bytes x 3 shares
out['map_frame']=fr
# spy sees per-block resend counts (hi code vs lo code)
A=[];B=[];
from planner import plan_pair
d='FakeSherbrooke'; h,l=plan_pair(library(DEV[d]),12,.25,10)
for _ in range(200):
    y=np.zeros(1024,bool); y[rng.choice(1024,256,replace=False)]=1
    n_=np.where(y,rng.binomial(192,1-h['acc'],1024),rng.binomial(192,1-l['acc'],1024)); A.append(auc(n_,y))
    # permuted order: pixels of all blocks shuffled, spy still groups 64 consecutive slots
    px=rng.permutation(np.repeat(y,64)); rs=rng.random((3,px.size))<np.where(px,1-h['acc'],1-l['acc']); B.append(auc(rs.sum(0).reshape(1024,64).sum(1),y))
out['map_spy_auc']=dict(raster_order=float(np.mean(A)),secret_order=float(np.mean(B)),codes=[f"{c['k']}+{c['r']}{c['mode'][0]} acc {c['acc']:.3f}" for c in (h,l)],note='0.5 = guessing')
json.dump(out,open(os.path.join(RES,'security.json'),'w'),indent=1); print(json.dumps(out,indent=1))
