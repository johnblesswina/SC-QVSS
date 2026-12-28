"""Flip rate of one recovered share bit under stored IBM calibration snapshots (offline, no account).
Local preparation + measurement only: no transmission channel is included."""
import json, os
import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import fake_provider as fp
RES=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../results')
from qiskit import QuantumCircuit
def circ(x):
    qc=QuantumCircuit(3,3)
    if x: qc.x(2)
    qc.h([0,1]); qc.cx(0,2); qc.cx(1,2); qc.measure(range(3),range(3)); return qc
out={}
for n in ('FakeSherbrooke','FakeBrisbane','FakeKyiv','FakeTorino','FakeMarrakesh','FakeFez'):
    if not hasattr(fp,n): print(n,'not available'); continue
    be=getattr(fp,n)(); sim=AerSimulator.from_backend(be); fl=[]; lay=[]
    for seed in range(4):              # four independent compilations
        for x in (0,1):
            t=transpile(circ(x),be,optimization_level=3,seed_transpiler=seed)
            c=sim.run(t,shots=20000,seed_simulator=seed).result().get_counts()
            fl.append(sum(v for k,v in c.items() if k.count('1')%2!=x)/20000)
        lay.append(t.layout.final_index_layout()[:3])
    out[n]=dict(mean=float(np.mean(fl)),min=min(fl),max=max(fl),qubits=lay); print(n,{k:(round(v,4) if k!='qubits' else v) for k,v in out[n].items()},flush=True)
json.dump(out,open(os.path.join(RES,'device_noise.json'),'w'),indent=1)
