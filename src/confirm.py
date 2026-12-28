"""Compares the main test patients (results/) with the confirmation patients (results_confirm/).
Criteria C1-C4 were written down before the confirmation patients were used."""
import json, os
import numpy as np
from common import DEV, HERE
db=lambda new,old:float(10*np.log10(old/new)); f=lambda p:p if p is not None else 'exact'
out={}
for D in ('results','results_confirm'):
    J=lambda n:json.load(open(os.path.join(HERE,'..',D,n)))
    a,b,F,Q=J('tumour_results.json'),J('tumour_results_pershare.json'),J('final.json'),J('qkd_compare.json')
    assert a['cfg']['det'] and a['test']==b['test']
    def m(R,d,k,c,B=12): return np.mean([r[c] for r in R['rows'] if (r[0],r[1],r[2])==(d,B,k)])     # c: 4 tumour, 5 whole
    o=out[D]=dict(patients=len(b['test']),cfg=b['cfg'],test=b['test'])
    o['C1_gain']={d:db(m(b,d,'uniform',5),m(a,d,'uniform',5)) for d in DEV}
    o['C4']={d:(db(m(b,d,'darkness',4),m(b,d,'uniform',4)),db(m(b,d,'darkness',5),m(b,d,'uniform',5))) for d in DEV}
    o['vs_random']={d:(db(m(b,d,'darkness',4),m(b,d,'mix',4)),db(m(b,d,'darkness',5),m(b,d,'mix',5))) for d in DEV}
    c=lambda w,B,k:F['curves'][f'us|{w}|{B}|{k}']['psnr']; inf=lambda p:np.inf if p is None else p
    BB=(4,6,8,10,12,14,16,20)
    o['curves']={w:{k:[f(c(w,B,k)) for B in BB] for k in ('direct','qkd_raw','qkd_jp2')} for w in ('best','worst')}
    o['C1']=sum(x>0 for x in o['C1_gain'].values()); o['C2']=all(inf(c(w,B,'qkd_jp2'))>c(w,B,'direct') for w in ('best','worst') for B in BB if c(w,B,'direct') is not None)
    o['C3']=all(inf(c(w,B,'direct'))>inf(c(w,B,'qkd_raw')) for w in ('best','worst') for B in (4,6,8,10,12)); o['C4_pass']=sum(t>=3 and w>=-1 for t,w in o['C4'].values())
    o['lossless']=[Q['lossless_bpp'],Q['qkd_after_lossless']]; o['loss10km']=F['loss']['worst|10']; o['exact_10q_worst']=F['curves']['us|worst|10|qkd_jp2']['exact']
    o['region_qkd']={k:(Q[k]['gain'],Q[k]['whole']) for k in Q if k.startswith('B|2|') or k.startswith('B|3|')}
A,B=out['results'],out['results_confirm']; assert not set(A['test'])&set(B['test']) and A['cfg']==B['cfg']
for o in (A,B): del o['test']
if __name__=='__main__':
    r=lambda x:{k[4:] if k.startswith('Fake') else k:np.round(v,1).tolist() for k,v in x.items()}
    for D,o in out.items():
        print('==',D,o['patients'],'| C1',o['C1'],'/6 | C2',o['C2'],'| C3',o['C3'],'| C4',o['C4_pass'],'/6'); print(' per-share gain',r(o['C1_gain'])); print(' region vs uniform',r(o['C4'])); print(' region vs random',r(o['vs_random']))
        for w in o['curves']:
            for k,v in o['curves'][w].items(): print('  ',w,k,[x if x=='exact' else round(x,1) for x in v])
        print(' lossless',np.round(o['lossless'],2),'10 km',np.round(o['loss10km'],1),'exact@10',o['exact_10q_worst'],r(o['region_qkd']))
    json.dump(out,open(os.path.join(HERE,'../results_confirm/confirm.json'),'w'),indent=1)
