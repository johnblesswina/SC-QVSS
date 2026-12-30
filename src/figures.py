import json, os
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import binom
H=os.path.dirname(os.path.abspath(__file__)); R=lambda f:json.load(open(f'{H}/../results/{f}')); OUT=f'{H}/../figures/'
B,O,A='#257de0','#f47230','#00b894'; INK,SUB,GRID='#191919','#666666','#e6e6e6'
plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.edgecolor':'#bbbbbb','axes.labelcolor':INK,'xtick.color':SUB,'ytick.color':SUB,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':.6,'axes.axisbelow':True,'lines.linewidth':2,'lines.markersize':6})
def save(n):          # store with at most 256 colours when that changes no pixel by more than 6 levels
    from PIL import Image
    f=OUT+n+'.png'; plt.savefig(f,dpi=300,bbox_inches='tight',facecolor='white'); plt.close()
    im=Image.open(f).convert('RGB'); a=np.asarray(im).astype(int); g=np.ptp(a,2).max()==0
    q=im.convert('L') if g else im.quantize(256,method=Image.Quantize.MAXCOVERAGE,dither=Image.Dither.NONE)
    if abs(np.asarray(q.convert('RGB')).astype(int)-a).max()<=6: q.save(f,dpi=(300,300),optimize=True)
F=R('final.json')
V=R('visuals.json'); Z=np.load(f'{H}/../results/visuals.npz'); US=V['example_patients'][0]
def show(ax,a,cm='gray',lo=0,hi=255): ax.imshow(a,cmap=cm,vmin=lo,vmax=hi,interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); [s.set_visible(True) or s.set_color('#bbbbbb') or s.set_linewidth(.6) for s in ax.spines.values()]
def psnr(x,y): m=((x-y.astype(float))**2).mean(); return 'exact' if m==0 else f'{10*np.log10(65025/m):.1f} dB'
def crop(m):          # square window around the tumour outline
    y,x=np.where(m); h=int(max(np.ptp(y),np.ptp(x))/2+8); cy,cx=[int(np.clip((v.min()+v.max())//2,h,256-h)) for v in (y,x)]; return slice(cy-h,cy+h),slice(cx-h,cx+h)
# Fig 1 proposed system and baseline
fig=plt.figure(figsize=(7.2,4.85)); ax=fig.add_axes([0,0,1,1]); ax.axis('off'); ax.set_xlim(0,144); ax.set_ylim(9,106)
def box(x,y,w,h,t,c,fill=False,fs=7.4): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.2',fc=c+'1c' if fill else 'white',ec=c,lw=1.1)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=INK,linespacing=1.25)
def arr(p,q,c=SUB,ls='-',lw=1): ax.annotate('',q,p,arrowprops=dict(arrowstyle='-|>',color=c,lw=lw,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=8))
def pic(x,y,w,k): show(fig.add_axes([x/144,(y-9)/97,w/144,w/97]),Z[f'{US}|{k}'])
T=lambda x,y,t,**k: ax.text(x,y,t,**{**dict(fontsize=7.4,color=INK,ha='center',va='center'),**k})
T(2,103,r'$\bf{a}$   Proposed: loss-tolerant, share-checked quantum visual secret sharing',ha='left',fontsize=9.5)
pic(2,64,15,'im'); T(9.5,61.6,'Secret image'); T(9.5,82.2,'Camera or\nscanner'); arr((17.6,71.5),(22,71.5))
ax.add_patch(FancyBboxPatch((22,45),30,53,boxstyle='round,pad=0,rounding_size=1.5',fc='#fafafa',ec='#bbbbbb',lw=.8)); T(37,95,'Dealer (edge gateway)',weight='bold')
for y,t in ((81,'1  Send random qubits;\nshuffle those that arrive'),(66,'2  Announce check bits:\nmasks $s_1$, $s_2$'),(51,'3  Encode pixel as $x$;\n$s_3=x\\oplus s_1\\oplus s_2$')): box(24.5,y,25,10.5,t,O)
arr((37,81),(37,76.7)); arr((37,66),(37,61.7))
for i,(y,k,n) in enumerate(((83,'s1','$s_1$'),(66,'s2','$s_2$'),(49,'s3','$s_3$'))):
    arr((52.5,y+6),(84,y+6),O,lw=1.6); pic(86,y,12,k); T(92,y-2.2,f'Share {i+1}'); arr((98.6,y+6),(102,y+6)); box(102,y+.8,17,10.4,f'Receiver {i+1}\nchecks own share',O,fs=6.6); arr((119.4,y+6),(125,71.5+(1-i)*2.6))
T(68,92.3,'Random and test qubits',fontsize=7); T(68,75.3,'Random and test qubits',fontsize=7); T(68,58.3,'4  Sent only if tests pass',fontsize=7); T(68,86,'lost or failed: new random qubits',fontsize=6.4,color=SUB); T(68,69,'lost or failed: new random qubits',fontsize=6.4,color=SUB); T(68,52,'lost or failed: send again',fontsize=6.4,color=SUB)
pic(126,64,15,'all'); T(133.5,82.2,'Combine\n($\\oplus$)'); T(133.5,61.6,'Recovered')
T(2,38,r'$\bf{b}$   Baseline: shares protected by QKD keys',ha='left',fontsize=9.5)
for i,s in enumerate(['Compress image\n(JPEG 2000)','Run BB84 with\neach receiver','Distil keys; two\nbecome shares 1, 2','Send masked third\nshare classically','Combine shares,\ndecompress']):
    box(2+28.6*i,20,24.4,12,s,B,i==1); i<4 and arr((26.8+28.6*i,26),(30.3+28.6*i,26))
arr((2,13),(12,13),O,lw=1.6); T(14,13,'qubits sent over the quantum channel (in panel b, only the shaded step uses qubits)',ha='left',color=SUB,fontsize=7); save('Figure1')
# Fig 2 from secret to recovered image
cols=(('im','Secret'),('s1','Share 1'),('s2','Share 2'),('s3','Share 3'),('p12','Shares 1 + 2'),('all','All three'))
def walk(ids,name):
    fig,axs=plt.subplots(len(ids),6,figsize=(7.2,1.36*len(ids)+.12),squeeze=False,gridspec_kw=dict(wspace=.06,hspace=.2))
    for r,i in enumerate(ids):
        for j,(k,t) in enumerate(cols):
            a=axs[r,j]; show(a,Z[f'{i}|{k}']); r==0 and a.set_title(t,fontsize=8.5,color=INK,pad=4)
            if j: a.set_xlabel(psnr(Z[f'{i}|{k}'],Z[f'{i}|im']),fontsize=7.5,labelpad=2)
        axs[r,0].text(-.09,1,'abcdefgh'[r],transform=axs[r,0].transAxes,fontsize=9.5,weight='bold',ha='right',va='top')
    save(name)
walk([US,'camera'],'Figure2')
# Fig 4 visual comparison at 8 qubits
M=(('unprotected','Unprotected'),('direct','Proposed'),('qkd_raw','QKD, uncompressed'),('qkd_jp2','QKD, compressed'))
def compare():
    im=Z[f'{US}|im'].astype(float); w=crop(Z[f'{US}|mask']); fig,axs=plt.subplots(5,5,figsize=(7.2,8.0),gridspec_kw=dict(wspace=.05,hspace=.12))
    for j,(k,t) in enumerate((('im','Original'),)+M):
        x=im if k=='im' else Z[f'{US}|worst|8|{k}']; show(axs[0,j],x); axs[0,j].set_title(t+('' if k=='im' else '\n'+psnr(x,im)),fontsize=8.2,color=INK,pad=4); show(axs[1,j],x[w])
        axs[0,j].add_patch(plt.Rectangle((w[1].start,w[0].start),w[1].stop-w[1].start,w[0].stop-w[0].start,fill=False,ec='#ffd23f',lw=1))
        if j: h=axs[2,j].imshow(abs(x-im),cmap='Greys',vmin=0,vmax=32,interpolation='nearest'); axs[2,j].set_xticks([]); axs[2,j].set_yticks([]); axs[2,j].grid(False); [s.set_visible(True) or s.set_color('#bbbbbb') for s in axs[2,j].spines.values()]
        else: axs[2,0].axis('off')
    cb=fig.colorbar(h,cax=axs[2,0].inset_axes([.62,.08,.09,.84]),ticks=[0,16,32]); cb.ax.set_yticklabels(['0','16','≥32'],fontsize=7); axs[2,0].text(.5,.5,'Absolute error\n(grey levels)',transform=axs[2,0].transAxes,rotation=90,ha='center',va='center',fontsize=7.4,color=INK); cb.outline.set_visible(False)
    for r,i in ((3,'coins'),(4,'retina')):
        for j,k in enumerate(['im']+[m for m,_ in M]):
            x=Z[f'{i}|im'] if k=='im' else Z[f'{i}|worst|8|{k}']; show(axs[r,j],x); j and axs[r,j].set_xlabel(psnr(x,Z[f'{i}|im']),fontsize=8,color=INK,labelpad=2)
    for r in range(5): axs[r,0].text(-.09,1,'abcde'[r],transform=axs[r,0].transAxes,fontsize=9.5,weight='bold',ha='right',va='top')
    save('Figure4')
compare()
def grid(rows,name,h):     # rows: (label, image id, budget)
    fig,axs=plt.subplots(len(rows),5,figsize=(7.2,h),gridspec_kw=dict(wspace=.05,hspace=.24))
    for r,(l,i,bd) in enumerate(rows):
        im=Z[f'{i}|im']
        for j,(k,t) in enumerate((('im','Original'),)+M):
            if k=='unprotected' and bd!=8: axs[r,j].axis('off'); axs[r,j].text(.5,.5,'needs at least\n8 qubits' if bd<8 else 'fixed at\n8 qubits',transform=axs[r,j].transAxes,ha='center',va='center',fontsize=7.4,color=SUB); r==0 and axs[r,j].set_title(t,fontsize=8.2,color=INK); continue
            x=im if k=='im' else Z[f'{i}|worst|{bd}|{k}']; show(axs[r,j],x); r==0 and axs[r,j].set_title(t,fontsize=8.2,color=INK); j and axs[r,j].set_xlabel(psnr(x,im),fontsize=7.4,labelpad=2)
        axs[r,0].set_ylabel(l,fontsize=7.6,color=INK)
    save(name)
grid([(f'{b} qubits',US,b) for b in (4,8,12)],'FigureS2',4.7); grid([(f'Patient {n+2}',i,8) for n,i in enumerate(V['example_patients'][1:])],'FigureS3',4.7)
NAT=['brick','camera','cell','microaneurysms','moon']; grid([(n.capitalize(),n,8) for n in NAT],'FigureS4',7.7)     # astronaut left out: recognisable person
# Fig S6 brain MRI
Z={**{k:Z[k] for k in Z.files},**np.load(f'{H}/../results/mri.npz')}; grid([(t,i,8) for t,i in zip(('Meningioma','Glioma','Pituitary tumour'),R('mri.json')['examples'])],'FigureS6',4.7)
# Fig S1 histograms
fig,axs=plt.subplots(2,4,figsize=(7.2,3.3),sharex=True,gridspec_kw=dict(hspace=.42,wspace=.28))
for r,(i,l) in enumerate(((US,'Ultrasound'),('camera','Camera'))):
    for j,(k,t) in enumerate((('im','Secret'),('s1','Share 1'),('s3','Share 3'),('p12','Shares 1 + 2'))):
        a=axs[r,j]; a.bar(np.arange(256),np.bincount(Z[f'{i}|{k}'].astype(int).ravel(),minlength=256),width=1,color=SUB if j==0 else O); a.set_title(('ab'[r]+'   ' if j==0 else '')+t,fontsize=8,loc='left',color=INK); j and a.set_ylim(0,420); a.tick_params(labelsize=7); a.set_xticks([0,128,255]); r and a.set_xlabel('Grey level',fontsize=7.5)
    axs[r,0].set_ylabel(f'{l}\npixels',fontsize=7.5)
save('FigureS1')
# Fig 5 quality vs budget: PSNR and SSIM
fig,axs=plt.subplots(2,2,figsize=(7.2,5.4),sharex=True,sharey='row'); bud=[4,6,8,10,12,14,16,20,24]; TOP=76
for j,(w,t) in enumerate((('best','Lowest-error processor (0.49%)'),('worst','Highest-error processor (1.30%)'))):
    for m,c,l,mk in (('qkd_jp2',B,'QKD, compressed','o'),('direct',O,'Proposed (direct qubits)','s'),('qkd_raw',A,'QKD, uncompressed','^')):
        y=[F['curves'][f'us|{w}|{b}|{m}']['psnr'] for b in bud]; n=next((i for i,v in enumerate(y) if v is None),len(y)); yy=[TOP if v is None else v for v in y][:n+1]; o=dict(color=c,marker=mk,label=l,markeredgecolor='white',markeredgewidth=.8,clip_on=False,zorder=3)
        axs[0,j].plot(bud[:n+1],yy,**o); axs[1,j].plot(bud[:n+1],[V['curves'][f'us|{w}|{b}|{m}']['ssim'] for b in bud[:n+1]],**o)
    a=axs[0,j]; a.axhline(TOP,color=SUB,lw=.8,ls=(0,(3,3))); a.text(24,TOP+1,'exact image',ha='right',va='bottom',fontsize=8,color=SUB); a.set_ylim(15,81); a.set_title(r'$\bf{%s}$   %s'%('ab'[j],t),fontsize=9.5,loc='left',color=INK)
    a=axs[1,j]; a.set_title(r'$\bf{%s}$'%'cd'[j],fontsize=9.5,loc='left',color=INK); a.set_xlabel('Qubits per pixel per share'); a.set_xticks([4,8,12,16,20,24]); a.set_ylim(.3,1.02)
axs[0,0].set_ylabel('PSNR (dB)'); axs[1,0].set_ylabel('SSIM'); axs[1,1].legend(frameon=False,fontsize=8,loc='lower right'); plt.tight_layout(); save('Figure5')
# Fig 6 loss: a, effect of building masks from arrived qubits; b, against QKD
fig,axs=plt.subplots(1,2,figsize=(7.2,3.2),gridspec_kw=dict(wspace=.3)); km=[0,1,2,5,10,20]; L=np.array([F['loss'][f'worst|{k}'] for k in km]); N=np.array([R('loss_tolerant.json')['cost'][f'worst|{k}'] for k in km]); W='#8a8a8a'; o=dict(markeredgecolor='white',markeredgewidth=.8)
def lab(a,y,t,dy=0): a.annotate(t,(20,y),xytext=(7,dy),textcoords='offset points',va='center',fontsize=7.6,color=INK)
a=axs[0]
for y,c,ls,mk in ((L[:,1],W,'-','D'),(L[:,0],W,'--','D'),(N[:,1],O,'-','s'),(N[:,0],O,'--','s')): a.plot(km,y,color=c,ls=ls,marker=mk,**o)
lab(a,L[-1,1],'Whole-mask,\n≥50 dB'); lab(a,L[-1,0],'Whole-mask,\n≥40 dB'); lab(a,N[-1,1],'Proposed, ≥50 dB',6); lab(a,N[-1,0],'Proposed, ≥40 dB',-6)
a.set_yscale('log'); a.set_ylabel('Qubits per pixel per share'); a=axs[1]
for y,c,ls,mk in ((L[:,3],A,'-','^'),(N[:,1],O,'-','s'),(L[:,2],B,'-','o'),(N[:,0],O,'--','s')): a.plot(km,y,color=c,ls=ls,marker=mk,**{**o,**(dict(markersize=4) if ls=='--' else {})})
lab(a,L[-1,3],'QKD, uncompr.,\nexact',5); lab(a,N[-1,1],'Proposed, ≥50 dB',-5); lab(a,L[-1,2],'QKD, compressed,\nexact',9); lab(a,N[-1,0],'Proposed, ≥40 dB',-12); a.set_ylim(0,50)
for a,t in zip(axs,(r'$\bf{a}$   Effect of the loss-tolerant design',r'$\bf{b}$   Comparison with QKD')): a.set_xlim(-.5,32); a.set_xticks(km); a.set_xticklabels(['0','','2','5','10','20']); a.set_xlabel('Fibre length (km), 0.2 dB/km'); a.set_title(t,fontsize=9,loc='left',color=INK)
save('Figure6')
# Fig 3 per-share check
D=['FakeMarrakesh','FakeFez','FakeKyiv','FakeSherbrooke','FakeTorino','FakeBrisbane']; f=lambda t,d:10*np.log10(65025/np.mean([r[5] for r in R(t)['rows'] if r[0]==d and r[1]==12 and r[2]=='uniform']))
x=np.array([[f('tumour_results.json',d),f('tumour_results_pershare.json',d)] for d in D]); q=[R('device_noise.json')[d]['mean'] for d in D]; q=[(1-(1-2*v)**(1/3))/2 for v in q]
fig,ax=plt.subplots(figsize=(5.2,2.7)); y=np.arange(6)[::-1]
ax.hlines(y,x[:,0],x[:,1],color='#c9c9c9',lw=2,zorder=1); ax.scatter(x[:,0],y,s=48,color='#8a8a8a',edgecolor='white',zorder=3,label='Check after combining'); ax.scatter(x[:,1],y,s=48,color=O,marker='s',edgecolor='white',zorder=3,label='Check each share (proposed)')
for i in range(6): ax.text(x[i].max()+.6,y[i],f'+{x[i,1]-x[i,0]:.1f} dB',va='center',fontsize=8,color=INK)
ax.set_yticks(y,[f'{d[4:]} ({v:.2%})' for d,v in zip(D,q)]); ax.set_xlim(36,58); ax.set_xticks([40,45,50,55]); ax.grid(axis='y',visible=False); ax.set_xlabel('PSNR (dB), uniform code, 12 qubits per pixel per share'); ax.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.45,1.17),ncol=2); save('Figure3')
# Fig S5 test qubits
S=R('security.json'); t=S['decoy_error_worst_device']; g=np.linspace(0,.2,201); fig,ax=plt.subplots(figsize=(5.2,2.9))
for n,c,xy in ((16384,'#0f4c91',(.021,.93)),(4096,'#257de0',(.047,.72)),(1024,'#8dbcf0',(.075,.5))):
    th=int(round(S['decoy_test'][str(n)]['threshold']*n/2)); ax.plot(100*g,100*binom.sf(th,n//2,t['none']['X']+g*(t['Z']['X']-t['none']['X'])),color=c,label=f'{n:,} test qubits')
ax.set_xlabel('Qubits measured by the eavesdropper (%)'); ax.set_ylabel('Detection probability (%)'); ax.set_ylim(0,103); ax.set_xlim(0,20); ax.legend(frameon=False,fontsize=8,loc='lower right',title='Per share',title_fontsize=8); save('FigureS5')
json.dump({'q1':dict(zip([d[4:] for d in D],q)),'pershare':x.tolist()},open(f'{H}/../results/fig_values.json','w')); print(np.round(x,1).tolist(),[round(100*v,2) for v in q])
