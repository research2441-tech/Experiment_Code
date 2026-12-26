import numpy as np,sys,pickle
sys.path.insert(0,'.'); from graph import T
t1={'rainstorm','heavy rain','flash flood','flood','inundation','waterlogging'};t2={'rainfall','landslide','storm surge','thunderstorm','cyclone','hurricane','typhoon','tropical storm','storm','monsoon'};t3={'levee','dam failure','drainage','runoff','evacuation','disaster','warning','erosion'}
W=np.array([1.0 if n in t1 else .8 if n in t2 else .5 if n in t3 else .3 for n,_ in T],np.float32)
z=np.load('data/cnt.npz');c=z['cnt'].astype(np.float32);lead=z['lead'];N=c.shape[1]
mx=c.max(0);wt=(c[0]*2+c[1]*1.5+c[2]*1.0)/np.maximum(mx,1); R=(wt@W)/np.maximum(np.linalg.norm(wt,axis=1)*np.linalg.norm(W),1e-9); R=R.astype(np.float32)
i12=np.array([n in t1|t2 for n,_ in T]);L12=lead[:,i12]; ti=(z['cnt'][0][:,i12]>0).any(1)
dis=((lead>0)|(z['cnt'][0]>0)).sum(1); J=(ti&(dis>=2)&((lead>0).sum(1)>=1))|((L12.sum(1)>=3)&((L12>0).sum(1)>=2))
print('relevant',J.sum(),J.mean(),'R>.3',(R>.3).sum()); 
g=np.load('data/csr.npz');an=g['an'];a=(an&255);b=(an>>8)&255;nW=np.linalg.norm(W);sa=np.zeros(len(an),np.float32);m=a>0;w1=W[a[m]-1];w2=np.where(b[m]>0,W[np.maximum(b[m],1)-1],0);sa[m]=(w1+w2)/(np.sqrt(1+(b[m]>0))*nW)
g['ptr'].astype(np.int64).tofile('data/ptr.bin');g['dst'].astype(np.int32).tofile('data/dst.bin');sa.tofile('data/an.bin');R.tofile('data/R.bin');J.astype(np.uint8).tofile('data/J.bin')
out=np.diff(g['ptr']);src=np.repeat(np.arange(N),out);print('P(rel|link from rel)',J[g['dst'][J[src]]].mean(),'base over links',J[g['dst']].mean()); mm=J[src]&(sa>0);print('with topical anchor',J[g['dst'][mm]].mean(), 'recall of R>.3',(R[J]>.3).mean())
TT=pickle.load(open('data/titles.pkl','rb'));ids=z['ids'];r=np.random.default_rng(0);print([TT[int(ids[i])] for i in r.choice(np.nonzero(J)[0],60)]); np.save('data/W.npy',W)
from sklearn.metrics import roc_auc_score;print('auc R vs J',roc_auc_score(J,R))
