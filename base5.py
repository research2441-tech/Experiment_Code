import sys;sys.path.insert(0,'.')
import pandas as pd
from net2 import *
z5=np.load('data/base5.npz');T={}
T['MinHash, 128 values']=rep(dist(z5['ma'],z5['mb'],lambda x,y:1-(x==y).mean(1)))
T['MinHash, 64 single bits']=rep(dist(z5['ma'][:,:64]&1,z5['mb'][:,:64]&1));T['SimHash, 64 bits']=rep(dist(z5['sa'],z5['sb']))
Rr=np.random.default_rng(1).normal(size=(114,64));T['Random planes on SVD, 64 bits']=rep(dist(z['Pb']@Rr>0,z['Pv']@Rr>0));T['Cosine on SVD']=rep(dist(z['Pb'],z['Pv'],lambda x,y:1-(x*y).sum(1)))
for k,v in T.items(): print(k,{a:round(b,3) for a,b in v.items()})
R=pd.DataFrame(pickle.load(open('abl5.pkl','rb')));c=['f1','auc','f1_3','prec','rec','hardfp','t']+names;print(R.groupby('cfg',sort=False)[c].mean().round(4).to_string());print(R.groupby('cfg',sort=False)[['f1','auc']].std().round(4))
o=dist(np.load('data/code_noent.npz')['ca'],np.load('data/code_noent.npz')['cb'])['te'];o2=dist(np.load('data/code_orig_mu4.npz')['ca'],np.load('data/code_orig_mu4.npz')['cb'])['te'];json.dump(dict(base=T,new=[x.tolist() for x in o],old=[x.tolist() for x in o2]),open('base5.json','w'));R.to_pickle('abl5t.pkl')
