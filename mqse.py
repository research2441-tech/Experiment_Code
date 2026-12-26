import sys;sys.path.insert(0,'.')
import pandas as pd,numpy as np,re,json
from scipy.stats import kendalltau
d=pd.read_parquet('data/news.parquet');full=d.domain.value_counts();dt=pd.to_datetime(d.date,errors='coerce');days=dt.dt.date.groupby(d.domain).nunique().clip(lower=1);X=pd.read_parquet('data/c5.parquet').iloc[17000:37000].reset_index(drop=True);t=pd.to_datetime(X.date,errors='coerce');print('dated',t.notna().mean(),t.quantile([0,.05,.5,.95,1]).tolist())
mm=lambda x,h=.99:np.clip((x-x.min())/(np.quantile(x,h)-x.min()+1e-9),0,1)
W=X.text.str.findall(r"[A-Za-z']+");n=W.str.len().values;S=np.maximum(X.text.str.count(r'[.!?]+').values,1);sy=lambda w:max(1,len(re.findall(r'[aeiouy]+',w.lower())))
sl=np.array([sum(map(sy,w)) for w in W]);fk=206.835-1.015*n/S-84.6*sl/np.maximum(n,1);Rr=np.clip(fk/100,0,1);C=X.text.str.count(r'["“]|said|according to').values;U=np.array([len(set(map(str.lower,w)))/max(len(w),1) for w in W]);Q=.35*mm(np.log1p(n))+.25*mm(C)+.15*Rr+.25*U
now=t.max();age=(now-t).dt.days.values.astype(float);Fr=np.maximum(0,1-np.log1p(age)/np.log1p(3650));Fr=np.nan_to_num(Fr,nan=0.)
pd_=mm(np.log1p(X.domain.map(full).values));fu=mm(X.domain.map(full/days).values.astype(float));A=(.4*pd_+.3*fu)/.7;P=.5*Q+.3*Fr+.2*A;print('Pr',np.quantile(P,[0,.05,.25,.5,.75,.95,1]).round(3),'>=.3',(P>=.3).mean());print('Q,Fr,A mean',Q.mean(),Fr.mean(),A.mean(),'corr',np.corrcoef([Q,Fr,A]).round(2).tolist())
sz=X.text.str.encode('utf8').str.len().values;o=[]
for th in np.arange(.2,.81,.05): o.append((round(th,2),float((P>=th).mean()),float(sz[P>=th].sum()/sz.sum())))
r=np.random.default_rng(0);K=[]
for c in(5,20,80):
    for _ in range(100): w=r.dirichlet(np.array([.5,.3,.2])*c);q=w[0]*Q+w[1]*Fr+w[2]*A;k=int(.3*len(P));K.append((c,kendalltau(P,q)[0],len(set(np.argsort(-P)[:k])&set(np.argsort(-q)[:k]))/k,float(np.abs(w-[.5,.3,.2]).mean())))
k=pd.DataFrame(K,columns=['c','tau','top','dw']);print(k.groupby('c').agg(['mean','min']).round(3));print(o)
wo={nm:float(kendalltau(P,.5*Q*(nm!='Q')+.3*Fr*(nm!='Fr')+.2*A*(nm!='Au'))[0]) for nm in('Q','Fr','Au')};print(wo)
json.dump(dict(P=np.histogram(P,np.arange(0,1.01,.02))[0].tolist(),Q=np.histogram(Q,np.arange(0,1.01,.02))[0].tolist(),Fr=np.histogram(Fr,np.arange(0,1.01,.02))[0].tolist(),A=np.histogram(A,np.arange(0,1.01,.02))[0].tolist(),th=o,k=K,wo=wo),open('mqse.json','w'))
