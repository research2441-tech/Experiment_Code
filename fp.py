import numpy as np, pandas as pd, pickle, re, math, time, itertools, sys
from sklearn.feature_extraction.text import CountVectorizer,TfidfTransformer
from sklearn.decomposition import TruncatedSVD
from scipy.stats import rankdata, norm
B,V,lab,names=pickle.load(open('data/c5pairs.pkl','rb')); tr=slice(0,12000);va=slice(12000,14500);te=slice(14500,17000)
TP=r'\w+|[^\w\s]+'
cv=CountVectorizer(token_pattern=TP,max_features=20000,min_df=3); trunc=lambda t:' '.join(re.findall(TP,t.lower())[:512])
Ctr=cv.fit_transform([trunc(t) for t in B[tr]]); tf=TfidfTransformer(sublinear_tf=True).fit(Ctr); svd=TruncatedSVD(114,random_state=42).fit(tf.transform(Ctr)); voc=cv.vocabulary_; nV=len(voc)
lf=np.log(np.asarray(Ctr.sum(0)).ravel()+1.)
MT=[(2,1),(2,2),(3,1),(3,2),(4,1),(4,2)]
def pe(s,m,t):
    n=len(s)-(m-1)*t
    if n<2: return 0.
    M=np.stack([s[i*t:i*t+n] for i in range(m)],1); o=np.argsort(M,1,kind='stable'); c=np.unique(o@(m**np.arange(m)),return_counts=True)[1]/n; return float(-(c*np.log(c)).sum()/math.log(math.factorial(m)))
bp=norm.ppf(np.arange(1,8)/8)
def spe(x): # x numeric series -> 8-bin SAX histogram (normal quantile of rank) and six PEs
    r=(rankdata(x,'average')-.5)/len(x); s=np.searchsorted(bp,norm.ppf(r),side='right'); return np.r_[np.bincount(s,minlength=8)/len(s),[pe(s,m,t) for m,t in MT]]
def feats(T,seq=True):
    C=cv.transform([trunc(t) for t in T]); P=svd.transform(tf.transform(C)); P/=np.linalg.norm(P,axis=1,keepdims=True)+1e-9
    voco=np.array([spe(C[i].toarray().ravel()) for i in range(C.shape[0])]) if not seq else None
    sq=np.empty((len(T),14))
    for i,t in enumerate(T):
        k=[lf[voc[w]] if w in voc else 0. for w in re.findall(TP,t.lower())[:512]]; sq[i]=spe(np.array(k)) if len(k)>5 else 0
    return P,voco,sq,C
if __name__=='__main__':
    t0=time.time(); Pb,_,Sb,Cb=feats(B); print('svd+seq',time.time()-t0); Pv,_,Sv,Cv=feats(V); t0=time.time()
    from multiprocessing import Pool
    def vo(i): return spe(Cb[i].toarray().ravel()),spe(Cv[i].toarray().ravel())
    with Pool(2) as p: O=p.map(vo,range(17000),chunksize=200)
    Ob=np.array([o[0] for o in O]);Ov=np.array([o[1] for o in O]); print('voc',time.time()-t0)
    np.savez('data/fp.npz',Pb=Pb,Pv=Pv,Sb=Sb,Sv=Sv,Ob=Ob,Ov=Ov); print('hist std (vocab form)',Ob[:,:8].mean(0).round(4),Ob[:,:8].std(0).round(4)); print('PE mean/std vocab',Ob[:,8:].mean(0).round(3),Ob[:,8:].std(0).round(4),'seq',Sb[:,8:].mean(0).round(3),Sb[:,8:].std(0).round(4)); pickle.dump((cv,tf,svd,lf),open('data/fpm.pkl','wb')); print('evr',svd.explained_variance_ratio_.sum())
