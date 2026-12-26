import numpy as np, pandas as pd, ctypes as C, sys, json, time
from sklearn.neighbors import NearestNeighbors
L=C.CDLL('opt.so'); f_=np.ctypeslib.ndpointer(np.float32); d_=np.ctypeslib.ndpointer(np.float64); i_=np.ctypeslib.ndpointer(np.int32)
L.train.argtypes=[C.c_int,C.c_int,C.c_uint64,f_,i_,C.c_int,C.c_int,d_,d_,d_,d_,d_]; L.predict.argtypes=[f_,C.c_int,C.c_int,d_,f_]
F=pd.read_parquet('data/feat.parquet').sort_values('t0'); FE=list(F.columns[:F.columns.get_loc('grp')]); ALG=['SO','QSO','WSO','IWQSO','PSO','QPSO','DE','GWO','RS']
class Q:
    def fit(s,X): s.q=np.quantile(X,np.linspace(0,1,201),axis=0); return s
    def __call__(s,X):
        o=np.empty_like(X,dtype=np.float32); g=np.linspace(0,1,201)
        for j in range(X.shape[1]):
            u,i0=np.unique(s.q[:,j],return_index=True); i1=np.r_[i0[1:]-1,200]; o[:,j]=np.interp(X[:,j],u,(g[i0]+g[i1])/2) if len(u)>1 else .5
        return o
def smote(X,y,r):
    A=X[y==1]; k=int((y==0).sum())-len(A)
    if k<=0: return X,y
    nb=NearestNeighbors(n_neighbors=6).fit(A).kneighbors(A,return_distance=False)[:,1:]; i=r.integers(len(A),size=k); j=nb[i,r.integers(5,size=k)]; N=A[i]+r.random((k,1))*(A[j]-A[i]); return np.vstack([X,N]).astype(np.float32),np.r_[y,np.ones(k,int)]
def met(h,y):
    tp=(h&(y==1)).sum();fp=(h&(y==0)).sum();fn=((~h)&(y==1)).sum();tn=((~h)&(y==0)).sum();p=tp/max(tp+fp,1);r=tp/max(tp+fn,1);mc=(tp*tn-fp*fn)/np.sqrt(float(max((tp+fp),1))*max(tp+fn,1)*max(tn+fp,1)*max(tn+fn,1))
    return dict(acc=(tp+tn)/len(y),prec=p,rec=r,f1=2*p*r/max(p+r,1e-9),mcc=mc,fpr=fp/max(fp+tn,1))
def pred(t,Z): o=np.empty(len(Z),np.float32); L.predict(np.asfortranarray(Z.astype(np.float32)).T.ravel().copy() if False else np.ascontiguousarray(Z.T,dtype=np.float32).ravel(),len(Z),Z.shape[1],t,o); return o
def tr(alg,Z,y,seed,T=200):
    d=Z.shape[1];b=np.zeros(2*d+1);cv=np.zeros(T);dv=np.zeros(T);w=np.zeros(d);s=np.zeros(1);L.train(ALG.index(alg) if isinstance(alg,str) else alg,T,seed,np.ascontiguousarray(Z.T,dtype=np.float32).ravel(),y.astype(np.int32),len(Z),d,b,cv,dv,w,s); return b,cv,dv,w,s[0]
def thr(o,y): # threshold with best F1 on validation, midpoint of the best plateau
    c=np.unique(np.quantile(o,np.linspace(0,1,801))); f=np.array([met(o>=t,y)['f1'] for t in c]); k=np.nonzero(f>=f.max()-1e-9)[0]; return c[k[len(k)//2]]
def split(D): n=len(D); a,b=int(.7*n),int(.85*n); return D.iloc[:a],D.iloc[a:b],D.iloc[b:]
