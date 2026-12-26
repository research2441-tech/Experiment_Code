import sys;sys.path.insert(0,'.')
import numpy as np,pickle,re,time,zlib,json,hashlib
_cv,_tf,_svd,_lf=pickle.load(open('data/fpm.pkl','rb')); TP=r'\w+|[^\w\s]+'
PR=pickle.load(open('data/par_noent.pkl','rb'))
def codes(T):
    P=_svd.transform(_tf.transform(_cv.transform([' '.join(re.findall(TP,t.lower())[:512]) for t in T]))); x=8*P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-9); p=PR; o=[]
    for i in range(0,len(x),2000):
        z=x[i:i+2000]@p['W1'].T+p['b1']; h=np.einsum('hij,nj->nhi',p['U'],z)*np.einsum('hij,nj->nhi',p['V'],z); q=z+h.reshape(len(z),-1)@p['W2'].T+p['b2']; q=(q-q.mean(1,keepdims=True))/(q.std(1,keepdims=True)+1e-5)*p['g']+p['bt']; o.append(q@p['W3'].T+p['b3']>=0)
    return np.concatenate(o)
pk=lambda c:np.packbits(c,1).view(np.uint64).ravel()
def simh(T):
    r=np.random.default_rng(7);H=r.choice([-1.,1.],size=(len(_cv.vocabulary_),64));return (_tf.transform(_cv.transform([t.lower() for t in T]))@H)>0
from net2 import minhash
def cands(c,t,B=2000):
    """all pairs i<j with Hamming distance <= t"""
    k=pk(c);out=[]
    for i in range(0,len(k),B):
        d=np.bitwise_count(k[i:i+B,None]^k[None,:]);a,b=np.nonzero(d<=t);a=a+i;m=a<b;out.append(np.c_[a[m],b[m]])
    return np.concatenate(out)
def mhpairs(M,thr,bands=32):
    r=M.shape[1]//bands;S=set()
    for b in range(bands):
        g={}
        for i,h in enumerate(map(bytes,M[:,b*r:(b+1)*r].copy())): g.setdefault(h,[]).append(i)
        for v in g.values():
            if 1<len(v)<400: S.update((v[x],v[y]) for x in range(len(v)) for y in range(x+1,len(v)))
    P=np.array(sorted(S)).reshape(-1,2);return P[(M[P[:,0]]==M[P[:,1]]).mean(1)>=thr] if len(P) else P
def dedup(n,P):
    """keep-first: a page goes if it matches an earlier page that is kept"""
    adj={}
    for a,b in P: adj.setdefault(int(b),[]).append(int(a))
    keep=np.ones(n,bool);rep=np.arange(n)
    for j in range(n):
        for a in sorted(adj.get(j,())):
            if keep[a]: keep[j]=False;rep[j]=a;break
    return keep,rep
