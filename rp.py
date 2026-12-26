import sys;sys.path.insert(0,'.')
import net, net2
from net2 import *
from sklearn.feature_extraction.text import HashingVectorizer
def rpfeat(T,d,ng=(1,2),fit=None):
    hv=HashingVectorizer(n_features=2**18,ngram_range=ng,token_pattern=r'\w+',alternate_sign=False,norm=None,dtype=np.float32); X=hv.transform(T); X.data=1+np.log(X.data)
    if fit is None: df=np.asarray((X[:12000]>0).sum(0)).ravel(); fit=np.log((12001)/(df+1)).astype('f4')
    X=X.multiply(fit).tocsr(); r=np.random.default_rng(11); out=np.zeros((X.shape[0],d),'f4'); 
    g=r.integers(0,d,2**18); s=r.choice([-1.,1.],2**18).astype('f4')  # count-sketch projection, three hashes
    import scipy.sparse as sp
    for q in range(3):
        g=r.integers(0,d,2**18); s=r.choice([-1.,1.],2**18).astype('f4'); out+=X@sp.csr_matrix((s,(np.arange(2**18),g)),shape=(2**18,d))
    out=np.asarray(out,dtype="f4"); return out/(np.linalg.norm(out,axis=1,keepdims=True)+1e-9),fit
if __name__=='__main__':
  for d,ng in((512,(1,1)),(1024,(1,1)),(1024,(1,2))):
    a,fit=rpfeat(B,d,ng);b,_=rpfeat(V,d,ng,fit); print(d,ng,'cos',{k:round(v,4) for k,v in rep(dist(a,b,lambda x,y:1-(x*y).sum(1))).items()})
    net.build=net2.build=lambda kind:(a*np.sqrt(d),b*np.sqrt(d))
    for ep in(10,25):
        t=time.time();ca,cb,cvv,p=train2('x',ep=ep);print('  net ep',ep,{k:round(v,4) for k,v in rep(dist(ca,cb)).items()},cvv[-1],round(time.time()-t),flush=True)
