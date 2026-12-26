import sys;sys.path.insert(0,'.')
from net import *
def train2(kind,mix=True,ep=20,seed=0,bs=128,lr=1e-3,q=.05,H=8,b=64,noise=0.,ret=False):
    """temperature-scaled contrastive training on relaxed codes u=2h-1, with a quantization term"""
    a,bb=build(kind); d=a.shape[1]; p=init(jax.random.PRNGKey(seed),d,H=H,b=b); p['W3']=p['W3']/4; A=jnp.array(a[:12000]);Bv=jnp.array(bb[:12000])
    P=z['Pb'][:12000].astype('f4'); nn=np.empty((12000,20),int)
    for i in range(0,12000,2000): s=P[i:i+2000]@P.T; s[np.arange(len(s)),np.arange(i,i+len(s))]=-9; nn[i:i+2000]=np.argsort(-s,1)[:,:20]
    def loss(p,xa,xp,xn):
        u,v,w=[2*fwd(p,x,mix)-1 for x in(xa,xp,xn)]; S=jnp.concatenate([u@v.T,u@w.T],1)/b*16.; l=-(jax.nn.log_softmax(S,1)[jnp.arange(len(u)),jnp.arange(len(u))]).mean(); return l+q*sum((1-jnp.abs(x)).mean() for x in(u,v,w))+.1*(u.mean(0)**2).mean()
    vg=jax.value_and_grad(loss)
    @jax.jit
    def step(p,m,v,t,lr,xa,xp,xn):
        l,g=vg(p,xa,xp,xn); m=jax.tree.map(lambda m,g:.9*m+.1*g,m,g); v=jax.tree.map(lambda v,g:.999*v+.001*g*g,v,g); return jax.tree.map(lambda p,m,v:p-lr*(m/(1-.9**t))/(jnp.sqrt(v/(1-.999**t))+1e-8),p,m,v),m,v,l
    m=jax.tree.map(jnp.zeros_like,p);v=m;r=np.random.default_rng(seed);t=0;cv=[];vl=jax.jit(loss);vi=np.arange(12000,14500);Av,Bb=jnp.array(a[vi]),jnp.array(bb[vi]); n=12000//bs*ep
    for e in range(ep):
        o=r.permutation(12000);L=[]
        for i in range(0,12000-bs+1,bs):
            k=o[i:i+bs];t+=1;p,m,v,l=step(p,m,v,t,lr*.5*(1+np.cos(np.pi*t/n)),A[k],Bv[k],A[nn[k,r.integers(20,size=bs)]]);L.append(l)
        cv.append((float(np.mean(L)),float(np.mean([vl(p,Av[j:j+bs],Bb[j:j+bs],Av[(np.arange(j,j+bs)+700)%2500]) for j in range(0,2500-bs,bs)]))))
    f=jax.jit(lambda x:fwd(p,x,mix)); code=lambda x:np.concatenate([np.array(f(jnp.array(x[i:i+2000]))) for i in range(0,len(x),2000)])>=.5
    return code(a),code(bb),cv,{k:np.array(v) for k,v in p.items()}
PV=pickle.load(open('data/negp.pkl','rb'))
def dist(ca,cb,f=None):
    f=f or (lambda x,y:(x!=y).sum(1)); o={}
    for nm,(lo,hi),(hn,rn) in(('va',(12000,14500),PV[0]),('te',(14500,17000),PV[1])):
        i=np.arange(lo,hi); o[nm]=(f(ca[i],cb[i]),f(ca[hn[:,0]],ca[hn[:,1]]),f(ca[rn[:,0]],ca[rn[:,1]]))
    return o
def rep(o):
    f1=lambda q,t:(lambda tp,fp,fn:2*tp/(2*tp+fp+fn))((q[0]<=t).sum(),(q[1]<=t).sum()+(q[2]<=t).sum(),(q[0]>t).sum()); T=np.unique(np.r_[tuple(o['va'])]); T=T if len(T)<400 else np.quantile(T,np.linspace(0,1,400)); t=max(T,key=lambda t:f1(o['va'],t)); q=o['te']; y=np.r_[np.ones(len(q[0])),np.zeros(len(q[1])+len(q[2]))]
    ty=lab[14500:17000]; return dict(t=float(t),f1=float(f1(q,t)),prec=float((q[0]<=t).sum()/max(sum((x<=t).sum() for x in q),1)),rec=float((q[0]<=t).mean()),f1_3=float(f1(q,3)),auc=float(roc_auc_score(y,-np.r_[q[0],q[1],q[2]])),hardfp=float((q[1]<=t).mean()),**{names[k]:float((q[0][ty==k]<=t).mean()) for k in range(6)})
def simhash(T,X=None):
    cv,tf,svd,lf=pickle.load(open('data/fpm.pkl','rb')); r=np.random.default_rng(7); H=r.choice([-1.,1.],size=(len(cv.vocabulary_),64)); C=tf.transform(cv.transform([t.lower() for t in T])); return (C@H)>0
def minhash(T,k=128):
    r=np.random.default_rng(5); a=r.integers(1,2**31-1,k,dtype=np.uint64)|np.uint64(1); b=r.integers(0,2**31-1,k,dtype=np.uint64); M=np.uint64(2**61-1); o=np.empty((len(T),k),np.uint32)
    import zlib
    for i,t in enumerate(T):
        q=re.findall(r'\w+',t.lower()); h=np.array(list({zlib.crc32(' '.join(q[j:j+3]).encode()) for j in range(max(len(q)-2,1))}),dtype=np.uint64); o[i]=(((h[:,None]*a+b)>>np.uint64(11))&np.uint64(0xffffffff)).min(0).astype(np.uint32)
    return o
if __name__=='__main__':
    print('svdcos',rep(dist(z['Pb'],z['Pv'],lambda x,y:1-(x*y).sum(1)))); r=np.random.default_rng(1);Rr=r.normal(size=(114,64)); print('svd sign',rep(dist(z['Pb']@Rr>0,z['Pv']@Rr>0)))
    c=simhash(B),simhash(V); print('simhash',rep(dist(*c))); m=minhash(B),minhash(V); print('minhash',rep(dist(*m,lambda x,y:1-(x==y).mean(1)))); np.savez('data/base5.npz',sa=c[0],sb=c[1],ma=m[0],mb=m[1])
    for k in('full','noent','seq'): t=time.time();ca,cb,cvv,p=train2(k,ep=10);print(k,rep(dist(ca,cb)),cvv[-1],round(time.time()-t),flush=True)
