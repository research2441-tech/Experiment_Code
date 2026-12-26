import numpy as np, jax, jax.numpy as jnp, pickle, time, sys, json, re, hashlib
from sklearn.metrics import roc_auc_score
z=np.load('data/fp.npz'); B,V,lab,names=pickle.load(open('data/c5pairs.pkl','rb'))
def build(kind):
    f={'full':lambda P,O,S:np.c_[O*1.,P*8],'seq':lambda P,O,S:np.c_[S,P*8],'noent':lambda P,O,S:P*8,'ent':lambda P,O,S:O*1.,'entseq':lambda P,O,S:S}[kind]
    a,b=f(z['Pb'],z['Ob'],z['Sb']),f(z['Pv'],z['Ov'],z['Sv']); m,s=a[:12000].mean(0),a[:12000].std(0)+1e-6
    if kind in('ent','entseq'): return ((a-m)/s).astype('f4'),((b-m)/s).astype('f4')
    k=a.shape[1]-114; 
    if k: a[:,:k]=(a[:,:k]-m[:k])/s[:k];b[:,:k]=(b[:,:k]-m[:k])/s[:k]
    return a.astype('f4'),b.astype('f4')
def init(key,d,D=256,H=8,Dp=32,b=64):
    k=jax.random.split(key,6); g=lambda k,s:jax.random.normal(k,s)/np.sqrt(s[-1]); return dict(W1=g(k[0],(D,d)),b1=jnp.zeros(D),U=g(k[1],(H,Dp,D)),V=g(k[2],(H,Dp,D)),W2=g(k[3],(D,H*Dp)),b2=jnp.zeros(D),g=jnp.ones(D),bt=jnp.zeros(D),W3=g(k[4],(b,D))*2,b3=jnp.zeros(b))
def fwd(p,x,mix=True):
    zz=x@p['W1'].T+p['b1']; h=jnp.einsum('hij,nj->nhi',p['U'],zz)*jnp.einsum('hij,nj->nhi',p['V'],zz); m=h.reshape(len(x),-1)@p['W2'].T+p['b2']; q=zz+m if mix else zz; q=(q-q.mean(1,keepdims=True))/(q.std(1,keepdims=True)+1e-5)*p['g']+p['bt']; return jax.nn.sigmoid(q@p['W3'].T+p['b3'])
def ste(h): return h+jax.lax.stop_gradient((h>=.5).astype(h.dtype)-h)
def train(kind,mu,mix=True,ep=40,seed=0,bs=64,lr=1e-3,hard=True):
    a,b=build(kind); d=a.shape[1]; p=init(jax.random.PRNGKey(seed),d); A=jnp.array(a[:12000]);Bv=jnp.array(b[:12000])
    # hard negatives: a random one of the 20 nearest other documents in the SVD space
    P=z['Pb'][:12000].astype('f4'); nn=np.empty((12000,20),int)
    for i in range(0,12000,2000): s=P[i:i+2000]@P.T; s[np.arange(len(s)),np.arange(i,i+len(s))]=-9; nn[i:i+2000]=np.argpartition(-s,20,1)[:,:20]
    dup=(P*P[nn[:,0]]).sum(1)>.98
    def loss(p,xa,xp,xn,xr):
        ha,hp,hn,hr=[ste(fwd(p,x,mix)) for x in(xa,xp,xn,xr)]; dd=lambda u,v:jnp.abs(u-v).sum(1); return dd(ha,hp).mean()+.5*jnp.maximum(0,mu-dd(ha,hn)).mean()+.5*jnp.maximum(0,mu-dd(ha,hr)).mean()
    vg=jax.value_and_grad(loss)
    @jax.jit
    def step(p,m,v,t,xa,xp,xn,xr):
        l,g=vg(p,xa,xp,xn,xr); m=jax.tree.map(lambda m,g:.9*m+.1*g,m,g); v=jax.tree.map(lambda v,g:.999*v+.001*g*g,v,g); p=jax.tree.map(lambda p,m,v:p-lr*(m/(1-.9**t))/(jnp.sqrt(v/(1-.999**t))+1e-8),p,m,v); return p,m,v,l
    m=jax.tree.map(jnp.zeros_like,p);v=jax.tree.map(jnp.zeros_like,p);r=np.random.default_rng(seed);t=0;cv=[]; vl=jax.jit(loss); vi=np.arange(12000,14500); Av,Bvv=jnp.array(a[vi]),jnp.array(b[vi]); rv=np.random.default_rng(1).permutation(2500)
    for e in range(ep):
        o=r.permutation(12000);L=[]
        for i in range(0,12000-bs+1,bs):
            k=o[i:i+bs];t+=1;p,m,v,l=step(p,m,v,t,A[k],Bv[k],A[nn[k,r.integers(20,size=bs)]],A[r.integers(12000,size=bs)]);L.append(l)
        cv.append((float(np.mean(L)),float(vl(p,Av,Bvv,Av[rv],Av[np.roll(rv,1)]))))
    f=jax.jit(lambda x:fwd(p,x,mix)); code=lambda x:np.concatenate([np.array(f(jnp.array(x[i:i+2000]))) for i in range(0,len(x),2000)])>=.5
    return code(a),code(b),cv,{k:np.array(v) for k,v in p.items()}
# ---------- evaluation pairs
P=z['Pb'];
def shs(t): q=re.findall(r'\w+',t.lower()); return {' '.join(q[i:i+5]) for i in range(len(q)-4)}
def pairs(lo,hi):
    ix=np.arange(lo,hi); s=P[ix]@P[ix].T; np.fill_diagonal(s,-9); top=np.argsort(-s,1)[:,:3]; hn=[]
    for i in range(len(ix)):
        for j in top[i]:
            a,b=shs(B[ix[i]]),shs(B[ix[j]]); 
            if len(a&b)/max(len(a|b),1)<.1: hn.append((ix[i],ix[j])); break
    r=np.random.default_rng(3); rn=[(i,j) for i,j in zip(ix,r.permutation(ix)) if i!=j]; return np.array(hn),np.array(rn)
if __name__=='__main__':
    PV=pairs(12000,14500),pairs(14500,17000); pickle.dump(PV,open('data/negp.pkl','wb'))
    def ev(ca,cb):
        o={}
        for nm,(lo,hi),(hn,rn) in(('va',(12000,14500),PV[0]),('te',(14500,17000),PV[1])):
            i=np.arange(lo,hi); o[nm]=((ca[i]!=cb[i]).sum(1),(ca[hn[:,0]]!=ca[hn[:,1]]).sum(1),(ca[rn[:,0]]!=ca[rn[:,1]]).sum(1))
        return o
    def rep(o):
        f1=lambda q,t:(lambda tp,fp,fn:2*tp/(2*tp+fp+fn))((q[0]<=t).sum(),(q[1]<=t).sum()+(q[2]<=t).sum(),(q[0]>t).sum()); T=range(0,64); t=max(T,key=lambda t:f1(o['va'],t)); q=o['te']; y=np.r_[np.ones(len(q[0])),np.zeros(len(q[1])+len(q[2]))]; s=-np.r_[q[0],q[1],q[2]]; return dict(t=int(t),f1=f1(q,t),f1_3=f1(q,3),auc=roc_auc_score(y,s),auch=roc_auc_score(np.r_[np.ones(len(q[0])),np.zeros(len(q[1]))],-np.r_[q[0],q[1]]),pos=float(q[0].mean()),hard=float(q[1].mean()),rand=float(q[2].mean()))
    for k,mu in(('full',4),('full',16),('full',24),('full',32),('seq',24),('noent',24),('ent',24),('entseq',24)):
        t=time.time();ca,cb,cvv,p=train(k,mu,ep=12);print(k,mu,{a:round(b,4) for a,b in rep(ev(ca,cb)).items()},cvv[-1],round(time.time()-t),flush=True)
