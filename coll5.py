import sys;sys.path.insert(0,'.')
from arch import *; import pandas as pd, dd
def jac(a,b):
    f=lambda t:(lambda q:{' '.join(q[i:i+5]) for i in range(len(q)-4)})(re.findall(r'\w+',t.lower()));a,b=f(a),f(b);return len(a&b)/max(len(a|b),1)
X=pd.read_parquet('data/c5.parquet').text.iloc[17000:37000].tolist();r=np.random.default_rng(5);nv=5714;src=r.choice(20000,nv,replace=False);dd.rng=np.random.default_rng(6);nm=list(dd.VAR);ty=np.arange(nv)%6
T=X+[dd.VAR[nm[k]](X[s]) for k,s in zip(ty,src)];o=np.r_[np.arange(20000),src];kind=np.r_[-np.ones(20000,int),ty]
p=r.permutation(len(T));T=[T[i] for i in p];o=o[p];kind=kind[p];n=len(T);sz=np.array([len(t.encode()) for t in T])
t0=time.time();C=codes(T);tc=time.time()-t0;t0=time.time();S=simh(T);ts=time.time()-t0;t0=time.time();M=minhash(T);tm=time.time()-t0;print('docs/s code',n/tc,'simhash',n/ts,'minhash',n/tm)
first={};dupid=np.zeros(n,bool)
for i in range(n):
    if o[i] in first: dupid[i]=True
    else: first[o[i]]=i
# natural duplicates among originals
MP=mhpairs(M,.25);nat=[(a,b) for a,b in MP if o[a]!=o[b] and jac(T[a],T[b])>=.5];par=dict()
def fd(x):
    while par.get(x,x)!=x:x=par[x]
    return x
for a,b in nat: par[fd(o[a])]=fd(o[b])
grp=np.array([fd(x) for x in o]);u=pd.Series(grp).duplicated().values;print('n',n,'planted dup',dupid.sum(),'incl natural',u.sum(),'share',u.mean(),'bytes share',sz[u].sum()/sz.sum())
res={}
def ev(name,P):
    keep,rep=dedup(n,P);rem=~keep;good=rem&(grp==grp[rep]);r_=dict(removed=int(rem.sum()),precision=float(good.sum()/max(rem.sum(),1)),recall=float(good.sum()/u.sum()),bytes_saved=float(sz[rem].sum()/sz.sum()),wrong=int((rem&~good).sum()),pairs=len(P));res[name]=r_;print(name,{k:round(v,4) for k,v in r_.items()},flush=True)
h=pd.Series([hashlib.md5(t.encode()).digest() for t in T]);G={};ex=[]
for i,x in enumerate(h):
    if x in G: ex.append((G[x],i))
    else: G[x]=i
ev('checksum',np.array(ex).reshape(-1,2))
for t in(3,6,9): ev(f'code{t}',cands(C,t))
for t in(3,10,14,19): ev(f'simhash{t}',cands(S,t))
for t in(.125,.25,.4): ev(f'minhash{t}',mhpairs(M,t))
for t in(9,14,18):
    P=cands(C,t);k=(M[P[:,0]]==M[P[:,1]]).mean(1)>=.125;ev(f'hybrid{t}',P[k]);res[f'hybrid{t}']['cand']=len(P)
for t in(20,):
    P=cands(S,t);k=(M[P[:,0]]==M[P[:,1]]).mean(1)>=.125;ev(f'shybrid{t}',P[k]);res[f'shybrid{t}']['cand']=len(P)
res['meta']=dict(n=n,dup=int(u.sum()),share=float(u.mean()),bshare=float(sz[u].sum()/sz.sum()),raw=int(sz.sum()),speed=dict(code=n/tc,simhash=n/ts,minhash=n/tm));json.dump(res,open('coll5.json','w'))
g=[]
for t in(9,12,14,16,18):
    P=cands(C,t);j=(M[P[:,0]]==M[P[:,1]]).mean(1)
    for q in(.125,.2,.3,.4,.5):
        k,rep=dedup(n,P[j>=q]);rem=~k;gd=rem&(grp==grp[rep]);pr_,rc=gd.sum()/rem.sum(),gd.sum()/u.sum();g.append((t,q,float(pr_),float(rc),float(2*pr_*rc/(pr_+rc)),len(P)))
print(pd.DataFrame(g,columns=['t','q','p','r','f1','cand']).pivot(index='t',columns='q',values='f1').round(4));res['grid']=g
# collection size effect
ze=[]
for N in(500,1000,2000,4000,8000,16000,25714):
    for nmx,c,t in(('code',C,9),('simhash',S,14)):
        ps=cands(c[:N],t);bad=np.array([grp[a]!=grp[b] for a,b in ps]).sum();ze.append((nmx,N,len(ps),int(bad)))
print(ze);res['size']=ze;json.dump(res,open('coll5.json','w'))
