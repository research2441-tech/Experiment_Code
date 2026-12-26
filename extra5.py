import sys;sys.path.insert(0,'.')
from arch import *; import pandas as pd,dd
from scipy.stats import binom
z=np.load('data/code_noent.npz')
exec(open('coll5.py').read().split("t0=time.time();C=codes(T)")[0].split('import pandas as pd, dd')[1])
C=codes(T);M=minhash(T);first={}
P=cands(C,14);J_=(M[P[:,0]]==M[P[:,1]]).mean(1);k,rep=dedup(n,P[J_>=.2]);print('two-stage recall by kind',{nm[q]:round(float((~k[(kind==q)]).mean()),3) for q in range(6)})
P2=mhpairs(M,.25);k2,_=dedup(n,P2);print('minhash',{nm[q]:round(float((~k2[(kind==q)]).mean()),3) for q in range(6)})
b=C.mean(0);print('bit means',b.min(),b.max());
r=np.random.default_rng(0);a,c=r.integers(0,n,4000000),r.integers(0,n,4000000);m=a!=c;K=pk(C);h=np.bitwise_count(K[a[m]]^K[c[m]]);
for t in(3,6,9,12,14): print(t,'binom',binom.cdf(t,64,.5),'observed',(h<=t).mean())
print('mean,std dist',h.mean(),h.std(),'eff bits',h.mean()*(1-h.mean()/64)/h.std()**2*64/64, 'N_eff',(.25*64**2/h.var()/64)*1)
pos={}
for i in range(n):
    if kind[i]<0: pos[o[i]]=i
def rk(k): return {nm[q]:round(float(np.mean([not(k[i] and k[pos[o[i]]]) for i in np.nonzero(kind==q)[0]])),3) for q in range(6)}
print('two',rk(k));print('minhash',rk(k2))
kc,_=dedup(n,cands(C,3));print('code3',rk(kc));S=simh(T);ks,_=dedup(n,cands(S,10));print('sim10',rk(ks))
import dhe
E=dhe.DHE(pd.read_parquet('data/c5.parquet').text.iloc[:12000].tolist());t='Heavy rain flooded parts of the city on Monday, officials said. The heavy rain is expected to continue until Wednesday.'
c,raw=E and dhe.index(t,E.D);print([(E.inv.get(int(v),'ESC'),int(v),int(E.L[v])) for v in c],raw,'bits',sum(int(E.L[v]) for v in c),'chars',len(t),dhe.ent(c),len(E.lz(c)),len(E.huf(c)),len(zlib.compress(t.encode(),9)))
