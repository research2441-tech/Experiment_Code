# link graph: CSR over all pages, topic relevance and judge
import numpy as np, pickle, re, sys
sys.path.insert(0,'.'); from graph import T,ALL
z=np.load('data/edges.npz'); TT=pickle.load(open('data/titles.pkl','rb')); ids=np.array(sorted(TT),dtype=np.uint32); N=len(ids); print('pages',N,'links',len(z['s']))
s=np.searchsorted(ids,z['s']); dd=np.searchsorted(ids,z['d']); ok=(dd<N)&(ids[np.minimum(dd,N-1)]==z['d'])&(s!=dd); s=s[ok].astype(np.int64);dd=dd[ok].astype(np.int64);c=z['c'][ok]
K=len(T); r=z['r']; pi=np.searchsorted(ids,r[:,0]); grp=r[:,2]; # 0 lead,2 heading,4 body
cnt=np.zeros((3,N,K),np.uint16)  # title,heading,body(+lead)
body=(grp==0)|(grp==4); np.add.at(cnt[2],(pi[body],r[body,1]),1); np.add.at(cnt[1],(pi[grp==2],r[grp==2,1]),1)
lead=np.zeros((N,K),np.uint16); np.add.at(lead,(pi[grp==0],r[grp==0,1]),1)
for i,p in enumerate(ids):
    for m in ALL.finditer(TT[int(p)].replace('_',' ').lower()): cnt[0][i,m.lastindex-1]+=1
np.savez('data/cnt.npz',cnt=cnt,lead=lead,ids=ids)
key=s*N+dd; o=np.argsort(key,kind='stable'); key=key[o]; c=c[o]; u,ix=np.unique(key,return_index=True); 
an=np.maximum.reduceat(c,ix); S=(u//N); D=(u%N).astype(np.int32); ptr=np.searchsorted(S,np.arange(N+1)); np.savez('data/csr.npz',ptr=ptr,dst=D,an=an.astype(np.int32)); print('unique links',len(D),'mean out',len(D)/N,'anchors with topic term',(an>0).sum())
df=(cnt.sum(0)>0).sum(0)
for (n,_),v in zip(T,df): print(n,v,end='; ')
