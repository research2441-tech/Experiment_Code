import numpy as np,json,collections
J=np.fromfile('data/J.bin',np.uint8);R=np.fromfile('data/R.bin',np.float32);ptr=np.fromfile('data/ptr.bin',np.int64);dst=np.fromfile('data/dst.bin',np.int32);an=np.fromfile('data/an.bin',np.float32);N=len(J);src=np.repeat(np.arange(N,dtype=np.int32),np.diff(ptr))
rs=J[src]==1;ind=np.bincount(dst,minlength=N);inr=np.bincount(dst[rs],minlength=N);ina=np.bincount(dst[(an>0)],minlength=N);rel=np.nonzero(J)[0];print('relevant with no in-link from relevant',(inr[rel]==0).mean(),'no in-link at all',(ind[rel]==0).mean(),'median inlinks',np.median(ind[rel]))
rd=lambda t,r:np.array([int(x) for x in open(f'crawl/{t}_{r}.txt').read().split('\nO')[1].split()])
F={};out={}
for t in('5','5m3','4','2'):
    S=[set(o[J[o]==1].tolist()) for o in(rd(t,r) for r in range(10))];F[t]=S;ov=[len(S[i]&S[j])/len(S[i]|S[j]) for i in range(10) for j in range(i)];print(t,'overlap of relevant found between runs',np.mean(ov).round(3),'in all runs',len(set.intersection(*S)),'in any',len(set.union(*S)))
bins=[0,1,2,3,5,10,20,50,1e9];B=np.digitize(inr[rel],bins)-1
for t in F:
    f=np.mean([np.isin(rel,list(s)) for s in F[t]],0);out[t]=[float(f[B==b].mean()) for b in range(8)]
print([int((B==b).sum()) for b in range(8)],out)
print('union of 5m3 and 4',len(F['5m3'][0]|F['4'][0]),len(F['5m3'][0]),len(F['4'][0]),len(F['5'][0]&F['4'][0]))
# hop distance from seeds
for r in range(3):
    s=rd('4',r)[:5];d=np.full(N,99,np.int8);d[s]=0;fr=s
    for h in range(1,7):
        nx=np.unique(np.concatenate([dst[ptr[u]:ptr[u+1]] for u in fr])) if len(fr)<3e6 else None
        nx=nx[d[nx]==99];d[nx]=h;fr=nx
        if len(fr)==0:break
    print(r,'hops of relevant',np.bincount(np.minimum(d[rel],7),minlength=8).tolist(),'all',np.bincount(np.minimum(d,7),minlength=8).tolist())
# chance of R: anchor share
o=rd('5',0);print('AR rel',R[rel].mean(),'share R>=.25 among rel',(R[rel]>=.25).mean())
json.dump(dict(bins=[int((B==b).sum()) for b in range(8)],f=out),open('extra6.json','w'))
