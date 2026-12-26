import sys;sys.path.insert(0,'.')
from arch import *; import dd,dhe,zlib,pandas as pd
import lzma
ids=np.load('data/cnt.npz')['ids'];J=np.fromfile('data/J.bin',np.uint8);R=np.fromfile('data/R.bin',np.float32);W=pickle.load(open('data/wtext.pkl','rb'));out=[];GATE=.25
nm=['boilerplate','numbers','truncated']
for pol in('0','4','5','5m3'):
    for run in range(3):
        o=[int(x) for x in open(f'crawl/{pol}_{run}.txt').read().split('\nO')[1].split()];rg=np.random.default_rng(100+run);dd.rng=np.random.default_rng(200+run);al=np.random.default_rng(9).random(len(R))<.2856 # 22.2 % of delivered pages are second copies
        T=[];src=[];dup=[]
        for u in o:
            if len(T)>=10000:break
            t=W.get(int(ids[u]),'');T.append(t);src.append(u);dup.append(0)
            if al[u] and len(T)<10000: T.append(dd.VAR[nm[rg.integers(3)]](t) if len(t)>200 else t);src.append(u);dup.append(1)
        src=np.array(src);dup=np.array(dup);sz=np.array([len(t.encode()) for t in T]);rel=J[src]==1;gate=R[src]>=GATE
        gz=lambda ix:sum(len(zlib.compress(T[i].encode(),9)) for i in ix)
        r=dict(pol=pol,run=run,req=len(T),distinct=int((dup==0).sum()),rel=int(rel.sum()),urel=int((rel&(dup==0)).sum()),raw=int(sz.sum()),dupshare=float(dup.mean()))
        r['gz_all']=gz(range(len(T)));g=np.nonzero(gate)[0];r['gate_n']=len(g);r['gate_rel']=int(rel[g].sum());r['gate_urel']=int((rel&(dup==0))[g].sum());r['raw_gate']=int(sz[g].sum());r['gz_gate']=gz(g)
        def dd2(ix):
            t0=time.time();S=[T[i] for i in ix];C=codes(S);t1=time.time();M=minhash(S);t2=time.time();P=cands(C,14);P=P[(M[P[:,0]]==M[P[:,1]]).mean(1)>=.2];k,rep=dedup(len(S),P);t3=time.time();ix=np.array(ix);rem=~k
            ok=rem&(src[ix]==src[ix[rep]]);return ix[k],dict(removed=int(rem.sum()),ok=int(ok.sum()),true=int(pd.Series(src[ix]).duplicated().sum()),lost=int((rem&~ok&rel[ix]).sum()),t_code=t1-t0,t_mh=t2-t1,t_pair=t3-t2),[(int(ix[a]),int(ix[rep[a]])) for a in np.nonzero(rem&~ok)[0][:6]]
        k,x,bad=dd2(g);r.update({'d_'+a:b for a,b in x.items()});r['raw_dd']=int(sz[k].sum());r['gz_dd']=gz(k);r['keep_n']=len(k);r['keep_urel']=int(len(set(src[k][rel[k]])))
        t0=time.time();E=dhe.DHE([T[i] for i in k[:1500]]);t1=time.time();en=[E.enc(T[i],mode='best')[0] for i in k];t2=time.time();r['dhe_dd']=sum(map(len,en))+E.sd;r['sd']=E.sd;r['t_dict']=t1-t0;r['t_enc']=t2-t1;assert all(E.deco(en[j])==T[k[j]] for j in range(0,len(k),max(1,len(k)//60)))
        en0=[E.enc(T[i])[0] for i in k];r['dhe0_dd']=sum(map(len,en0))+E.sd;out.append(r);print(r,flush=True)
        if pol=='5' and run==0:
            import pickle as pk_;TT=pk_.load(open('data/titles.pkl','rb'));print([(TT[int(ids[src[a]])],TT[int(ids[src[b]])]) for a,b in bad])
json.dump(out,open('pipe6.json','w'))
