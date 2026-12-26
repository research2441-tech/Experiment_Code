import sys;sys.path.insert(0,'.')
import net,net2; from net2 import *
R=[]
J=[('orig_mu4',lambda s:train('full',4,ep=12,seed=s)),('orig_mu32',lambda s:train('full',32,ep=12,seed=s)),('full',lambda s:train2('full',ep=15,seed=s)),('noent',lambda s:train2('noent',ep=15,seed=s)),('ent',lambda s:train2('ent',ep=15,seed=s)),('nomix',lambda s:train2('noent',mix=False,ep=15,seed=s)),('noquant',lambda s:train2('noent',q=0.,ep=15,seed=s)),('b32',lambda s:train2('noent',b=32,ep=15,seed=s)),('b128',lambda s:train2('noent',b=128,ep=15,seed=s)),('b256',lambda s:train2('noent',b=256,ep=15,seed=s))]
for s in range(3):
    for nm,f in J:
        t=time.time();ca,cb,cv,p=f(s);o=dist(ca,cb);r=rep(o);r.update(cfg=nm,seed=s,cv=cv,sec=time.time()-t);R.append(r);print(nm,s,round(r['f1'],4),round(r['auc'],4),round(r['f1_3'],4),round(time.time()-t),flush=True)
        if s==0: np.savez(f'data/code_{nm}.npz',ca=ca,cb=cb); pickle.dump(p,open(f'data/par_{nm}.pkl','wb'))
        pickle.dump(R,open('abl5.pkl','wb'))
