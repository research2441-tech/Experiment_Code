import sys;sys.path.insert(0,'.')
from det import *
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,roc_auc_score
DD={}
for w in range(5):
    a,b,c=split(F[F.week==w]);q=Q().fit(a[FE].values);DD[w]=dict(Za=q(a[FE].values),Zb=q(b[FE].values),Zc=q(c[FE].values),ya=(a.grp>0).astype(int).values,yb=(b.grp>0).astype(int).values,yc=(c.grp>0).astype(int).values,gc=c.grp.values,q=q)
json.dump({w:[[int(len(DD[w]['y'+k])),int(DD[w]['y'+k].sum())] for k in 'abc'] for w in range(5)},open('splits.json','w'))
def f(x):
    w,al,sd=x;D=DD[w];X,yy=smote(D['Za'],D['ya'],np.random.default_rng(sd))
    if al in ALG:
        t,cv,dv,wt,s=tr(al,X,yy,sd);ob,oc=pred(t,D['Zb']),pred(t,D['Zc']);ex=dict(cv=cv.tolist(),dv=dv.tolist(),theta=t.tolist(),W=wt.tolist())
    else:
        m={'LR':lambda:LogisticRegression(max_iter=2000,C=1),'RF':lambda:RandomForestClassifier(300,random_state=sd,n_jobs=1),'GB':lambda:HistGradientBoostingClassifier(random_state=sd)}[al]();t0=time.time();m.fit(X,yy);s=time.time()-t0;ob,oc=m.predict_proba(D['Zb'])[:,1],m.predict_proba(D['Zc'])[:,1];ex={}
    th=thr(ob,D['yb']);h=oc>=th;r=met(h,D['yc']);r.update(ap=average_precision_score(D['yc'],oc),auc=roc_auc_score(D['yc'],oc),sec=s,week=w,alg=al,seed=sd,th=float(th),**ex)
    for g in(1,2,3): r[f'h{g}']=int(h[D['gc']==g].sum())
    return r
if __name__=='__main__':
    J=[(w,al,sd) for sd in range(20) for w in range(5) for al in ALG]+[(w,al,sd) for sd in range(5) for w in range(5) for al in('LR','RF','GB')]
    with Pool(2) as p: R=p.map(f,J,chunksize=8)
    pd.DataFrame(R).to_pickle('main4.pkl'); r=pd.DataFrame(R)
    print(r.groupby('alg')[['acc','prec','rec','f1','mcc','fpr','ap','auc','sec']].mean().round(4).sort_values('f1'));print(r.pivot_table(index='week',columns='alg',values='f1').round(3)); print({g:[int((DD[w]['gc']==g).sum()) for w in range(5)] for g in range(4)})
