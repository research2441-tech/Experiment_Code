import sys;sys.path.insert(0,'.')
from main4 import *
import warnings;warnings.filterwarnings('ignore')
def fitm(al,X,yy,sd):
    if al in ALG: t,*_=tr(al,X,yy,sd); return lambda Z:pred(t,Z)
    m={'LR':LogisticRegression(max_iter=2000),'GB':HistGradientBoostingClassifier(random_state=sd),'RF':RandomForestClassifier(200,random_state=sd)}[al].fit(X,yy); return lambda Z:m.predict_proba(Z)[:,1]
def nosm(x): # class mix kept
    w,sd=x;D=DD[w];t,*_=tr('IWQSO',D['Za'],D['ya'],sd);th=thr(pred(t,D['Zb']),D['yb']);r=met(pred(t,D['Zc'])>=th,D['yc']);r.update(week=w,seed=sd);return r
def drift(x):
    al,sd=x;a,b,c=split(F[F.week==0]);D=DD[0];X,yy=smote(D['Za'],D['ya'],np.random.default_rng(sd));f=fitm(al,X,yy,sd);th=thr(f(D['Zb']),D['yb']);o=[]
    hc=np.zeros(4);nc=np.zeros(4)
    for w in range(5):
        G=c if w==0 else F[F.week==w];Z=D['q'](G[FE].values);h=f(Z)>=th;r=met(h,(G.grp>0).astype(int).values);r.update(alg=al,seed=sd,week=w);o.append(r)
        if w: 
            for g in range(4): hc[g]+=h[(G.grp==g).values].sum();nc[g]+=(G.grp==g).sum()
    return o,(al,sd,hc.tolist(),nc.tolist())
SETS={'referrer':['no_referrer'],'timing':['rate','gap_mean','gap_std','zero_gap','gap_cv','burst','duration'],'assets':['page_share','image_share','static_share','ajax_share','same_type','path_entropy','bytes_mean','bytes_std']}
def evade(x):
    al,sd=x;w=sd%5;a,b,c=split(F[F.week==w]);D=DD[w];X,yy=smote(D['Za'],D['ya'],np.random.default_rng(sd));f=fitm(al,X,yy,sd);th=thr(f(D['Zb']),D['yb']);hum=a[a.grp==0][FE];R=c[c.grp>0][FE].copy();rg=np.random.default_rng(sd);o=[]
    for nm,ss in(('referrer',['referrer']),('timing',['timing']),('both',['referrer','timing']),('all',['referrer','timing','assets'])):
        for s in(0,.25,.5,.75,1.):
            Q2=R.copy();H=hum.iloc[rg.integers(len(hum),size=len(R))]
            for k in ss:
                for ft in SETS[k]: Q2[ft]=(1-s)*R[ft].values+s*H[ft].values
            o.append((al,sd,nm,s,float((f(D['q'](Q2.values))>=th).mean())))
    return o
if __name__=='__main__':
    with Pool(2) as p:
        a=pd.DataFrame(p.map(nosm,[(w,s) for w in range(5) for s in range(10)]));print('IWQSO without SMOTE',a[['acc','prec','rec','f1','mcc','fpr']].mean().round(4).to_dict())
        d=p.map(drift,[(al,s) for al in('IWQSO','SO','GWO','LR','GB') for s in range(10)]);dr=pd.DataFrame(sum((x[0] for x in d),[]));print(dr.pivot_table(index='week',columns='alg',values='f1').round(3));g={}
        for _,(al,sd,h,n) in d: g.setdefault(al,[]).append(np.array(h)/np.array(n))
        g={k:np.mean(v,0).round(3).tolist() for k,v in g.items()};print('flag rate person/declared/script/disguised',g,d[0][1][3])
        e=pd.DataFrame(sum(p.map(evade,[(al,s) for al in('IWQSO','LR','GB') for s in range(10)]),[]),columns=['alg','seed','set','s','rec']);print(e.pivot_table(index=['set','s'],columns='alg',values='rec').round(3))
    r=pd.read_pickle('main4.pkl');i=r[r.alg=='IWQSO'];W=np.array(i.W.tolist());Th=np.array(i.theta.tolist());d_=len(FE);C=np.abs(Th[:,:d_]);C/=C.sum(1,keepdims=True)
    print(pd.DataFrame({'W':W.mean(0),'absw':C.mean(0),'sd':C.std(0)},index=FE).sort_values('absw',ascending=False).round(3).to_string())
    Z=np.vstack([DD[w]['Zc'] for w in range(5)]);Z=np.tile(Z,(10,1));lat={}
    t0=time.perf_counter();pred(Th[0],Z);lat['IWQSO batch us']=(time.perf_counter()-t0)/len(Z)*1e6
    t0=time.perf_counter();[pred(Th[0],Z[k:k+1]) for k in range(3000)];lat['IWQSO single us']=(time.perf_counter()-t0)/3000*1e6
    X,yy=smote(DD[0]['Za'],DD[0]['ya'],np.random.default_rng(0))
    for nm,m in(('LR',LogisticRegression(max_iter=2000)),('RF',RandomForestClassifier(300,random_state=0)),('GB',HistGradientBoostingClassifier(random_state=0))):
        m.fit(X,yy);t0=time.perf_counter();m.predict_proba(Z);lat[nm+' batch us']=(time.perf_counter()-t0)/len(Z)*1e6;t0=time.perf_counter();[m.predict_proba(Z[k:k+1]) for k in range(200)];lat[nm+' single us']=(time.perf_counter()-t0)/200*1e6
    print(lat);json.dump(dict(nosm=a.to_dict('records'),drift=dr.to_dict('records'),grp=g,gn=d[0][1][3],ev=e.to_dict('records'),lat=lat),open('more4.json','w'))
