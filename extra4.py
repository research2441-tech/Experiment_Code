import sys;sys.path.insert(0,'.')
import det;det.smote=lambda X,y,r:(X,y)
import main4;main4.smote=det.smote
from main4 import *
from sklearn.metrics import precision_recall_curve
import warnings;warnings.filterwarnings('ignore')
g=np.linspace(0,1,201);PRC={}
r=pd.read_pickle('nosm4.pkl');i=r[r.alg=='IWQSO'];cur=[];rows=[];V=['requests','duration','gap_mean','zero_gap','page_share','no_referrer','unique_ratio','burst']
for w,th,t in zip(i.week,i.th,i.theta):
    D=DD[w];o=pred(np.array(t),D['Zc']);p,q,_=precision_recall_curve(D['yc'],o);cur.append(np.interp(g,q[::-1],np.maximum.accumulate(p)[::-1] if 0 else p[::-1]));c=split(F[F.week==w])[2];h=o>=th;k=np.where(h&(D['yc']==1),'TP',np.where(h,'FP',np.where(D['yc']==1,'FN','TN')));x=c[V+['n']].copy();x['k']=k;rows.append(x)
PRC['IWQSO']=np.mean(cur,0).tolist()
for al in('LR','GB','RF','SO'):
    cur=[]
    for w in range(5):
        for sd in range(2):
            D=DD[w]
            if al=='SO': o=pred(tr('SO',D['Za'],D['ya'],sd)[0],D['Zc'])
            else: o={'LR':LogisticRegression(max_iter=2000),'GB':HistGradientBoostingClassifier(random_state=sd),'RF':RandomForestClassifier(300,random_state=sd)}[al].fit(D['Za'],D['ya']).predict_proba(D['Zc'])[:,1]
            p,q,_=precision_recall_curve(D['yc'],o);cur.append(np.interp(g,q[::-1],p[::-1]))
    PRC[al]=np.mean(cur,0).tolist()
json.dump(PRC,open('prc4.json','w'));X=pd.concat(rows)
for v in('requests','duration','gap_mean','burst'): X[v]=np.expm1(X[v])
print(X.groupby('k')[V].median().round(3).T);print(X.k.value_counts()/50)
# worked example: one real detector on one crawler and one user
b=i.iloc[0];t=np.array(b.theta);d=len(FE);D=DD[b.week];a=t[:d]/np.abs(t[:d]).sum();c=t[d:2*d];o=pred(t,D['Zc']);S=split(F[F.week==b.week])[2]
for nm,ix in(('crawler',int(np.argsort(np.where(D['yc']==1,o,-9))[-len(D['yc'][D['yc']==1])//2])),('user',int(np.argsort(np.where(D['yc']==0,o,9))[(D['yc']==0).sum()//2]))):
    z=D['Zc'][ix];u=8*(z-c);vt=a*u/(1+abs(u));k=np.argsort(-abs(vt))[:8];print(nm,'score',vt.sum(),'thr',b.th,[(FE[j],round(float(S[FE].iloc[ix][FE[j]]),3),round(float(z[j]),3),round(float(c[j]),3),round(float(a[j]),4),round(float(vt[j]),4)) for j in k],'rest',vt.sum()-vt[k].sum())
