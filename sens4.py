import sys;sys.path.insert(0,'.')
from det import *
from multiprocessing import Pool
L.setp.argtypes=[C.c_double]*4
D=F[F.week==0];a,b,_=split(D);q=Q().fit(a[FE].values);y=(a.grp>0).astype(int).values;Zb=q(b[FE].values);yb=(b.grp>0).astype(int).values;Za=q(a[FE].values)
def f(x):
    k,v,sd=x;p=[1.2,.6,.5,.05];p[k]=v;L.setp(*p);X,yy=smote(Za,y,np.random.default_rng(sd));t,cv,dv,w,s=tr('IWQSO',X,yy,sd);o=pred(t,Zb);th=thr(o,yb);return k,v,sd,cv[-1],met(o>=th,yb)['f1'],dv[-1]
G=[(0,[.3,.6,.9,1.2,1.5,2.0]),(1,[.1,.3,.6,.9,1.2]),(2,[0,.25,.5,.75,.9]),(3,[0,.02,.05,.1,.2])]
R=Pool(2).map(f,[(k,v,sd) for k,vs in G for v in vs for sd in range(10)],chunksize=4);r=pd.DataFrame(R,columns=['k','v','sd','fit','f1v','div']);r.to_csv('sens4.csv',index=False);print(r.groupby(['k','v'])[['fit','f1v','div']].agg(['mean','std']).round(4))
