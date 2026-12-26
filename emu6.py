import sys;sys.path.insert(0,'.')
from main4 import *
r=pd.read_pickle('main4.pkl');r=r[(r.alg=='IWQSO')&(r.seed<10)];out=[]
C=F[F.grp==1][FE].median()
def sess(dl,jit,ref,assets,n=100,rg=None):
    v=C.copy();gap=rg.exponential(dl,n-1) if jit else np.full(n-1,float(dl));gap=np.round(np.cumsum(np.r_[0,gap]));gap=np.diff(gap);k=int(min(n,1800//max(dl,1)+1)) if False else n
    kinds=np.zeros(n,int);
    if assets: # each page is followed by its parts within the same second
        a=assets;m=n;gg=[];kd=[]
        for g in np.r_[gap,dl][:n]: kd+= [0]+[1]*(a//2)+[2]*(a-a//2);gg+=[0]*a+[g]
        gap=np.array(gg[:-1]);kinds=np.array(kd);n=len(kinds)
    T_=gap.sum();t=np.r_[0,np.cumsum(gap)]
    v['requests']=np.log1p(n);v['duration']=np.log1p(T_);v['rate']=np.log1p(60*n/(T_+1));v['gap_mean']=np.log1p(gap.mean());v['gap_std']=np.log1p(gap.std(ddof=1));v['zero_gap']=(gap==0).sum()/n;v['gap_cv']=gap.std(ddof=1)/(gap.mean()+1e-9);v['page_share']=(kinds==0).mean();v['image_share']=(kinds==1).mean();v['static_share']=(kinds==2).mean();v['ajax_share']=0
    for z in('redirect_share','error4_share','error5_share','head_share','post_share'): v[z]=0
    v['no_referrer']=0. if ref else 1.;v['same_type']=np.r_[False,kinds[1:]==kinds[:-1]].mean();v['unique_ratio']=1. if not assets else .6
    v['burst']=np.log1p(np.bincount((t//10).astype(int)).max());return v.values
for ref in(0,1):
  for assets in(0,12):
    for jit in(0,1):
      for dl in(1,2,5,10,30,60,120,300):
        rg=np.random.default_rng(dl);Xs=np.array([sess(dl,jit,ref,assets,rg=rg) for _ in range(20)]);h=[]
        for w,th,t in zip(r.week,r.th,r.theta): h.append((pred(np.array(t),DD[w]['q'](Xs))>=th).mean())
        out.append((ref,assets,jit,dl,float(np.mean(h))))
d=pd.DataFrame(out,columns=['ref','assets','jit','delay','flag']);print(d.pivot_table(index=['ref','assets','jit'],columns='delay',values='flag').round(2));d.to_csv('emu6.csv',index=False)
