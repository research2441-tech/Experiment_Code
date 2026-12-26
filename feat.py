import pandas as pd, numpy as np, re, json
d=pd.read_parquet('data/req.parquet'); d['ts']=d.ts.dt.tz_convert('Europe/Athens')
d['key']=pd.factorize(d.ip+'|'+d.ua)[0]; d['t']=d.ts.astype('datetime64[ns, Europe/Athens]').astype('int64')//10**9
d=d.sort_values(['key','t'],kind='stable').reset_index(drop=True)
g=d.t.diff().fillna(0).to_numpy(copy=True).astype(float); new=(d.key.diff().fillna(1).values!=0)|(g>1800); d['sid']=np.cumsum(new)-1; g[new]=np.nan; d['gap']=g
# client labels
BOT=re.compile(r'bot|crawl|spider|slurp|archiver|https?://|www\.|@|fetch|scan|monitor|preview|facebookexternalhit|validator|feed|index',re.I)
SCR=re.compile(r'^(-|)$|python|curl|wget|java/|libwww|perl|ruby|okhttp|go-http|httpclient|scrapy|phantom|headless|winhttp|php|node|axios|lwp|urllib|aria2|mechanize|zgrab|masscan|nmap',re.I)
ua=pd.Series(d.ua.unique()); kind=pd.Series(np.where(ua.str.contains(BOT)&~ua.str.contains('CUBOT'),1,np.where(ua.str.contains(SCR),2,0)),index=ua); d['uk']=d.ua.map(kind).values
d['rb']=d.res.str.startswith('/robots.txt'); d['pr']=d.res.str.contains(r'wp-login|/wp-|phpmyadmin|\.php|/admin|xmlrpc|\.env|/manager',regex=True)
c=d.groupby('key').agg(uk=('uk','first'),rb=('rb','any'),pr=('pr','any')); grp=np.where(c.uk==1,1,np.where(c.uk==2,2,np.where(c.rb|c.pr,3,0))); d['grp']=grp[d.key]
d=d[~d.rb].copy()   # the label evidence is not shown to the detector
d['sid']=pd.factorize(d.sid)[0]; S=d.groupby('sid')
seg=d.res.str.extract(r'^/([^/?]*)')[0].fillna(''); 
typ=np.select([seg.eq('Cover')|d.res.str.contains(r'\.(?:png|jpe?g|gif|ico|svg)'),seg.eq('themes')|d.res.str.contains(r'\.(?:css|js|woff2?|ttf)'),seg.eq('AJAX')],[1,2,3],0); d['typ']=typ
for k,n in((0,'pg'),(1,'im'),(2,'st_'),(3,'aj')): d[n]=(typ==k)
d['c3']=d.st.str[0].eq('3');d['c4']=d.st.str[0].eq('4');d['c5']=d.st.str[0].eq('5');d['hd']=d.m.eq('HEAD');d['po']=d.m.eq('POST');d['nr']=d.ref.isin(['-',''])
d['dep']=d.res.str.split('?').str[0].str.count('/'); h=d.ts.dt.hour; d['ni']=(h<7); d['lb']=np.log1p(d.b)
d['same']=(d.typ.values==np.r_[-1,d.typ.values[:-1]])
S=d.groupby('sid'); n=S.size()
F=pd.DataFrame({'requests':np.log1p(n),'duration':np.log1p(S.t.max()-S.t.min()),'rate':np.log1p(60*n/(S.t.max()-S.t.min()+1)),'gap_mean':np.log1p(S.gap.mean()),'gap_std':np.log1p(S.gap.std().fillna(0)),'zero_gap':(d.gap==0).groupby(d.sid).mean()})
F['gap_cv']=(S.gap.std()/(S.gap.mean()+1e-9)).fillna(0)
for a,b in(('page_share','pg'),('image_share','im'),('static_share','st_'),('ajax_share','aj'),('redirect_share','c3'),('error4_share','c4'),('error5_share','c5'),('head_share','hd'),('post_share','po'),('no_referrer','nr'),('night_share','ni'),('same_type','same')): F[a]=S[b].mean()
F['unique_ratio']=S.res.nunique()/n; F['depth_mean']=S.dep.mean(); F['depth_max']=S.dep.max(); F['depth_std']=S.dep.std().fillna(0); F['bytes_mean']=S.lb.mean(); F['bytes_std']=S.lb.std().fillna(0)
# burst: most requests in 10 s
w=d.t//10; bz=d.groupby(['sid',w]).size().groupby('sid').max(); F['burst']=np.log1p(bz)
# entropy of path segments
q=pd.DataFrame({'sid':d.sid,'seg':seg}).groupby(['sid','seg']).size(); p=q/q.groupby('sid').transform('sum'); F['path_entropy']=-(p*np.log2(p)).groupby('sid').sum()
# popularity of page resources, counted in the PRECEDING seven days of people-agnostic traffic => use first-visit safe: global count before session start approximated by day
pgd=d[d.pg]; dy=(pgd.t//86400); cnt=pgd.groupby(['res',dy.rename('day')]).size().reset_index(name='c').sort_values(['res','day']); cnt['prev']=cnt.groupby('res').c.cumsum()-cnt.c
m=pgd.assign(day=dy).merge(cnt[['res','day','prev']],on=['res','day']); F['popularity']=np.log1p(m.prev).groupby(m.sid).mean(); F['long_tail']=(m.prev==0).groupby(m.sid).mean(); F['popularity']=F.popularity.fillna(F.popularity.median());F['long_tail']=F.long_tail.fillna(0)
F['grp']=S.grp.first(); F['t0']=S.t.min(); F['n']=n; F['bytes']=S.b.sum(); F['pages']=S.pg.sum()
print('sessions',len(F),F.grp.value_counts().to_dict()); F=F[F.n>=3]; print('n>=3',len(F),F.grp.value_counts().to_dict())
F['week']=np.minimum(((F.t0-F.t0.min())//86400)//6.2,4).astype(int); F.to_parquet('data/feat.parquet'); print(F.groupby('week').agg(s=('n','size'),c=('grp',lambda x:(x>0).sum()),hits=('n','sum'),gb=('bytes',lambda x:x.sum()/1e9),pg=('pages','mean')))
print(d[d.grp==3].ua.value_counts().head(8)); print(ua[(kind.values==1)].sample(25,random_state=1).str[:90].tolist()); print(ua[(kind.values==2)].str[:60].tolist()[:40])
from sklearn.metrics import roc_auc_score
print({c:round(roc_auc_score(F.grp>0,F[c]),3) for c in F.columns[:29]})
