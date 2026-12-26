"""Chapter 5 data: fingerprints, controlled variants, natural duplicates."""
import pandas as pd, numpy as np, re, pickle, collections
from sklearn.feature_extraction.text import TfidfVectorizer,HashingVectorizer
rng=np.random.default_rng(42); d=pd.read_parquet('data/news.parquet')
# WordNet synonym table (single words, first synset with >=2 members)
w=pd.read_parquet('data/wn.parquet'); syn=collections.defaultdict(list)
for m in w['@members']:
    ms=[re.sub(r'^oewn-|-[nvasr]$','',x) for x in str(m).split()]; ms=[x for x in ms if re.fullmatch(r'[a-z]{3,}',x)]
    if len(ms)>1:
        for a in ms:
            if len(syn[a])==0: syn[a]=[b for b in ms if b!=a]
STOP=set('the and for with that this from have has had was were are not but his her its they them their you your our who which what when will would can could may all one two new more than also been into out over after before about she him said say says'.split())
SENT=re.compile(r'(?<=[.!?])\s+'); MENU=['Home News Sport Business Opinion','Share this article Facebook Twitter Email','Subscribe to our newsletter','Most read Related stories Advertisement','Copyright All rights reserved Terms Privacy','Sign in Register Search Menu','Comments are closed','Follow us on Twitter']
def boiler(t): k=rng.permutation(len(MENU)); return ' '.join(MENU[i] for i in k[:3])+' '+t+' '+' '.join(MENU[i] for i in k[3:7])
def dates(t):
    t=re.sub(r'\b\d+\b',lambda m:str(rng.integers(1,99)) if rng.random()<.7 else m[0],t); return re.sub(r'\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b',lambda m:rng.choice(['Monday','Tuesday','Friday','Sunday']),t)
def trunc(t): s=SENT.split(t); k=max(2,int(len(s)*rng.uniform(.6,.85))); return ' '.join(s[:k])
def order(t): s=SENT.split(t); p=[' '.join(s[i:i+2]) for i in range(0,len(s),2)]; rng.shuffle(p); return ' '.join(p)
def syno(t,q=.45):
    def f(m):
        a=m[0]; l=a.lower()
        if l in STOP or l not in syn or rng.random()>q: return a
        b=syn[l][rng.integers(len(syn[l]))]; return b.capitalize() if a[0].isupper() else b
    return re.sub(r'\b[A-Za-z]{3,}\b',f,t)
def rewrite(t): return syno(order(trunc(t)),.45)
VAR=dict(boilerplate=boiler,numbers=dates,truncated=trunc,reordered=order,synonyms=syno,rewritten=rewrite)
if __name__=='__main__':
    # split by document BEFORE making variants: train 12000, val 2500, test 2500 (distinct domains not needed) after removing natural duplicates by shingles
    n=len(d); idx=rng.permutation(n)[:60000]; X=d.iloc[idx].reset_index(drop=True)
    X=X[~X.text.duplicated()].reset_index(drop=True); print('sample',len(X)); X.to_parquet('data/c5.parquet')
    B=X.text.iloc[:17000].tolist(); names=list(VAR); lab=np.arange(17000)%6; V=[VAR[names[l]](t) for l,t in zip(lab,B)]
    pickle.dump((B,V,lab,names),open('data/c5pairs.pkl','wb'))
    def sh(t): q=re.findall(r'\w+',t.lower()); return {' '.join(q[i:i+5]) for i in range(len(q)-4)}
    for k,nm in enumerate(names):
        j=[]
        for i in np.nonzero(lab==k)[0][:300]: a,b=sh(B[i]),sh(V[i]); j.append(len(a&b)/len(a|b))
        print(nm,round(np.mean(j),3)); 
    print(V[5][:400])
