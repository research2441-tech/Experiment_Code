"""Dictionary-entropy hybrid encoder, lossless, with exact byte accounting."""
import re, zlib, bz2, lzma, collections, heapq, math, time, json, numpy as np, pandas as pd, zstandard as zs, struct
TK=re.compile(r'\w+|[^\w\s]| +|\s'); NG=50000; ESC=NG
def toks(t): return TK.findall(t)
def words(t): # a token with a leading single blank is one unit, so that text is restored exactly
    return re.findall(r' ?\w+| ?[^\w\s]|\s',t)
def build(T,cap=NG,least=5):
    c=collections.Counter()
    for t in T:
        w=words(t)
        for n in(1,2,3): c.update(zip(*[w[i:] for i in range(n)]))
    # gain of an entry: characters it stands for beyond a two-byte index
    c={g:v for g,v in c.items() if v>=least}; it=sorted(c.items(),key=lambda x:-x[1]*(len(''.join(x[0]))-1.5 if len(x[0])==1 else len(''.join(x[0]))-2.5))[:cap]; it.sort(key=lambda x:-x[1]); return {g:i for i,(g,_) in enumerate(it)}
def index(t,D):
    w=words(t); o=[]; raw=[]; i=0
    while i<len(w):
        for n in(3,2,1):
            k=D.get(tuple(w[i:i+n])) if i+n<=len(w) else None
            if k is not None: o.append(k); i+=n; break
        else: o.append(ESC); raw.append(w[i]); i+=1
    return np.array(o,np.uint16 if ESC<65536 else np.uint32),raw
def huff(fr):
    h=[(f,i,None) for i,f in enumerate(fr)]; heapq.heapify(h); n=len(fr); par={}
    while len(h)>1: a=heapq.heappop(h);b=heapq.heappop(h); par[a[1]]=par[b[1]]=n; heapq.heappush(h,(a[0]+b[0],n,None)); n+=1
    dep={n-1:0}; 
    for k in range(n-2,-1,-1): dep[k]=dep[par[k]]+1
    return np.array([dep[i] for i in range(len(fr))])
def canon(L):
    o=np.lexsort((np.arange(len(L)),L)); c=0; pv=0; C=[0]*len(L)
    for i in o:
        c<<=(L[i]-pv); pv=L[i]; C[i]=c; c+=1
    return C
def ent(b): v=np.unique(b,return_counts=True)[1]/len(b); return float(-(v*np.log2(v)).sum())
class DHE:
    def __init__(s,T): 
        s.D=build(T); fr=np.ones(NG+1); 
        for t in T: np.add.at(fr,index(t,s.D)[0],1)
        s.L=huff(fr.tolist()); s.C=canon(s.L.tolist()); s.inv={i:''.join(g) for g,i in s.D.items()}; s.dec={(int(l),c):i for i,(l,c) in enumerate(zip(s.L,s.C))}
        s.sd=len(zlib.compress('\x00'.join(s.inv[i] for i in range(len(s.inv))).encode(),9))+len(zlib.compress(bytes(np.minimum(s.L,255).astype(np.uint8)),9))
    def rle(s,b):
        i=np.r_[0,np.nonzero(np.diff(b))[0]+1]; l=np.diff(np.r_[i,len(b)]); return b''.join(struct.pack('<HB',b[k],min(n,255)) for k,n in zip(i,l) if n<=255) if l.max()<=255 else b''.join(struct.pack('<HB',b[k],q) for k,n in zip(i,l) for q in [255]*(n//255)+([n%255] if n%255 else []))
    def huf(s,b): v=0;n=0; bits=''.join(format(s.C[x],f'0{s.L[x]}b') for x in b); n=len(bits); return bytes([(-n)%8])+int(bits+'0'*((-n)%8),2).to_bytes((n+7)//8,'big')
    def lz(s,b): return zlib.compress(b.astype('<u2').tobytes(),9)
    def enc(s,t,M=256,lo=2.,hi=4.5,mode='entropy'):
        c,raw=index(t,s.D); out=[]; md=[]; H=[]
        for i in range(0,len(c),M):
            b=c[i:i+M]; h=ent(b); H.append(h)
            if mode=='entropy': m=0 if h<lo else 1 if h<=hi else 2; p=[s.rle,s.huf,s.lz][m](b)
            elif mode=='best': q=[s.rle(b),s.huf(b),s.lz(b)]; m=min(range(3),key=lambda k:len(q[k])); p=q[m]
            else: m=int(mode); p=[s.rle,s.huf,s.lz][m](b)
            out.append(struct.pack('<BHH',m,len(p),len(b))+p); md.append(m)
        r=zlib.compress('\x00'.join(raw).encode(),9) if raw else b''; return struct.pack('<HI',len(out),len(r))+b''.join(out)+r,md,H
    def deco(s,x):
        n,lr=struct.unpack_from('<HI',x); k=6; o=[]
        for _ in range(n):
            m,l,q=struct.unpack_from('<BHH',x,k); p=x[k+5:k+5+l]; k+=5+l
            if m==0: o+= [v for i in range(0,l,3) for v in [struct.unpack_from('<H',p,i)[0]]*p[i+2]]
            elif m==2: o+=np.frombuffer(zlib.decompress(p),'<u2').tolist()
            else:
                bits=bin(int.from_bytes(b'\x01'+p[1:],'big'))[3:]; j=0; g=0
                while g<q:
                    e=j+1
                    while (e-j,int(bits[j:e],2)) not in s.dec: e+=1
                    o.append(s.dec[(e-j,int(bits[j:e],2))]); j=e; g+=1
        raw=iter(zlib.decompress(x[k:]).decode().split('\x00')) if lr else iter(()); return ''.join(next(raw) if v==ESC else s.inv[v] for v in o)
if __name__=='__main__':
    X=pd.read_parquet('data/c5.parquet').text; TR=X.iloc[:12000].tolist(); TE=X.iloc[17000:27000].tolist(); t0=time.time(); E=DHE(TR); print('built',time.time()-t0,'S_D',E.sd)
    raw=sum(len(t.encode()) for t in TE); res={}; allH=[];mods=[]
    for nm,kw in dict(DHE=dict(),RLE=dict(mode='0'),HUFF=dict(mode='1'),LZ=dict(mode='2'),BEST=dict(mode='best'),RECAL=dict(lo=1.0,hi=8.0),M64=dict(M=64),M128=dict(M=128),M512=dict(M=512),M1024=dict(M=1024),B64=dict(M=64,mode='best'),B128=dict(M=128,mode='best'),B512=dict(M=512,mode='best'),B1024=dict(M=1024,mode='best')).items():
        t0=time.time(); o=[E.enc(t,**kw) for t in TE]; dt=time.time()-t0; ok=all(E.deco(o[i][0])==TE[i] for i in range(0,10000,50)); sz=sum(len(x[0]) for x in o); md=np.bincount(sum((x[1] for x in o),[]),minlength=3); res[nm]=dict(size=sz,save=1-sz/raw,save_d=1-(sz+E.sd)/raw,thr=len(TE)/dt,ok=ok,modes=(md/md.sum()).round(4).tolist()); print(nm,res[nm],flush=True)
        if nm in('DHE','M64','M1024'): res[nm]['H']=np.histogram(sum((x[2] for x in o),[]),np.arange(0,10.01,.1))[0].tolist()
        if nm=='BEST': res['persize']=[(len(t.encode()),len(x[0])) for t,x in zip(TE[:3000],o)]
    enc=[t.encode() for t in TE]
    zd=zs.train_dictionary(110_000,[t.encode() for t in TR])
    for nm,f in dict(gzip=lambda b:zlib.compress(b,9),bzip2=lambda b:bz2.compress(b,9),xz=lambda b:lzma.compress(b,preset=9),zstd=zs.ZstdCompressor(19).compress,zstdD=zs.ZstdCompressor(19,dict_data=zd).compress).items():
        t0=time.time(); sz=sum(len(f(b)) for b in enc); dt=time.time()-t0; ex=110000 if nm=='zstdD' else 0; res[nm]=dict(size=sz,save=1-sz/raw,save_d=1-(sz+ex)/raw,thr=len(TE)/dt); print(nm,res[nm],flush=True)
    b=b'\x00'.join(enc); t0=time.time(); sz=len(lzma.compress(b,preset=9)); res['xz_solid']=dict(size=sz,save=1-sz/raw,save_d=1-sz/raw,thr=len(TE)/(time.time()-t0)); print('solid',res['xz_solid']); res['raw']=raw; res['sd']=E.sd; json.dump(res,open('dhe.json','w'))
