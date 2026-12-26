import pandas as pd, re, glob, numpy as np, hashlib
def chunks():
    rem=b''
    for f in sorted(glob.glob('data/rp/0*')):
        b=rem+open(f,'rb').read(); i=b.rfind(b'\n'); yield b[:i+1]; rem=b[i+1:]
    yield rem
R=re.compile(rb'"[^"]{20}":\{"referrer":"((?:[^"\\]|\\.)*)","request":"(?:[^"\\]|\\.)*","method":"([^"]*)","resource":"((?:[^"\\]|\\.)*)","bytes":"([^"]*)","response":"([^"]*)","ip":"([^"]*)","useragent":"((?:[^"\\]|\\.)*)","timestamp":"([^"]*)"'); o=[]
for c in chunks():
    for m in R.finditer(c):
        g=[x.decode('utf8','replace') for x in m.groups()]; res=g[2]; o.append((g[0][:200],g[1],res[:200],int(g[3]) if g[3].isdigit() else 0,g[4],g[5],g[6],g[7]))
d=pd.DataFrame(o,columns=['ref','m','res','b','st','ip','ua','ts']); d['ts']=pd.to_datetime(d.ts); d.to_parquet('data/req.parquet'); print(len(d),d.ts.min(),d.ts.max())
