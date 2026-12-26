import glob,numpy as np,re,json,collections
from scipy.stats import wilcoxon
D=collections.defaultdict(dict);Jr=np.fromfile('data/J.bin',np.uint8)
for f in glob.glob('crawl/*.txt'):
    t,r=f.split('/')[-1][:-4].rsplit('_',1);L=open(f).read().split('\n');C=np.array([[float(x) for x in l.split()[1:]] for l in L if l.startswith('C')]);T=[l for l in L if l.startswith('T')][0].split()[1:];D[t][int(r)]=(C,[float(x) for x in T])
nm={'0':'Breadth-first','1':'Random','2':'Page relevance only','3':'PageRank only','4':'Equal weights','5':'B-MOEA/D original','6':'B-MOEA/D centred','7':'B-MOEA/D no repair','5m3':'original two obj','6m3':'centred two obj'}
print('total relevant',Jr.sum());S={}
for t in nm:
    x=np.array([D[t][r][0][:,1] for r in range(10)]);n=D[t][0][0][:,0];S[t]=x;k=[list(n).index(v) for v in(1000,2000,4000,6000,8000,10000)];print(nm[t],len(D[t]),'HR',(x[:,k]/n[k]).mean(0).round(3),'sd',(x[:,-1]/10000).std(ddof=1).round(4),'AR',np.mean([D[t][r][0][-1,2] for r in range(10)]).round(3),'sec',np.mean([D[t][r][1][0] for r in range(10)]).round(1),'nep',np.mean([D[t][r][1][2] for r in range(10)]).round(1),'sel',np.mean([D[t][r][1][3] for r in range(10)]).round(3))
for a,b in(('5','4'),('5','2'),('5','6'),('5','7'),('5m3','4'),('5m3','5'),('6m3','5m3')): print(nm[a],nm[b],wilcoxon(S[a][:,-1],S[b][:,-1]).pvalue)
g={t[1:]:np.mean([D[t][r][0][-1,1] for r in range(3)]) for t in D if t[0]=='w'};v=np.array(sorted(g.values()));print(len(g),sorted(g.items(),key=lambda x:-x[1]));
m3=np.mean([D['5'][r][0][-1,1] for r in range(3)]);print('orig over same 3 seeds',m3,'share of weights below',(v<m3).mean(),'two-obj',np.mean([D['5m3'][r][0][-1,1] for r in range(3)]),(v<np.mean([D['5m3'][r][0][-1,1] for r in range(3)])).mean(),'min/median/max',v.min(),np.median(v),v.max())
json.dump(dict(curve={t:(S[t]).tolist() for t in S},n=n.tolist(),simplex=g),open('an6.json','w'))
