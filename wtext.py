import pyarrow.parquet as pq,pyarrow.compute as pc,pyarrow as pa,numpy as np,pickle,collections
from multiprocessing import Pool
ids=np.load('data/cnt.npz')['ids'];S=set()
for t in('5','5m3','4','0'):
    for r in range(3):
        o=[int(x) for x in open(f'crawl/{t}_{r}.txt').read().split('\nO')[1].split()];S.update(ids[o].tolist())
A=pa.array(np.array(sorted(S),dtype=np.uint32))
def f(a):
    t=pq.ParquetFile(a[0]).read_row_group(a[1],columns=['article_pageid','section_heading','section_level','paragraph_text']);t=t.filter(pc.is_in(t['article_pageid'],value_set=A));return list(zip(*[t[c].to_pylist() for c in t.column_names]))
if __name__=='__main__':
    J=[(f'data/wa/{x}.parquet',g) for x in('test','validation','train') for g in range(pq.ParquetFile(f'data/wa/{x}.parquet').num_row_groups)];D=collections.defaultdict(list);print(len(S))
    with Pool(2) as p:
        for L in p.imap(f,J,chunksize=4):
            for i,h,l,x in L: D[i].append((h is not None,h or '',l,x))
    T={i:'\n'.join(x[3] for x in sorted(v,key=lambda q:(q[0],q[1]))) for i,v in D.items()};pickle.dump(T,open('data/wtext.pkl','wb'));print(len(T),sum(map(len,T.values()))/1e6)
