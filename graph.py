import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa, numpy as np, re, sys, pickle
from multiprocessing import Pool
T=[('rainstorm',r'rain ?storms?|cloudbursts?'),('heavy rain',r'(?:heavy|torrential|extreme|intense) (?:rains?|rainfall|precipitation)|downpours?'),('rainfall',r'rainfall|precipitation'),('flash flood',r'flash floods?|flash flooding'),('flood',r'floods?|flooding|flooded|floodwaters?'),
('inundation',r'inundat(?:ion|ed|ions)'),('waterlogging',r'water ?logg(?:ing|ed)'),('landslide',r'landslides?|mudslides?|mudflows?|debris flows?'),('storm surge',r'storm surges?'),('thunderstorm',r'thunderstorms?'),('cyclone',r'cyclones?|cyclonic'),('hurricane',r'hurricanes?'),('typhoon',r'typhoons?'),('tropical storm',r'tropical (?:storms?|depressions?|disturbances?)'),('storm',r'storms?'),('monsoon',r'monsoons?|monsoonal'),
('levee',r'levees?|dikes?|dykes?|embankments?'),('dam failure',r'dam (?:failures?|breaks?|burst|collapse)'),('drainage',r'drainage|storm drains?|sewers?'),('runoff',r'run-?off'),('erosion',r'erosion'),('evacuation',r'evacuat(?:ion|ed|ions|e)'),('disaster',r'disasters?'),('casualties',r'casualties|fatalities|death toll'),('damage',r'damages?|damaged'),('rescue',r'rescue[ds]?'),('relief',r'relief'),('warning',r'warnings?'),('forecast',r'forecasts?|forecasting'),('meteorology',r'meteorolog(?:y|ical|ists?)'),('power outage',r'power (?:outages?|cuts?)|blackouts?'),('homeless',r'homeless|displaced')]
ALL=re.compile(r'\b(?:'+'|'.join(f'({p})' for _,p in T)+r')\b'); PRE=r'rain|flood|inundat|logg|slide|mudflow|debris|storm|cyclon|hurrican|typhoon|tropical|monsoon|levee|dike|dyke|embankment|dam |drainage|drain|sewer|run-?off|erosion|evacuat|disaster|casualt|fatalit|death toll|damage|rescue|relief|warning|forecast|meteorolog|power |blackout|homeless|displaced|precipitat|downpour'
def tl(s): return [m.lastindex-1 for m in ALL.finditer(s)]
def job(a):
    f,g=a; t=pq.ParquetFile(f).read_row_group(g,columns=['article_title','article_pageid','section_heading','section_level','paragraph_text','paragraph_anchors'])
    pid=t['article_pageid'].to_numpy(); an=t['paragraph_anchors'].combine_chunks(); 
    par=pc.list_parent_indices(an).to_numpy(); fl=an.flatten(); dst=fl.field('pageid').to_numpy(zero_copy_only=False); ok=~np.isnan(dst.astype(float)); 
    low=pc.utf8_lower(t['paragraph_text']); hit=pc.match_substring_regex(low,PRE).to_numpy(); idx=np.nonzero(hit)[0]
    asc={}; rows=[]; off=an.offsets.to_numpy(); st=fl.field('start').to_numpy(); en=fl.field('end').to_numpy()
    lo=low.take(pa.array(idx)).to_pylist(); heads=t['section_heading'].take(pa.array(idx)).to_pylist()
    for i,s,h in zip(idx,lo,heads):
        ms=[(m.start(),m.lastindex-1) for m in ALL.finditer(s)]
        if not ms: continue
        ld=h is None
        for _,k in ms: rows.append((pid[i],k,4 if not ld else 0))
        for e in range(off[i]-off[0],off[i+1]-off[0]):
            ks=[k for p,k in ms if st[e]<=p<en[e]]
            if ks: asc[e]=tuple(sorted(set(ks)))
    # headings
    hh=pc.utf8_lower(t['section_heading']); hm=pc.fill_null(pc.match_substring_regex(hh,PRE),False).to_numpy(zero_copy_only=False); 
    for i in np.nonzero(hm)[0]:
        for k in tl(hh[int(i)].as_py()): rows.append((pid[i],k,2))
    src=pid[par]; keep=np.nonzero(ok)[0]; sc=np.zeros(len(dst),np.int32); 
    # store anchors' first two topic terms
    for e,ks in asc.items(): sc[e]=(ks[0]+1)+((ks[1]+1)<<8 if len(ks)>1 else 0)
    u,ix=np.unique(pid,return_index=True); ti=t['article_title'].take(pa.array(ix)).to_pylist()
    return src[keep].astype(np.uint32),dst[keep].astype(np.uint32),sc[keep],np.array(rows,dtype=np.int64).reshape(-1,3),u,ti
if __name__=='__main__':
    J=[(f'data/wa/{f}.parquet',g) for f in('test','validation','train') for g in range(pq.ParquetFile(f'data/wa/{f}.parquet').num_row_groups)]
    S,D,C,R,TT=[],[],[],[],{}
    with Pool(2) as p:
        for n,(s,d,c,r,u,ti) in enumerate(p.imap_unordered(job,J)):
            S.append(s);D.append(d);C.append(c);R.append(r);TT.update(zip(u.tolist(),ti))
            if n%40==0: print(n,len(J),len(TT),flush=True)
    np.savez('data/edges.npz',s=np.concatenate(S),d=np.concatenate(D),c=np.concatenate(C),r=np.concatenate(R)); pickle.dump(TT,open('data/titles.pkl','wb')); print('ok',sum(map(len,S)))
