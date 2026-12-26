# corpus for chapter 5: news pages, natural near duplicates + controlled variants
import pandas as pd, numpy as np, re, hashlib, pickle
d=pd.concat([pd.read_parquet(f'data/cc{i}.parquet') for i in(0,1)],ignore_index=True); d['nt']=d.text.str.split().str.len(); print(len(d),d.nt.describe().round(0).to_dict(),d.domain.nunique())
print('exact dup text',d.text.duplicated().mean(),'url dup',d.url.duplicated().mean())
d=d[(d.nt>=100)&(d.nt<=2000)]; asc=d.text.str.encode('ascii','ignore').str.len()/d.text.str.len(); d=d[asc>.97]; print('kept',len(d))
d=d.reset_index(drop=True); d.to_parquet('data/news.parquet'); print(d.domain.value_counts().head(12).to_dict())
