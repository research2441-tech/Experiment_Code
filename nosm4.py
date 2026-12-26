import sys;sys.path.insert(0,'.')
import det
det.smote=lambda X,y,r:(X,y)
import main4; main4.smote=det.smote
from main4 import *
if __name__=='__main__':
    J=[(w,al,sd) for sd in range(10) for w in range(5) for al in ALG]+[(w,al,sd) for sd in range(5) for w in range(5) for al in('LR','RF','GB')]
    with Pool(2) as p: R=p.map(main4.f,J,chunksize=8)
    r=pd.DataFrame(R).drop(columns=['cv','dv']);r.to_pickle('nosm4.pkl');print(r.groupby('alg')[['acc','prec','rec','f1','mcc','fpr','ap','auc','sec']].mean().round(4).sort_values('f1'))
