"""Tek bir kilitli karşılaştırma. Her finalist için bir kez tahmin, sonra yalnızca kayıtlı çıktılar."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiment import ROOT,OUT,SEED,ROUTES,PEOPLE,FIELDS,METRICS,read_grid,sha,raw,saved,training,dense
import json
import pandas as pd
import numpy as np
from joblib import load
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from threadpoolctl import threadpool_limits

def evaluate(folder):
    if (OUT/'test.csv').exists():raise RuntimeError('Test tamamlandı. results/test.csv dosyasını kullanın.')
    lock=json.loads((OUT/'frozen.json').read_text(encoding='utf-8'))
    paths={k:folder/(k+'.joblib') for k in ROUTES}
    assert all(sha(p)==lock['locks'][k]['model_sha256'] for k,p in paths.items())
    assert all(sha(OUT/'split.csv')==lock['locks'][k]['split'] for k in paths)
    assert all(sha(OUT/(k+'_grid.csv'))==lock['grid_sha'][k] for k in paths)
    selected=lock['selected']
    grid=read_grid()
    assert selected==grid.loc[grid.F1_mean.idxmax(),'route']
    # Önemi test verisinden öğrenmeyin. Eğitimde 0. katın dışındaki kayıtlarla tekrar kurun.
    impfile=OUT/'importance.csv'
    if not impfile.exists():
        x,y,folds=training()
        a,b=folds[0]
        idx=np.random.default_rng(SEED).choice(b,5000,replace=False)
        fit=clone(load(paths[selected])).fit(x.iloc[a],y[a])
        imp=permutation_importance(fit,x.iloc[idx],y[idx],scoring='f1',n_repeats=5,random_state=SEED,n_jobs=1)
        pd.DataFrame(dict(field=FIELDS,mean=imp.importances_mean,sd=imp.importances_std)).sort_values(
             'mean',ascending=False).to_csv(impfile,index=False)
        print('Eğitim içi önem analizi tamamlandı.',flush=True)
    split=pd.read_csv(OUT/'split.csv')
    test=raw().loc[split.fold.eq(-1)].copy()
    x=test[FIELDS]
    y=test.is_canceled.to_numpy()
    rows,groups=[],[]
    # Bütün kararlar frozen.json içinde sabittir. Testte yeniden sıralama veya ayar yoktur.
    for k in ROUTES:
        path=OUT/(k+'_predictions.csv')
        if not path.exists():
            final_model=load(paths[k])
            prob=final_model.predict_proba(x)[:,1]
            pd.DataFrame(dict(row=test.index,p=prob)).to_csv(path,index=False)
        pred=pd.read_csv(path)
        assert np.array_equal(pred.row,test.index)
        label=(pred.p.to_numpy()>lock['threshold']).astype(int)
        tn,fp,fn,tp=map(int,confusion_matrix(y,label,labels=[0,1]).ravel())
        rows.append(dict(route=k,model=lock['locks'][k]['winner'],F1=f1_score(y,label),
            Precision=precision_score(y,label,zero_division=0),Recall=recall_score(y,label,zero_division=0),
            ROC_AUC=roc_auc_score(y,pred.p),TN=tn,FP=fp,FN=fn,TP=tp))
        for col,s in {'hotel':x.hotel,'lead_time':pd.cut(x.lead_time,[-1,7,30,90,365,np.inf],
                         labels=['0–7','8–30','31–90','91–365','366+']),'market_segment':x.market_segment}.items():
            for name in s.dropna().unique():
                mask=np.asarray(s==name)
                aa,bb,cc,dd=map(int,confusion_matrix(y[mask],label[mask],labels=[0,1]).ravel())
                groups.append(dict(route=k,field=col,group=name,n=int(mask.sum()),FP=bb,FN=cc,TP=dd,TN=aa,
                                   recall=dd/(cc+dd) if cc+dd else np.nan,
                                   precision=dd/(bb+dd) if bb+dd else np.nan))
    pd.DataFrame(groups).to_csv(OUT/'groups.csv',index=False)
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'test.csv',index=False)
    print(t.to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):evaluate(Path(sys.argv[1]).resolve())

