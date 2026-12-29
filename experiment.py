"""HotelScope FET445. Eşlenmiş katlarda ortak model araması ve seçim kaydı."""
import os
for env in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[env] = '2'
from pathlib import Path
import sys, json, hashlib, tempfile, time, itertools, warnings
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from joblib import Memory, dump, load
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif, RFE, SelectFromModel
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import make_scorer, f1_score, recall_score, precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from preprocessing import build_preprocessor, NUMERIC_RAW, CATEGORICAL, BookingFeatures
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
DATA=ROOT/'data'/'hotel_bookings.csv'
SEED=445
ROUTES=['ANOVA','RFE','L1','ALL']
PEOPLE=dict(zip(ROUTES,['Anas Kassar','Youssef Ellhadir Elkhadiri','Obada Alghourani','Ortak referans']))
METRICS=['F1','Precision','Recall','ROC_AUC']
FIELDS=NUMERIC_RAW+CATEGORICAL
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def saved(obj,path):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def raw():
    assert sha(DATA)=='7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06'
    return pd.read_csv(DATA)
def partition():
    df=raw()
    y=df.is_canceled.to_numpy(dtype=int)
    x=df[FIELDS]
    # Yalnızca ilk kayıtta izin verilen girdiler. Hedef ve sonuç alanları grup anahtarına girmez.
    keys=BookingFeatures().transform(x)[FIELDS]
    g=pd.util.hash_pandas_object(keys,index=False).to_numpy()
    assert len(np.unique(g))==len(keys.drop_duplicates())
    tr,te=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(x,y,g))
    assert not np.intersect1d(g[tr],g[te]).size
    assert len(tr)+len(te)==len(df)
    folds=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED).split(x.iloc[tr],y[tr],g[tr]))
    idx=np.full(len(df),-1)
    for j,(a,b) in enumerate(folds):
        assert not np.intersect1d(g[tr[a]],g[tr[b]]).size
        assert (idx[tr[b]]==-1).all()
        idx[tr[b]]=j
    assert (idx[tr]>=0).all() and (idx[te]==-1).all()
    split=pd.DataFrame(dict(row=np.arange(len(df)),group_id=g,fold=idx))
    target=OUT/'split.csv'
    if target.exists():
        assert split.equals(pd.read_csv(target,dtype={'group_id':'uint64'})), 'Mevcut bölme farklı'
    else:
        split.to_csv(target,index=False)
    return df,tr,te,folds
def training():
    df=raw()
    idx=pd.read_csv(OUT/'split.csv')
    assert np.array_equal(idx.row,np.arange(len(df)))
    train=df.loc[idx.fold.ge(0)].reset_index(drop=True)
    f=idx.fold[idx.fold.ge(0)].to_numpy()
    folds=[(np.flatnonzero(f!=j),np.flatnonzero(f==j)) for j in range(3)]
    return train[FIELDS],train.is_canceled.to_numpy(),folds

def selector(route):
    if route=='ALL': return 'passthrough'
    if route=='ANOVA': return SelectKBest(f_classif,k=40)
    if route=='RFE':
        return RFE(LogisticRegression(C=0.2,solver='liblinear',class_weight='balanced',
                    max_iter=400,random_state=SEED),n_features_to_select=55,step=.25)
    if route=='L1':
        return SelectFromModel(LogisticRegression(C=.08,solver='liblinear',l1_ratio=1,
              class_weight='balanced',max_iter=500,random_state=SEED),threshold=1e-5,max_features=70)
    raise ValueError(route)

def grids():
    cfg=dict(random_state=SEED,class_weight='balanced')
    return [
      dict(model=[DummyClassifier(strategy='most_frequent')]),
      dict(model=[LogisticRegression(**cfg,solver='liblinear',max_iter=500)],model__C=[.1,1.]),
      dict(model=[DecisionTreeClassifier(**cfg,min_samples_leaf=15)],model__max_depth=[7,14]),
      dict(model=[RandomForestClassifier(**cfg,n_estimators=48,min_samples_leaf=3,max_samples=.75,n_jobs=2)],model__max_depth=[14,24]),
      dict(model=[HistGradientBoostingClassifier(**cfg,early_stopping=False,max_leaf_nodes=23,learning_rate=.1)],model__max_iter=[50,100])]
def dense(mat):
    return np.asarray(mat.toarray() if hasattr(mat,'toarray') else mat,dtype=np.float32)
def make_pipe(route,cache=None):
    return Pipeline([('prepare',build_preprocessor()),('select',selector(route)),
                     ('dense',FunctionTransformer(dense)),('model',DummyClassifier())],memory=cache)
def scores():
    return dict(F1=make_scorer(f1_score,zero_division=0),Precision=make_scorer(precision_score,zero_division=0),
                Recall=make_scorer(recall_score,zero_division=0),ROC_AUC='roc_auc')
SHORT={'DummyClassifier':'Dummy','LogisticRegression':'Logistic','DecisionTreeClassifier':'Tree',
       'RandomForestClassifier':'RF','HistGradientBoostingClassifier':'HGB'}
def summarize(res,route):
    rows=[]
    for i,params in enumerate(res['params']):
        item={'route':route,'model':SHORT[type(params['model']).__name__],
              'params':json.dumps({k.split('__')[-1]:v for k,v in params.items() if k!='model'}),
              'fit_s':float(res['mean_fit_time'][i]),'train_F1':float(res['mean_train_F1'][i])}
        for key in METRICS:
            for stat in ['mean','std']:
                item[key+'_'+stat]=float(res[stat+'_test_'+key][i])
            for j in range(3):item[key+'_fold'+str(j)]=float(res[f'split{j}_test_{key}'][i])
        rows.append(item)
    return pd.DataFrame(rows)
def selected_names(p):
    names=p['prepare']['columns'].get_feature_names_out()
    return names if p['select']=='passthrough' else names[p['select'].get_support()]
def search(route,model_dir=None,verbose=0):
    """Sadece eğitim verisini kullanır. Seçim ve ön işleme aynı Pipeline içindedir."""
    x,y,folds=training()
    started=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='hs445_') as tmp,threadpool_limits(limits=2),warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        cache=Memory(tmp,verbose=0)
        gs=GridSearchCV(make_pipe(route,cache),grids(),scoring=scores(),refit='F1',cv=folds,
                        n_jobs=1,return_train_score=True,error_score='raise',verbose=verbose)
        gs.fit(x,y)
        pipe=gs.best_estimator_
        pipe.memory=None
        table=summarize(gs.cv_results_,route)
        table['n']=len(selected_names(pipe))
        table['best_in_family']=table.groupby('model').F1_mean.transform('idxmax')==table.index
        table['finalist']=table.index==gs.best_index_
        assert table.loc[gs.best_index_,'model']!='Dummy'
        assert np.isfinite(table.F1_mean).all()
        feature_rows=[]
        for j,(a,b) in enumerate(folds):
            prep=make_pipe(route,cache)[:2]
            prep.fit_transform(x.iloc[a],y[a])
            names=selected_names(prep)
            feature_rows.extend((j,name) for name in names)
        feature_rows.extend(('refit',name) for name in selected_names(pipe))
        features=pd.DataFrame(feature_rows,columns=['fold','feature'])
        if model_dir is not None:
            model_dir.mkdir(parents=True,exist_ok=True)
            dump(pipe,model_dir/(route+'.joblib'),compress=2)
            table.to_csv(OUT/(route+'_grid.csv'),index=False)
            features.to_csv(OUT/(route+'_features.csv'),index=False)
            saved(dict(route=route,split=sha(OUT/'split.csv'),seconds=time.perf_counter()-started,
                       winner=table.iloc[gs.best_index_].model,refit_s=gs.refit_time_,
                       model_sha256=sha(model_dir/(route+'.joblib'))),OUT/(route+'_lock.json'))
        return table,features,pipe
def read_grid():
    return pd.concat([pd.read_csv(OUT/(k+'_grid.csv')) for k in ROUTES],ignore_index=True)
def fit_all(folder):
    OUT.mkdir(exist_ok=True)
    if (OUT/'test.csv').exists():raise RuntimeError('Sonuçlar mevcut. Yeniden üretim için ayrı bir çalışma kopyası kullanın.')
    df,tr,te,folds=partition()
    print('split',len(tr),len(te),[len(b) for a,b in folds],flush=True)
    for k in ROUTES:
        if (OUT/(k+'_lock.json')).exists() and (folder/(k+'.joblib')).exists():continue
        print('Start',k,flush=True)
        tab,_,model=search(k,folder,verbose=2)
        print(k,tab.loc[tab.finalist,['model','F1_mean','n']].to_dict('records'),flush=True)
    g=read_grid()
    best=g.loc[g.finalist].sort_values('F1_mean',ascending=False)
    lock={k:json.loads((OUT/(k+'_lock.json')).read_text(encoding='utf-8')) for k in ROUTES}
    assert all(x['split']==sha(OUT/'split.csv') for x in lock.values())
    assert len({tuple(pd.read_csv(OUT/(k+'_features.csv')).query("fold=='refit'").feature) for k in ROUTES})==4
    saved(dict(seed=SEED,primary='F1',threshold=.5,selected=best.iloc[0].route,locks=lock,
               grid_sha={k:sha(OUT/(k+'_grid.csv')) for k in ROUTES}),OUT/'frozen.json')
    print(best[['route','model','F1_mean','n']],flush=True)
if __name__=='__main__':fit_all(Path(sys.argv[1]).resolve())

