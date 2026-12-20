"""Focused repeated-split experiment. Development only. Reuse one draw by construction."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse, sys, time, hashlib, json, platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd
import sklearn, scipy
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from synthrep.config import PreprocessConfig
from synthrep.data import load_dataset,file_sha256
from synthrep.experiment import derive_seed,development_holdout_split
from synthrep.preprocessing import FoldPreprocessor
from synthrep.registry import make_model,make_generator

DATA=['give_me_credit','default_credit','adult','htru2']
def prep(b,X,y,V,split):
    p=FoldPreprocessor(categorical_columns=b.categorical_columns,numeric_columns=b.numeric_columns,
                       config=PreprocessConfig(random_state=derive_seed(42,b.name,'preprocess',split)))
    return p.fit_transform(X,y),p.transform(V)
def fold(data,d,s):
    b=load_dataset(d,data)
    X,_,y,_=development_holdout_split(b,holdout_size=.2,random_state=42)
    tr,va=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=42).split(X,y))[s]
    T,V=prep(b,X.iloc[tr],y.iloc[tr],X.iloc[va],s)
    return T,y.iloc[tr].reset_index(drop=True),V,y.iloc[va].reset_index(drop=True)
def draw(d,s,T,y):
    seed=derive_seed(42,d,'shared','copula',s)
    g,_=make_generator('copula',random_state=seed)
    a=g.fit(T,y).sample(len(y))
    return a.X,a.y,seed
def digest(X,y):
    h=hashlib.sha256(np.ascontiguousarray(X,dtype='<f8').tobytes())
    h.update(np.ascontiguousarray(y,dtype='<i8').tobytes())
    return h.hexdigest()
def model(d,s,m):
    name={'RF':'random_forest','RF10':'random_forest','HGB':'hist_gradient_boosting'}.get(m,'logreg')
    seed=derive_seed(42,d,name,'model',s)
    if m=='HGB':
        return HistGradientBoostingClassifier(max_iter=150,learning_rate=.1,max_leaf_nodes=31,
            min_samples_leaf=20,early_stopping=False,class_weight='balanced',random_state=seed)
    if name=='random_forest':
        return make_model(name,random_state=seed).set_params(n_jobs=1,min_samples_leaf=10 if m=='RF10' else 2)
    return make_model(name,random_state=seed,logreg_c={'LR':1.,'LR.1':.1,'LR10':10.}[m])
def task(args):
    data,out,d,s,models=args
    target=out/f'{d}_{s:02}.csv'
    t=time.monotonic()
    T,y,V,z=fold(data,d,s)
    S,u,g=draw(d,s,T,y)
    assert (y.value_counts().sort_index()==u.value_counts().sort_index()).all()
    sets={'real':(T,y),'copula':(S,u)}
    rows=[]
    for m in models:
        for regime,(X,w) in sets.items():
            fp=digest(X,w)
            fit=model(d,s,m).fit(X,w)
            p=fit.predict_proba(V)[:,1]
            assert digest(X,w)==fp
            rows.append(dict(dataset=d,split=s,model=m,regime=regime,ntrain=len(T),nval=len(z),
              generator_seed=g,model_seed=fit.random_state,training_sha256=fp,AP=average_precision_score(z,p),
              AUROC=roc_auc_score(z,p)))
            del fit
    pd.DataFrame(rows).to_csv(target,index=False)
    print(d,s,'complete',round(time.monotonic()-t,1),'sec',flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--datasets',nargs='+',choices=DATA,default=DATA)
    ap.add_argument('--models',nargs='+',choices=['LR','RF','RF10','LR.1','LR10','HGB'],default=['LR','LR.1','LR10','HGB','RF'])
    ap.add_argument('--splits',type=int,default=5,choices=range(1,51))
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    meta=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
              scipy=scipy.__version__,pandas=pd.__version__,splits=a.splits,models=a.models,
              sha256={d:file_sha256(load_dataset(d,a.data_dir).source_path) for d in a.datasets},
              script_sha256=file_sha256(__file__))
    (a.out/'run.json').write_text(json.dumps(meta,indent=2))
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(task,[(a.data_dir,a.out,d,s,a.models) for d in a.datasets for s in range(a.splits)]))
if __name__=='__main__':main()
