"""Fixed comparison from protocol.md. Running --self-test never reads any project data."""
import sys, argparse, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'shared'))
from compare import (fold,draw,model,digest,prep,derive_seed,DATA,development_holdout_split,
    file_sha256,load_dataset,average_precision_score,roc_auc_score,np,pd,sklearn,scipy,platform)
from concurrent.futures import ProcessPoolExecutor
LOCK='9d8c54fa950bb5c6ba9270f1ae8a9225aa93b0ffa5f71575ff5984056502e5ba'

def layout(p,y):
    order=np.argsort(-p,kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(p[order])),len(y)-1]
    return order, ends, y[order]

def scores(plan,w):
    # Integer multiplicities represent a paired resample. Collapse tied scores together.
    order,ends,y=plan
    weight=w[order]
    n=np.cumsum(weight)[ends]
    pos=np.cumsum(weight*y)[ends]
    neg=n-pos
    dp=np.diff(pos,prepend=0); dn=np.diff(neg,prepend=0)
    ap=np.sum(dp*pos/np.maximum(1,n))/pos[-1]
    auc=np.sum(dn*(pos-.5*dp))/(pos[-1]*neg[-1])
    return np.array([ap,auc])

def selftest():
    rng=np.random.default_rng(802)
    for n in [30,401]:
        y=rng.integers(0,2,n)
        for p in [np.ones(n),rng.random(n),rng.integers(0,8,n)]:
            plan=layout(p,y)
            for _ in range(10):
                idx=rng.choice(n,n)
                w=np.bincount(idx,minlength=n)
                np.testing.assert_allclose(scores(plan,w),[average_precision_score(y[idx],p[idx]),roc_auc_score(y[idx],p[idx])],rtol=1e-12)
    print('60 bootstrap checks against sklearn passed',flush=True)

def summarize(y,P,d):
    # Input rows LR-real, LR-synthetic, RF-real, RF-synthetic.
    plans=[layout(p,y) for p in P]
    def one(w):
        arr=np.array([scores(t,w) for t in plans])
        d1=arr[1]-arr[0]; d2=arr[3]-arr[2]
        return np.vstack((arr,d1,d2,d1-d2))
    point=one(np.ones(len(y),dtype=int))
    for k,p in enumerate(P):
        np.testing.assert_allclose(point[k],[average_precision_score(y,p),roc_auc_score(y,p)],atol=1e-12)
    seed=derive_seed(42,d,'reserved','paired-bootstrap')
    rng=np.random.default_rng(seed)
    groups=[np.where(y==k)[0] for k in (0,1)]
    boot=np.empty((5000,7,2))
    for k in range(len(boot)):
        idx=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups])
        w=np.bincount(idx,minlength=len(y))
        boot[k]=one(w)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    names=['LR_real','LR_copula','RF_real','RF_copula','LR_difference','RF_difference','LR_minus_RF_difference']
    return pd.DataFrame([dict(dataset=d,n_test=len(y),n_events=y.sum(),statistic=name,metric=metric,
        estimate=point[i,j],low=lo[i,j],high=hi[i,j],seed=seed,draws=5000)
        for i,name in enumerate(names) for j,metric in enumerate(('AP','AUROC'))])

def run(args):
    data,d,out,local=args
    b=load_dataset(d,data)
    ref=json.loads((HERE.parent/'shared/primary/run.json').read_text())
    assert file_sha256(b.source_path)==ref['sha256'][d]
    X,Xv,y,z=development_holdout_split(b,holdout_size=.2,random_state=42)
    idx=Xv.index.to_numpy()
    T,V=prep(b,X,y,Xv,'reserved')
    y=y.reset_index(drop=True)
    S,u,seed=draw(d,'reserved',T,y)
    assert np.array_equal(np.bincount(y),np.bincount(u))
    P=[]; details=[]
    for m in ['LR','RF']:
        for which,A,w in [('real',T,y),('copula',S,u)]:
            fp=digest(A,w)
            clf=model(d,'reserved',m)
            # Fit trees in parallel, always add their predictions in serial order.
            if m=='RF': clf.set_params(n_jobs=3 if d==DATA[0] else 1)
            clf.fit(A,w)
            if m=='RF': clf.set_params(n_jobs=1)
            P.append(clf.predict_proba(V)[:,1])
            assert digest(A,w)==fp
            details.append(dict(dataset=d,n_real=len(y),n_fit=len(w),regime=which,model=m,training_sha256=fp,
                generator_seed=seed,model_seed=clf.random_state))
            del clf
    assert details[0]['training_sha256']==details[2]['training_sha256']
    assert details[1]['training_sha256']==details[3]['training_sha256']
    np.savez_compressed(local/(d+'.npz'),idx=idx,y=np.asarray(z),pred=np.asarray(P))
    pd.DataFrame(details).to_csv(out/(d+'_fit.csv'),index=False)
    summarize(np.asarray(z),P,d).to_csv(out/(d+'_results.csv'),index=False)
    print('Completed',d,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--data-dir',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--private-dir',type=Path)
    ap.add_argument('--evaluate',nargs='+',choices=DATA)
    a=ap.parse_args()
    selftest()
    if a.self_test: sys.exit(0)
    if not (a.evaluate and a.private_dir and a.out and a.data_dir): ap.error('Specify datasets, data, output and private directories')
    assert len(set(a.evaluate))==len(a.evaluate)
    assert file_sha256(HERE/'protocol.md')==LOCK
    a.out.mkdir(exist_ok=False,parents=True)
    a.private_dir.mkdir(exist_ok=False,parents=True)
    meta=dict(protocol_sha256=LOCK,datasets=a.evaluate,python=platform.python_version(),numpy=np.__version__,
              sklearn=sklearn.__version__,scipy=scipy.__version__,pandas=pd.__version__,script_sha256=file_sha256(__file__),
              compare_sha256=file_sha256(HERE.parent/'shared/compare.py'))
    (a.out/'manifest.json').write_text(json.dumps(meta,indent=2))
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,[(a.data_dir,d,a.out,a.private_dir) for d in a.evaluate]))
