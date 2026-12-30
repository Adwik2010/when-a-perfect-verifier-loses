"""Generate fixed predictions and label caches. Do not examine before locking analysis."""
import sys,os,csv,hashlib,gc
from pathlib import Path
from net import learn,load,predict
import numpy as np,psutil,time
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def fit(t,root,out):
    train=load(root/f'{t}_train.npz')
    ds={k:load(root/f'{t}_{k}.npz') for k in ['cal','test']}
    assert len(np.unique(np.concatenate([d['seed'] for d in [train,*ds.values()]])))==1792
    with (out/f'source{t}.csv').open('x',newline='') as f:
        c=csv.writer(f)
        c.writerow(['split','key','shape','dtype','sha256'])
        for split,d in [('train',train),*ds.items()]:
            for k,a in d.items():c.writerow([split,k,repr(a.shape),a.dtype,digest(a)])
    for split,d in ds.items():
        np.savez_compressed(out/f'{t}_{split}.npz',**{k:d[k] for k in ('seed','quality','success','lengths')})
    with (out/f'fit{t}.csv').open('x',newline='') as f:
        c=csv.writer(f)
        c.writerow(['task','fit','one','two','three','four','rss_mb','scoring_sec'])
        for seed in range(39801,39809):
            net=learn(train,seed)
            tic=time.perf_counter()
            for split,d in ds.items():
                p,v=predict(net,d)
                assert np.isfinite(p).all() and np.isfinite(v).all()
                np.savez_compressed(out/f'{t}_{split}_{seed}.npz',p=p,v=v)
            c.writerow([t,seed,*net['times'],psutil.Process().memory_info().rss/1e6,time.perf_counter()-tic])
            f.flush()
            print(t,seed,flush=True)
if __name__=='__main__':
    dst=Path(sys.argv[2]);dst.mkdir(exist_ok=True,parents=True)
    for t in map(int,sys.argv[3:]):
        fit(t,Path(sys.argv[1]),dst)
        gc.collect()
