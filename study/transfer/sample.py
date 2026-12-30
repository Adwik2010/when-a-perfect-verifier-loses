"""Collect unfiltered candidate banks with independent action replays. No training."""
import os,sys,time
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[n]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
TASKS=['pusht','reach-v3','push-v3','drawer-open-v3','button-press-v3']
def one(args):
    task,seed,k=args
    if task=='pusht':
        from pushsim import episode
        result=episode(seed,k)
    else:
        from mwsim import episode
        result=episode(seed,k,task)
    out={z:np.asarray(result[z]) for z in ['rgb','obs','prop','actions','quality','success','end','lengths']}
    assert out['rgb'].ndim==3 and out['rgb'].shape[-1]==3
    assert out['actions'].shape[0]==k
    assert all(np.isfinite(a).all() for a in out.values())
    assert np.isin(out['success'],[0,1]).all()
    return dict(seed=seed,**out)
def sample(path,task,first,n,k,workers):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists(): raise FileExistsError(path)
    a=time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        result=[]
        for j,z in enumerate(pool.map(one,[(task,i,k) for i in range(first,first+n)],chunksize=4)):
            result.append(z)
            if j%64==0:print(task,j,round(time.monotonic()-a,2),flush=True)
    arr={key:np.stack([r[key] for r in result]) for key in result[0]}
    with path.open('xb') as f:
        np.savez_compressed(f,**arr)
    print('saved',task,n,k,round(time.monotonic()-a,2),flush=True)
if __name__=='__main__':
    sample(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
