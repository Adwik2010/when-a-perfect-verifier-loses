"""Fresh open-loop executions with a common but unobserved control offset."""
import sys
from pathlib import Path
from sample import TASKS
from net import load,learn,predict
import numpy as np
import mwsim as m
def run(t,banks,out):
    net=learn(load(banks/f'{t}_train.npz'),39801)
    a=[]
    for j in range(2304):
        seed=1100000+10000*t+j
        e,x,_=m._start(seed,TASKS[t])
        act=m._bank(seed,x,TASKS[t],24)
        rgb=m._frame(e)
        p,v=predict(net,dict(obs=x[None].astype('f'),prop=x[None,:4].astype('f'),rgb=rgb[None],actions=act[None]))
        p=p[0,0];v=v[:,0]
        ij=np.argsort(-p[:16],kind='stable')[:2]
        ids=np.r_[ij,p.argmax()]
        keep,undo=np.unique(ids,return_inverse=True)
        if j>=1280:
            keep=ids[2:];undo=np.array([0])
        bias=np.random.default_rng([seed,7342]).standard_normal(3)
        state=m._snapshot(e)
        result=[]
        for scale in [.12,.35]:
            u=act[keep].copy()
            u[:,:,:3]=np.clip(u[:,:,:3]+scale*bias,-1,1)
            m.mj.mj_setState(e.model,e.data,state,m._STATE)
            rew,z,end=m._roll(e,u)
            val=z.max(1)[undo]
            result.append(val if j<1280 else [-1.,-1.,val[0]])
        a.append(dict(seed=seed,p=p,v=v,ids=ids,bias=bias,success=result))
        if j%128==0:print(t,j,flush=True)
    with (out/f'raw{t}.npz').open('xb') as f:
        np.savez_compressed(f,**{k:np.stack([v[k] for v in a]) for k in a[0]})
    m.close()
if __name__=='__main__':
    dst=Path(sys.argv[2]);dst.mkdir(exist_ok=True,parents=True)
    for t in map(int,sys.argv[3:]):run(t,Path(sys.argv[1]),dst)
