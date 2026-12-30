"""Fixed random mixture over fitted models. Keep vs forced replacement vs second-stage tail inclusion."""
import os,sys,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'transfer'))
from net import learn,predict,load
import mwsim as m,numpy as np
from sample import TASKS
def run14(e,plans):
    assert plans.shape[1:]==(14,4) and m.HORIZON==28
    m.HORIZON=14
    try:return m._roll(e,plans)
    finally:m.HORIZON=28
def inputs(e,x,a):
    return dict(rgb=m._frame(e)[None],obs=x[None].astype('f'),prop=x[None,:4].astype('f'),actions=a[None])
def snapshot(e):return (m._snapshot(e),e._prev_obs.copy(),e.curr_path_length)
def halfway(e,state,a):
    s,prev,clock=state
    m.mj.mj_setState(e.model,e.data,s,m._STATE)
    e._prev_obs=prev.copy();e.curr_path_length=clock
    hit=False
    for u in a[:14]:
        x,_,done,cut,info=e.step(u)
        assert not done and not cut and not e._did_see_sim_exception
        hit|=bool(info['success'])
    return x,hit
def episode(t,seed,models):
    task=TASKS[t]
    j=int(np.random.default_rng([seed,73159]).integers(32))
    net=models[j//4]
    i=j%4
    e,x,_=m._start(seed,task)
    a=m._bank(seed,x,task,24)
    p,v=predict(net,inputs(e,x,a))
    p=p[i,0]
    pair=np.argsort(-p[:16],kind='stable')[:2]
    row=dict(task=t,seed=seed,fit=39801+j//4,model=i,p=int(pair[0]),q=int(pair[1]),w=int(p.argmax()))
    for z,name in enumerate(['own','sibling','other']):
        row[name]=int(pair[v[i^z,0,pair].argmax()])
    state=snapshot(e)
    paths={}
    for idx in sorted({row[k] for k in 'pqw'}):
        obs,hit=halfway(e,state,a[idx])
        b=m._bank((seed<<32)|0x46424532,obs,task,24)
        tail=a[idx,14:]
        repeat=np.pad(tail,((0,14),(0,0)),mode='edge')
        zero=np.pad(tail,((0,14),(0,0)))
        scores=predict(net,inputs(e,obs,np.concatenate([b,repeat[None],zero[None]])))[0][i,0]
        h=int(scores[:23].argmax());f=int(scores[:24].argmax())
        choices=dict(K=24,F=f,R=24 if scores[24]>scores[h] else h,L=h,Z=24 if scores[25]>scores[h] else h)
        ids=np.arange(25) if idx==row['w'] else np.unique(list(choices.values()))
        plans=np.concatenate((b[:,:14],tail[None]))[ids]
        _,y,_=run14(e,plans)
        val=dict(zip(ids,np.maximum(y.max(1),hit).astype(int)))
        if idx==row['w']:
            row['attainable']=max(val[j] for j in range(24))
            row['fresh_hits']=sum(val[j] for j in range(24))
        paths[idx]=dict(H=int(hit),**{k:val[q] for k,q in choices.items()},**{'id'+k:q for k,q in choices.items()})
    for k in 'pqw':
        row.update({k+z:v for z,v in paths[row[k]].items()})
    return row
def run(t,first,n,banks,out):
    d=load(banks/f'{t}_train.npz')
    nets=[learn(d,s) for s in range(39801,39809)]
    del d
    with (out/f'{t}_{first}.csv').open('x',newline='') as f:
        for j in range(n):
            row=episode(t,1300000+10000*t+first+j,nets)
            if not j:w=csv.DictWriter(f,list(row));w.writeheader()
            w.writerow(row)
            if j%128==0:print(t,first,j,flush=True)
    m.close()
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
    work=[(t,j,1024,root,out) for t in [4,2,3,1] for j in range(0,4096 if t==4 else 2048,1024)]
    with ProcessPoolExecutor(max_workers=int(sys.argv[3])) as pool:
        fut=[pool.submit(run,*job) for job in work]
        for f in fut:f.result()
