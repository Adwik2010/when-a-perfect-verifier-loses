"""Compare the two scoring procedures on literally identical executable prefixes."""
from phase import *
def one(t,seed,net,mid):
    task=TASKS[t]
    i=int(np.random.default_rng([seed,18837]).integers(4))
    e,x,_=m._start(seed,task)
    a=m._bank(seed,x,task,24)
    w=int(predict(net,inputs(e,x,a))[0][i,0].argmax())
    noise=np.random.default_rng([seed,7342]).standard_normal(3)
    state=snapshot(e)
    rows=[]
    for sd in [0.,.12]:
        def shift(q):
            s=q.copy();s[...,:3]=np.clip(q[...,:3]+sd*noise,-1,1)
            return s
        obs,hit=halfway(e,state,shift(a[w]))
        b=m._bank((seed<<32)|0x46424532,obs,task,24)
        d=inputs(e,obs,b)
        j=int(predict(net,d)[0][i,0].argmax())
        d['actions']=b[None,:,:14]
        k=int(predict(mid,d)[0][0,0].argmax())
        plans=np.stack([a[w,14:],b[j,:14],b[k,:14]])
        z=np.maximum(hit,run14(e,shift(plans))[1].max(1)).astype(int)
        if j==k:assert z[1]==z[2]
        rows.append(dict(task=t,seed=seed,model=i,sd=sd,w=w,j=j,m=k,early=int(hit),K=z[0],J=z[1],M=z[2]))
    return rows
def run(t,start,banks,phasepath,out):
    net=model(t,banks);mid=learn(load(phasepath/f'mid{t}.npz'),51221)
    with (out/f'control{t}_{start}.csv').open('x',newline='') as f:
        for j in range(512):
            rows=one(t,1600000+t*10000+start+j,net,mid)
            if not j:w=csv.DictWriter(f,list(rows[0]));w.writeheader()
            w.writerows(rows)
            if j%128==0:print(t,start,j,flush=True)
    m.close()
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    out=Path(sys.argv[3]);out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=int(sys.argv[4])) as pool:
        jobs=[pool.submit(run,t,j,Path(sys.argv[1]),Path(sys.argv[2]),out) for j in range(0,1536,512) for t in [2,4]]
        for job in jobs:job.result()
