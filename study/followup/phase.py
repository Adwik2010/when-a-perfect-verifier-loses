"""Midpoint model, paired waveform controls and a fixed persistent command shift."""
from retain import *
def wave(t,seed,x,independent):
    task=TASKS[t]
    base=m._bank(seed,x,task,24)
    if not independent:return base
    rng=np.random.default_rng([seed,90831,m.TASKS.index(task)])
    z=rng.normal(size=(24,8))
    if t==2:
        d=x[-3:-1]-x[4:6];d=d/np.max(np.abs(d))
        b=np.c_[d[0]+.31*z[:,0],d[1]+.24*z[:,1],.11*z[:,2],.6+.41*z[:,3]]
        scale=[.16,.10,.07,.15]
    elif t==4:
        b=np.c_[.32*z[:,0],.86+.27*z[:,1],.30*z[:,2],.07+.37*z[:,3]]
        scale=[.18,.12,.15,.15]
    else:raise ValueError(t)
    def delta(z2):
        r=np.sin(np.linspace(0.,2*np.pi,28,endpoint=False))[None,:,None]
        return np.clip(b[:,None,:]+r*(scale*z2)[:,None,:],-1,1).astype('f')
    assert np.array_equal(delta(z[:,4:]),base)
    changed=delta(np.random.default_rng([seed,40553]).normal(size=(24,4)))
    base[:,14:]=changed[:,14:]
    return base
def episode(seed,t,models,independent,mid=None):
    rng=np.random.default_rng([seed,18837])
    i=int(rng.integers(4))
    offset=.12*np.random.default_rng([seed,7342]).standard_normal(3)
    def shift(a):
        r=a.copy();r[...,:3]=np.clip(a[...,:3]+offset,-1,1)
        return r
    task=TASKS[t]
    e,x,_=m._start(seed,task)
    a=wave(t,seed,x,independent)
    p,v=predict(models,inputs(e,x,a))
    first=p[i,0];pair=np.argsort(-first[:16],kind='stable')[:2]
    row=dict(task=t,seed=seed,family='I' if independent else 'C',model=i,p=int(pair[0]),q=int(pair[1]),w=int(first.argmax()))
    for j,name in enumerate(['own','sibling','other']):
        row[name]=int(pair[v[i^j,0,pair].argmax()])
    snap=snapshot(e)
    paths={}
    ids=sorted({row[k] for k in 'pqw'}) if mid is not None else [row[rng.choice(list('pqw'))]]
    for idx in ids:
        obs,hit=halfway(e,snap,shift(a[idx]))
        # Both independent fresh halves have identical marginal laws. Couple fresh draws across C and I.
        u=m._bank((seed<<32)|0x46424532,obs,task,24)
        tail=a[idx,14:]
        if mid is None:
            bank=np.concatenate([tail[None],u[:4,14:],u[4:7,:14]])
            d={k:x[0] for k,x in inputs(e,obs,bank).items()}
            reward,z,end=run14(e,shift(bank))
            return dict(**d,quality=(reward.max(1)/10.).astype('f'),success=z.max(1).astype('f'),end=end.astype('f'))
        bank=np.concatenate([u[:,14:],tail[None],u[:,:14]])
        scores=predict(mid,inputs(e,obs,bank))[0][0,0]
        pick=dict(K=24,F=int(scores[:24].argmax()),R=int(scores[np.r_[:23,24]].argmax()),S=25+int(scores[25:].argmax()))
        if pick['R']==23:pick['R']=24
        keep=np.unique(list(pick.values()))
        _,z,_=run14(e,shift(bank[keep]))
        val=dict(zip(keep,np.maximum(z.max(1),hit).astype(int)))
        paths[idx]=dict(H=int(hit),**{k:val[q] for k,q in pick.items()},**{'id'+k:q for k,q in pick.items()})
    for k in 'pqw':row.update({k+z:v for z,v in paths[row[k]].items()})
    return row
def model(t,root):return learn(load(root/f'{t}_train.npz'),39801)
def prepare(t,root,out):
    net=model(t,root)
    data=[]
    for j in range(512):
        seed=1400000+t*10000+j
        data.append(episode(seed,t,net,int(np.random.default_rng([seed,599]).integers(2))))
        if j%128==0:print('mid',t,j,flush=True)
    path=out/f'mid{t}.npz'
    with path.open('xb') as f:np.savez_compressed(f,**{k:np.stack([r[k] for r in data]) for k in data[0]})
    m.close()
def test(t,start,root,out):
    net=model(t,root);mid=learn(load(out/f'mid{t}.npz'),51221)
    with (out/f'phase{t}_{start}.csv').open('x',newline='') as f:
        for j in range(256):
            seed=1500000+t*10000+start+j
            for alt in [0,1]:
                row=episode(seed,t,net,alt,mid)
                if not j and not alt:w=csv.DictWriter(f,list(row));w.writeheader()
                w.writerow(row)
            if j%64==0:print('test',t,start,j,flush=True)
    m.close()
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=int(sys.argv[3])) as pool:
        jobs=[pool.submit(prepare,t,root,out) for t in [2,4]]
        for job in jobs:job.result()
        jobs=[pool.submit(test,t,j,root,out) for j in range(0,1024,256) for t in [2,4]]
        for job in jobs:job.result()
