"""Audit the two tail experiments by reconstruction from seeds and native step().

Use -B, one thread and no -O. Inputs: transfer, banks, retention CSV directory,
phase CSV/NPZ directory, followed by task numbers to check. Optional --all-w
replays all 24 fresh candidates for the first retained start per task.
"""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import mujoco
from metaworld.env_dict import ALL_V3_ENVIRONMENTS

names = ['', 'reach-v3','push-v3','drawer-open-v3','button-press-v3']
rng = np.random.default_rng

def step(e,u):
    x,r,d,c,info=e.step(u)
    assert not (d or c or e._did_see_sim_exception)
    return x, float(r), bool(info['success'])

def approach(env,t,s):
    e,bodies,sites=env
    e.model.site_pos[:]=sites
    e.model.body_pos[:]=bodies
    mujoco.mj_resetData(e.model,e.data)
    e.seed(s)
    sp=e._random_reset_space
    while True:
        v=e.np_random.uniform(sp.low,sp.high)
        if t>2 or np.linalg.norm(v[:2]-v[3:5])>=.15: break
    e._last_rand_vec=v
    e._freeze_rand_vec=True
    x,_=e.reset()
    obj=x[4:7]
    if t==4:
        moves=[(32,obj+[-.003,-.094,.001],0)]
    elif t==2:
        d=x[-3:-1]-obj[:2]
        a=obj+[-.005,0,.038]
        b=a.copy()
        b[:2]+=.06*d/max(abs(d))
        moves=[(13,[*a[:2],.19],0),(7,a,0),(12,a,.6),(6,b,.7)]
    elif t==1:
        moves=[(14,(x[-3:]+[0,0,.05]+e.hand_init_pos)/2,0)]
    elif t==3:
        a=obj+[-.003,-.005,.004]
        moves=[(19,[*a[:2],.2],-1),(16,a,-1)]
    for n,point,grip in moves:
        for _ in range(n):
            delta=(point-e.data.mocap_pos[0])/e.action_scale
            x,_,_=step(e,np.array([*delta,grip],np.float32).clip(-1,1))
    assert e.curr_path_length==[0,14,38,35,32][t]
    return x

def proposals(t,s,x,independent=False):
    z=rng([s,90831,t-1]).standard_normal((24,8))
    if t==4:
        mean=[0,.86,0,.07]
        spread=[.32,.27,.30,.37]
        amp=[.18,.12,.15,.15]
    elif t==2:
        v=x[-3:-1]-x[4:6]
        mean=[*(v/max(abs(v))),0,.60]
        spread=[.31,.24,.11,.41]
        amp=[.16,.10,.07,.15]
    elif t==1:
        diff=x[-3:]+[0,0,.05]-x[:3]
        mean=[*diff,0]
        spread=[.061,.061,.061,.35]
        amp=[.13,.13,.13,.15]
    elif t==3:
        mean=[0,-1,0,-.85]
        spread=[.24,.24,.22,.48]
        amp=[.14,.15,.10,.15]
    base=mean+spread*z[:,:4]
    if t==1: base[:,:3]/=.21
    first=z[:,4:]
    last=rng([s,40553]).standard_normal((24,4)) if independent else first
    coeff=np.repeat(np.stack([first,last],axis=1),14,axis=1)
    wave=np.sin(np.arange(28)*(np.pi/14))
    return (base[:,None]+(coeff*amp)*wave[None,:,None]).clip(-1,1).astype('f')

def rank(net,e,x,a):
    img=e.render()[::-1].copy()
    x=x.astype('f')[None]
    p,v=predict(net,dict(rgb=img[None],obs=x,prop=x[:,:4],actions=a[None]))
    assert np.isfinite([p,v]).all()
    return p[:,0],v[:,0]

def native(e,u,bias):
    hit=False
    for a in u.copy():
        if bias is not None:
            a[:3]=np.clip(a[:3]+bias,-1,1)
        x,_,ok=step(e,a)
        hit |= ok
    return x,int(hit)

def audit(env,row,net,mid,all_w):
    t,s,i=row['task'],row['seed'],row['model']
    phase=mid is not None
    bias=.12*rng([s,7342]).normal(size=3) if phase else None
    e=env[0]
    x=approach(env,t,s)
    a=proposals(t,s,x,row.get('family')=='I')
    p,v=rank(net,e,x,a)
    pair=sorted(range(16),key=p[i].__getitem__,reverse=True)[:2]
    w=max(range(24),key=p[i].__getitem__)
    assert pair+[w]==[row[k] for k in 'pqw'], (s,pair,w,row)
    for j,k in enumerate(['own','sibling','other']):
        assert row[k]==max(pair,key=v[i^j].__getitem__), (s,k,row)
    n=0
    for path in sorted(set(pair+[w])):
        keys=[k for k in 'pqw' if row[k]==path]
        if n: np.testing.assert_array_equal(x,approach(env,t,s))
        obs,h=native(e,a[path,:14],bias)
        b=proposals(t,(s<<32)+0x46424532,obs)
        tail=a[path,14:]
        if phase:
            choices=[*b[:,14:],tail,*b[:,:14]]
            data=np.stack(choices)
        else:
            choices=[*b[:,:14],tail]
            pad=np.tile(tail[-1],(14,1))
            data=np.stack([*b,np.vstack((tail,pad)),np.vstack((tail,pad*0))])
        scores=rank(mid if phase else net,e,obs,data)[0][0 if phase else i]
        def best(ids):
            return max(ids,key=scores.__getitem__)
        ids=dict(K=24,F=best(range(24)),R=best([*range(23),24]))
        if phase: ids['S']=best(range(25,49))
        else:
            ids['L']=best(range(23))
            ids['Z']=min(24,best([*range(23),25]))
        for k in keys:
            assert h==row[k+'H'], (s,k,'H',h,row)
            for label,j in ids.items():
                assert j==row[k+'id'+label],(s,k,label,j,row)
        check_all=all_w and not phase and path==w
        outcomes={}
        for j in (range(25) if check_all else sorted(set(ids.values()))):
            if outcomes:
                np.testing.assert_array_equal(x,approach(env,t,s))
                y,early=native(e,a[path,:14],bias)
                np.testing.assert_array_equal(y,obs)
                assert early==h
            _,late=native(e,choices[j],bias)
            outcomes[j]=int(h or late)
            assert e.curr_path_length==[0,14,38,35,32][t]+28
            n+=1
        for k in keys:
            for label,j in ids.items():
                assert outcomes[j]==row[k+label],(s,k,label,j,outcomes[j],row)
        if check_all:
            hits=sum(outcomes[j] for j in range(24))
            assert row['fresh_hits']==hits and row['attainable']==int(hits>0)
    print('OK',row.get('family','retention'),s,'fit',row.get('fit',39801),'role',i,
          'initial paths',len(set(pair+[w])),'native trajectories',n,flush=True)
    return n

def rows(path,t,phase):
    with path.open(newline='') as f: data=f.readlines()
    assert len(data)==(513 if phase else 1025)
    ans=[]
    for j,item in enumerate(csv.DictReader(data)):
        r={k:int(v) if k!='family' else v for k,v in item.items()}
        s=r['seed']
        assert r['task']==t
        if phase:
            assert s==1500000+10000*t+j//2 and r['family']=='CI'[j%2]
            assert rng([s,18837]).integers(4)==r['model']
        else:
            assert s==1300000+10000*t+j
            assert rng([s,73159]).integers(32)==4*(r['fit']-39801)+r['model']
        ans.append(r)
    return ans

def sample(data):
    tests=[lambda r:True,lambda r:r['wK']!=r['wF'],lambda r:r['widR']==24,
           lambda r:r['widF']==23,lambda r:r['wH'],lambda r:r['w']>=16]
    indices=set()
    for test in tests:
        for j,r in enumerate(data):
            if j not in indices and test(r):
                indices.add(j)
                break
    return sorted(indices)

def run(t,args):
    data=load(args.banks/f'{t}_train.npz')
    e=ALL_V3_ENVIRONMENTS[names[t]](render_mode='rgb_array',camera_name='corner2',
                                     width=224,height=224)
    e.model.cam_pos[2]=[.75,.075,.7]
    e._partially_observable=False
    del e.sawyer_observation_space
    e._set_task_called=True
    env=e,e.model.body_pos.copy(),e.model.site_pos.copy()
    fits={}
    n=count=0
    try:
        for phase in ([False,True] if t in (2,4) else [False]):
            path=args.phase/f'phase{t}_0.csv' if phase else args.raw/f'{t}_0.csv'
            ds=rows(path,t,phase)
            print('seed/assignment checks',path.name,len(ds),'OK',flush=True)
            mid=learn(load(args.phase/f'mid{t}.npz'),51221) if phase else None
            ids=sample(ds)
            if phase: ids=sorted({j^b for j in ids for b in [0,1]})
            for j in ids:
                r=ds[j]
                key=r.get('fit',39801)
                if key not in fits: fits[key]=learn(data,key)
                n+=audit(env,r,fits[key],mid,args.all_w and j==0)
                count+=1
    finally:
        e.close()
    print('task',t,'checked rows',count,'native trajectories',n,flush=True)

if __name__=='__main__':
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('transfer','banks','raw','phase'): parser.add_argument(name,type=Path)
    parser.add_argument('tasks',type=int,nargs='+')
    parser.add_argument('--all-w',action='store_true')
    args=parser.parse_args()
    sys.path.insert(0,str(args.transfer))
    from net import load,learn,predict
    for t in args.tasks: run(t,args)
