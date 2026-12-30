"""Select a feasible width on timing-only resets. Replay decisions at batch one."""
import os,sys,csv,time
from pathlib import Path
from sample import TASKS
from net import online,load,learn
import numpy as np,psutil
DEADLINE=25.
def args(name,w):
    if name[0]=='w':return int(name[1:] or w),None,False
    if name=='p':return 16,None,False
    return 16,int(name[1]),name[0]=='b'
def clock(t,net,seeds,names,w):
    if t:
        import mwsim as mw
    else:
        from pushconvert import render_and_plan
        from pushsim import PushTEnv
        e=PushTEnv()
    r=np.random.default_rng(74)
    for start in seeds:
        seed=int(start)
        if t:
            e,obs,pre=mw._start(seed,TASKS[t])
        else: state,info=e.reset(seed=seed)
        for ix in r.permutation(len(names)):
            name=names[ix]
            k,v,b=args(name,w)
            tic=time.perf_counter()
            if t:
                d=dict(obs=obs.astype('f'),prop=obs[:4].astype('f'),rgb=mw._frame(e),
                       actions=mw._bank(seed,obs,TASKS[t],k))
            else:d=render_and_plan(e,seed,state,info,k)
            mid=time.perf_counter()
            choice=online(net,d,k,v,b)
            toc=time.perf_counter()
            yield [t,seed,name,k,choice,(mid-tic)*1000,(toc-mid)*1000,(toc-tic)*1000,
                   psutil.Process().memory_info().rss/1e6]
    if t:mw.close()
    else:e.close()
def save(path,rows):
    with path.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['task','seed','policy','k','choice','inputs_ms','net_ms','total_ms','rss_mb'])
        writer.writerows(rows)
def width(path):
    with path.open() as f:rows=list(csv.DictReader(f))
    ok=[]
    for k in [16,18,20,24]:
        x=[float(z['total_ms']) for z in rows if int(z['k'])==k and z['policy'].startswith('w')]
        if np.percentile(x,95)<=DEADLINE:ok.append(k)
    return max(ok,default=16)
def run(t,root,out,phase):
    net=learn(load(root/f'{t}_train.npz'),39801)
    pilot=out/f'pilot{t}.csv'
    if phase=='pilot':
        first=870000+1000*t
        names=['w16','w18','w20','w24','v0','v1','v2','b3']
        rows=list(clock(t,net,range(first-2,first+64),names,24))
        save(pilot,rows[len(names)*2:])
        print(t,width(pilot),np.round(np.percentile([x[7] for x in rows if x[1]>=first],[50,95,99]),2),flush=True)
    else:
        w=width(pilot)
        names=['p','w','w18']+[a+str(j) for a in ['v','b'] for j in range(4)]
        first=902000+10000*t
        rows=list(clock(t,net,range(first-2,first+768),names,w))
        save(out/f'timing{t}.csv',rows[len(names)*2:])
        print(t,w,len(rows),flush=True)
if __name__=='__main__':
    out=Path(sys.argv[2])
    out.mkdir(parents=True,exist_ok=True)
    for t in map(int,sys.argv[4:]):run(t,Path(sys.argv[1]),out,sys.argv[3])
