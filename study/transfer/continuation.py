import sys,csv
from pathlib import Path
from sample import TASKS
from net import learn,load
import numpy as np
import mwsim as m
from feedback import choices
def one(seed,task,net):
    e,obs,_=m._start(seed,task)
    def draw(seed,x):
        a=m._bank(seed,x,task,24)
        z=choices(net,dict(rgb=m._frame(e),prop=x[:4].astype('f'),obs=x.astype('f'),actions=a),24)
        return a,z
    a,z=draw(seed,obs)
    s=m._snapshot(e)
    prev=e._prev_obs.copy()
    clock=e.curr_path_length
    results={}
    for i in sorted(set(z[key] for key in ('w','p','q'))):
        m.mj.mj_setState(e.model,e.data,s,m._STATE)
        e._prev_obs=prev.copy();e.curr_path_length=clock
        hit=False
        for u in a[i,:14]:
            x,r,done,cut,info=e.step(u)
            assert not done and not cut and not e._did_see_sim_exception
            hit|=bool(info['success'])
        b,j=draw((seed<<32)|0x46424532,x)
        tail=np.pad(a[i,14:],((0,14),(0,0)))
        _,success,_=m._roll(e,np.stack([tail,b[j['w']]]))
        results[i]=[int(h) for h in (hit,hit or success[0,:14].any(),hit or success[1,:14].any(),hit or success[1].any())]
        assert results[i][-1]>=results[i][-2]
    d=dict(seed=seed,**z)
    for key in ('w','p','q'):
        for col,v in zip('HABC',results[z[key]]):d[key+col]=v
    return d
def run(t,banks,out):
    net=learn(load(banks/f'{t}_train.npz'),39801)
    with (out/f'{t}.csv').open('x',newline='') as f:
        for j in range(2560 if t==4 else 512):
            seed=1200000+10000*t+j
            row=one(seed,TASKS[t],net)
            if not j:
                writer=csv.DictWriter(f,list(row))
                writer.writeheader()
            writer.writerow(row)
            if j%128==0:print(t,j,flush=True)
    m.close()
if __name__=='__main__':
    out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
    for t in map(int,sys.argv[3:]):run(t,Path(sys.argv[1]),out)
