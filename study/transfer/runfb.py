import sys,json
from pathlib import Path
from sample import TASKS
from net import learn,load
from feedback import episode
from latency import width
def run(t,banks,out):
    w=width(out/'timing'/f'pilot{t}.csv')
    net=learn(load(banks/f'{t}_train.npz'),39801)
    path=out/'feedback'
    path.mkdir(exist_ok=True)
    first=960000+10000*t
    with (path/f'{t}.jsonl').open('x') as f:
        for seed in range(first,first+256):
            obj=episode(seed,TASKS[t],net,width=w)
            assert obj['oracle']>=max(obj['first_only_success'][n] for n in ['p','q','v1','v2','b3'])
            print(json.dumps(dict(seed=seed,**obj),default=lambda x:x.item(),separators=(',',':')),file=f)
            if seed%64==0:print(t,seed,flush=True)
    if t:
        import mwsim
        mwsim.close()
if __name__=='__main__':
    for t in map(int,sys.argv[3:]):run(t,Path(sys.argv[1]),Path(sys.argv[2]))
