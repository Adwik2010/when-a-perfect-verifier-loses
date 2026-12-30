"""Usage: python -B feedback_choices.py SOFTWARE BANKS RESULTS.
Score sampled first and second decisions from uninterrupted stock trajectories.
"""
import stock as sim
from stock import np,results,banks,json
from refit import choose
import net

def pick(a,obs,info):
    if sim.t:
        goal=obs[-3:]
        prop=obs[:4].astype('f')
        rgb=sim.env.render()[::-1]
    else:
        target=info['goal_pose']
        goal=np.r_[target[:2]/256-1,np.sin(target[2]),np.cos(target[2])]
        prop=np.r_[info['pos_agent'],info['vel_agent']]
        rgb=sim.env._render()
    # Only the goal slice of the original observation is supplied.
    data=dict(obs=goal[None].astype('f'),prop=prop[None],actions=a[None],rgb=rgb[None])
    p,v=net.predict(model,data)
    assert np.isfinite(p).all() and np.isfinite(v).all()
    ix=choose(p[0],v,24)
    ix['w24']=ix['w']
    return {m:int(j[0]) for m,j in ix.items()}

assert __debug__
for t,name in enumerate(('pusht','reach-v3','push-v3','drawer-open-v3','button-press-v3')):
    sim.t,sim.name=t,name
    model=net.learn(net.load(banks/f'{t}_train.npz'),39801)
    rows=[json.loads(x) for x in (results/'feedback'/f'{t}.jsonl').read_text().splitlines()]
    rng=np.random.default_rng([600024,t])
    for n,k in ((512,8),(512,24),(768,24)):
        rng.choice(n,3,replace=False)
        for _ in range(3):rng.choice(k,5,replace=False)
    sim.env=sim.make(t)
    count=0
    try:
        for i in rng.choice(256,5,replace=False):
            row=rows[i]
            seed=sim.seed=int(row['seed'])
            prefix=sim.mwsim._start(seed,name)[2] if t else []
            obs,info=sim.start(seed,prefix)
            a=sim.plan(seed,obs,info,24)
            first=pick(a,obs,info)
            assert row['first']==first,(seed,'first',first,row['first'])
            for j in set(first.values()):
                sim.start(seed,prefix)
                mid,info,r,h=sim.roll(a[j,:(14 if t else 21)])
                if not t and any(h):second=dict.fromkeys(first,-1)
                else:
                    b=sim.plan((seed<<32)|0x46424532,mid,info,24)
                    second=pick(b,mid,info)
                for m,x in first.items():
                    if x!=j:continue
                    assert second[m]==row['second'][m],(seed,j,m,second[m],row['second'][m])
                    assert second['w']==row['first_only_second'][m],(seed,j,m,'common')
                count+=1
        print(name,'5 starts',count,'prefixes, 195 branch indices exact',flush=True)
    finally:sim.env.close()
print('PASS')
