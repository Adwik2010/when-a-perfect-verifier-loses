"""Usage: python -B stock.py SOFTWARE BANKS RESULTS [TASK ...].
Run public env.step from reset for every sampled trajectory, no restores.
Sampling uses only sizes, never outcomes. No fitted network is needed.
"""
import json,os,sys
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT']='1'
software,banks,results=map(Path,sys.argv[1:4])
sys.path.insert(0,str(software))
import numpy as np
from metaworld.env_dict import ALL_V3_ENVIRONMENTS
from gym_pusht.envs.pusht import PushTEnv
import mujoco
import mwsim, pushsim

def make(t):
    if not t:return PushTEnv()
    env=ALL_V3_ENVIRONMENTS[name](render_mode='rgb_array',camera_name='corner2',width=224,height=224)
    env.model.cam_pos[2]=[.75,.075,.7]
    env._partially_observable=False
    del env.sawyer_observation_space
    env._set_task_called=True
    env.original=(env.model.body_pos.copy(),env.model.site_pos.copy())
    return env

def start(seed,prefix):
    if not t:
        return env.reset(seed=seed)
    env.model.body_pos[:],env.model.site_pos[:]=env.original
    mujoco.mj_resetData(env.model,env.data)
    env.seed(seed)
    space=env._random_reset_space
    while True:
        vector=env.np_random.uniform(space.low,space.high)
        if t>2 or np.hypot(*(vector[:2]-vector[3:5]))>=.15:break
    env._freeze_rand_vec=True
    env._last_rand_vec=vector
    env.reset()
    for u in prefix:
        obs,_,done,cut,info=env.step(u)
        assert not (done or cut or env._did_see_sim_exception)
    return obs,info

def plan(seed,obs,info,n):
    if t:return mwsim._bank(seed,obs,name,n)
    return pushsim._bank(seed,obs,info['goal_pose'],n)

def roll(path):
    rewards=[]
    hits=[]
    for u in path:
        obs,r,done,cut,info=env.step(u if t else (1+u)*256)
        if t:
            assert not env._did_see_sim_exception
            rewards.append(float(r))
            hits.append(int(info['success']))
        else:
            rewards.append(info['coverage'])
            hits.append(int(info['is_success']))
        if done or cut:
            assert not t and hits[-1]
            break
    return obs,info,rewards,hits

def summary(rewards,hits):
    return [max(hits),np.float32(max(rewards)/(10 if t else 1)),len(hits)]

def exact(x,y,what):
    np.testing.assert_array_equal(x,y,err_msg=f'{t} {seed} {what}')

def compare(bank,i,jj):
    k=bank['actions'].shape[1]
    if t:
        fast,obs0,prefix=mwsim._start(seed,name)
        rewards,success,end=mwsim._roll(fast,bank['actions'][i,jj])
    else:
        prefix=[]
    n=0
    for c,j in enumerate(jj):
        obs,info=start(seed,prefix)
        if t:exact(obs,obs0,'prefix')
        if not c:
            if t:
                state,prop,rgb=obs.astype('f'),obs[:4].astype('f'),env.render()[::-1]
            else:
                goal=info['goal_pose']
                state=np.r_[obs[:4]/256-1,np.sin(obs[4]),np.cos(obs[4]),goal[:2]/256-1,np.sin(goal[2]),np.cos(goal[2])].astype('f')
                prop,rgb=np.r_[info['pos_agent'],info['vel_agent']],env._render()
            exact(state,bank['obs'][i],'state')
            exact(prop,bank['prop'][i],'proprioception')
            exact(rgb,bank['rgb'][i],'RGB')
            actions=plan(seed,obs,info,k)
            exact(actions,bank['actions'][i],'start-only actions')
            exact(plan(seed,obs,info,min(16,k)),actions[:16],'width stability')
        final,_,r,h=roll(actions[j])
        n+=len(h)
        if t:
            exact(h,success[c],'success vector')
            exact(r,rewards[c],'reward vector')
            exact(final[:18],end[c],'end')
            recorded=final[:18].astype('f')
        else:recorded=np.r_[final[:4],np.sin(final[4]),np.cos(final[4])]
        exact(recorded,bank['end'][i,j],'stored end')
        exact(summary(r,h),[bank[key][i,j] for key in ('success','quality','lengths')],'stored outcomes')
    return n

def feedback(row):
    prefix=mwsim._start(seed,name)[2] if t else []
    seen={}
    for mode in ('','first_only_'):
        for method,x in row['first'].items():
            y=row[mode+'second'][method]
            if (x,y) not in seen:
                obs,info=start(seed,prefix)
                a=plan(seed,obs,info,24)
                mid,info,r,h=roll(a[x,:(14 if t else 21)])
                if t or not any(h):
                    assert y>=0
                    b=plan((seed<<32)|0x46424532,mid,info,24)
                    _,_,r2,h2=roll(b[y])
                    r.extend(r2)
                    h.extend(h2)
                else: assert y==-1
                seen[x,y]=summary(r,h)
            exact(seen[x,y],[row[mode+key][method] for key in ('success','quality','steps')],'feedback')
    assert row['n_histories']==len(seen)
    return len(seen),sum(x[-1] for x in seen.values())

if __name__=='__main__':
    assert __debug__
    for t in (list(map(int,sys.argv[4:])) or range(5)):
        name=('pusht','reach-v3','push-v3','drawer-open-v3','button-press-v3')[t]
        rng=np.random.default_rng([600024,t])
        env=make(t)
        try:
            for part in ('train','cal','test'):
                with np.load(banks/f'{t}_{part}.npz') as data:bank=dict(data)
                n,k=bank['success'].shape
                controls=0
                rows=rng.choice(n,3,replace=False)
                for i in rows:
                    seed=int(bank['seed'][i])
                    jj=rng.choice(k,5,replace=False)
                    controls+=compare(bank,i,jj)
                print(name,part,rows,'15 branches',controls,'controls exact',flush=True)
            logs=[json.loads(x) for x in (results/'feedback'/f'{t}.jsonl').read_text().splitlines()]
            assert len(logs)==256
            rows=rng.choice(256,5,replace=False)
            trials=steps=0
            for i in rows:
                seed=int(logs[i]['seed'])
                runs,controls=feedback(logs[i])
                trials+=runs
                steps+=controls
            print(name,'feedback',rows,trials,'histories',steps,'controls exact',flush=True)
        finally:env.close()
    print('PASS')
