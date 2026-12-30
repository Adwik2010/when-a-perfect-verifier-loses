"""Check rows from each split of midpoint training against stock step()."""
from pathlib import Path
import sys
import replay as r
import numpy as np

def audit(t,banks,phase):
    net=learn(load(banks/f'{t}_train.npz'),39801)
    data=load(phase/f'mid{t}.npz')
    assert all(len(v)==512 for v in data.values())
    e=r.ALL_V3_ENVIRONMENTS[r.names[t]](render_mode='rgb_array',camera_name='corner2',
                                         width=224,height=224)
    e.model.cam_pos[2]=[.75,.075,.7]
    e._partially_observable=False
    del e.sawyer_observation_space
    e._set_task_called=True
    env=e,e.model.body_pos.copy(),e.model.site_pos.copy()
    eq=np.testing.assert_array_equal
    try:
        for j in (0,319,320,415,416,511):
            s=1400000+10000*t+j
            bias=r.rng([s,7342]).standard_normal(3)*.12
            independent=r.rng([s,599]).integers(2)
            draw=r.rng([s,18837])
            i=draw.integers(4)
            x=r.approach(env,t,s)
            a=r.proposals(t,s,x,independent)
            p=r.rank(net,e,x,a)[0][i]
            ids=sorted(range(16),key=p.__getitem__,reverse=True)[:2]+[int(np.argmax(p))]
            path=ids[draw.integers(3)]
            y,_=r.native(e,a[path,:14],bias)
            eq(data['obs'][j],y.astype('f'))
            eq(data['prop'][j],y[:4].astype('f'))
            eq(data['rgb'][j],e.render()[::-1])
            fresh=r.proposals(t,(s<<32)+0x46424532,y)
            bank=np.stack([a[path,14:],*fresh[:4,14:],*fresh[4:7,:14]])
            eq(bank,data['actions'][j])
            for z,commands in enumerate(bank):
                if z:
                    eq(r.approach(env,t,s),x)
                    eq(r.native(e,a[path,:14],bias)[0],y)
                u=commands.copy()
                u[:,:3]=np.clip(u[:,:3]+bias,-1,1)
                outs=[r.step(e,k) for k in u]
                eq(data['success'][j,z],int(any(g[2] for g in outs)))
                eq(data['end'][j,z],e._get_curr_obs_combined_no_goal().astype('f'))
                q=max(g[1] for g in outs)/10.
                np.testing.assert_allclose(data['quality'][j,z],q,atol=2e-7,rtol=0)
            print('midpoint OK',s,'CI'[independent],'role',i,'path',path,
                  'native trajectories',len(bank),flush=True)
    finally:
        e.close()

if __name__=='__main__':
    assert __debug__
    transfer,banks,phase=map(Path,sys.argv[1:])
    sys.path.insert(0,str(transfer))
    from net import learn,load,predict
    r.predict=predict
    for t in (4,2): audit(t,banks,phase)
