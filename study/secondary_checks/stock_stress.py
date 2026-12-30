"""Use supplied approach and proposal law. Re-run with stock stepping at every control, no restores."""
import sys
from pathlib import Path
import numpy as np
packet=Path(sys.argv[1])
sys.path.insert(0,str(packet/'transfer'))
import mwsim as m
count=0
for t,task in enumerate(m.TASKS,1):
    data=np.load(packet/f'results/stress/raw{t}.npz',allow_pickle=False)
    n=0
    for i in (0,177,511,512,653,990,1279,1280,1752,2303):
        seed=1100000+t*10000+i
        bias=np.random.default_rng([seed,7342]).normal(size=3)
        _,obs,prefix=m._start(seed,task)
        opts=m._bank(seed,obs,task,24)
        for slot in range(0 if i<1280 else 2,3):
            for h,scale in enumerate([.12,.35]):
                env,_=m._reset(seed,task)
                for a in prefix:
                    state,_,end,cut,_=env.step(a)
                    assert not (end or cut or env._did_see_sim_exception)
                np.testing.assert_array_equal(state,obs)
                success=0
                for a in opts[data['ids'][i,slot]]:
                    cmd=np.r_[np.clip(a[:3]+bias*scale,-1,1),a[3]].astype(np.float32)
                    _,_,end,cut,info=env.step(cmd)
                    assert not (end or cut or env._did_see_sim_exception)
                    success=max(success,int(info['success']))
                assert success==data['success'][i,h,slot],(t,i,slot,scale)
                n+=1
    count+=n
    print(task,n,'matched branch records',flush=True)
m.close()
print('PASS',count)
