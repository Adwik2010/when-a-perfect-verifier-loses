"""Regenerate the first scored simulator input per task and replay both models."""
from pathlib import Path
import sys,csv
from sample import TASKS
import pushsim,mwsim,torch,numpy as np
from wmpredict import WM
from pushconvert import relative_actions
root=Path(sys.argv[1])
results=Path(sys.argv[2])
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
for t in [0,3,4]:
    seed=902000+10000*t
    if t:
        d=mwsim.episode(seed,24,TASKS[t],indices=range(6))
        ref=mwsim.goal_frame(seed,TASKS[t]);act=d['actions']
    else:
        d=pushsim.episode(seed,24,indices=range(6))
        ref=pushsim.goal_frame()
        act=relative_actions(d['prop'],d['actions'])/100
    act=np.pad(act,((0,0),(0,(-act.shape[1])%5),(0,0)))
    for k in ['jepa','dino']:
        with (results/'native'/f'{t}_{k}.csv').open() as f:r=next(csv.DictReader(f))
        assert int(r['seed'])==seed
        expected=[float(r['cost'+str(j)]) for j in range(6)]
        m=WM(root,'mw' if t else 'pt',k)
        g=m.encode(ref);s=m.encode(d['rgb'])
        got=m.score(s,d['prop'],act,g).numpy()
        np.testing.assert_allclose(got,expected,rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(np.argsort(got),np.argsort(expected))
        print(t,k,'max error',max(abs(got-expected)),flush=True)
        del m
    mwsim.close()
print('PASS 36 costs from 6 real input batches')
