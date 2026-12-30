"""Checkpoint scores only. No access to outcomes."""
import os,sys,csv,hashlib,time
from pathlib import Path
from sample import TASKS
from wmpredict import WM
from pushconvert import relative_actions
import torch,numpy as np,psutil
def run(root,out):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    import pushsim,mwsim
    for t in [0,3,4]:
        with np.load(root/'banks'/f'{t}_test.npz') as a:
            rgb,prop,acts,seeds=[a[k][:24].copy() for k in ['rgb','prop','actions','seed']]
        for kind in ['jepa','dino']:
            path=out/f'{t}_{kind}.csv'
            n=0
            if path.exists():
                with path.open() as f:n=len(list(csv.DictReader(f)))
            if n>=24:continue
            w=WM(root,'pt' if t==0 else 'mw',kind)
            with path.open('a',newline='') as f:
                writer=csv.writer(f)
                if n==0:writer.writerow(['seed','sha_actions','encode_sec','roll_sec','rss_mb']+['cost'+str(i) for i in range(6)])
                for j in range(n,24):
                    seed=int(seeds[j])
                    ref=pushsim.goal_frame() if t==0 else mwsim.goal_frame(seed,TASKS[t])
                    act=acts[j,:6]
                    if t==0:act=relative_actions(prop[j],act)/100
                    act=np.pad(act,((0,0),(0,(-act.shape[1])%5),(0,0)))
                    tic=time.perf_counter()
                    g=w.encode(ref)
                    im=w.encode(rgb[j])
                    toc=time.perf_counter()
                    scores=w.score(im,prop[j],act,g).numpy()
                    end=time.perf_counter()
                    assert np.isfinite(scores).all()
                    writer.writerow([seed,hashlib.sha256(act.tobytes()).hexdigest(),toc-tic,end-toc,psutil.Process().memory_info().rss/1e6,*scores])
                    f.flush()
                    print(t,kind,j,round(end-tic,3),flush=True)
            del w
        mwsim.close()
if __name__=='__main__':
    dst=Path(sys.argv[2]);dst.mkdir(exist_ok=True,parents=True)
    run(Path(sys.argv[1]),dst)
