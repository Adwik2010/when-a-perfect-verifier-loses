"""Run offline from kit, with an output directory outside the source tree."""
from pathlib import Path
import sys
from sample import sample,TASKS
def base(i):
    return 900000+10000*i
if __name__=='__main__':
    root=Path(sys.argv[1]);workers=int(sys.argv[2])
    for i in map(int,sys.argv[3:]):
        for name,start,n,k in [('train',0,512,8),('cal',1000,512,24),('test',2000,768,24)]:
            p=root/f'{i}_{name}.npz'
            if not p.exists():
                sample(p,TASKS[i],base(i)+start,n,k,workers)
            else:
                raise FileExistsError(str(p))
