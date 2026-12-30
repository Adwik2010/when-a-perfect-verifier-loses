"""Recompute all tables and calibration choices from the saved scores in a temporary folder."""
from pathlib import Path
import hashlib,sys,os,shutil,tempfile,csv
from math import isclose
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'transfer'))
from audit import freeze,report,load,read,np
from compare import simple,continuation
from extras import summarize,released,stress
src=root/'results'
def check():
    sw=root/'transfer'
    for path in sw.glob('lock*.txt'):
        for line in path.read_text().splitlines():
            h,name=line.split()
            assert hashlib.sha256((sw/name).read_bytes()).hexdigest().upper()==h,(path,name)
    print('verified source locks',flush=True)
    if not (src/'data/0_cal_39801.npz').exists():
        raise RuntimeError('Full scored evidence bundle required. Compact review snapshots exclude prediction arrays.')
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        for d in ['data','timing','stress','native','continuation','feedback']:
            shutil.copytree(src/d,work/d)
        freeze(work)
        assert (src/'frozen/choices.csv').read_bytes()==(work/'frozen/choices.csv').read_bytes()
        orig=load(src/'frozen/assignments.npz');new=load(work/'frozen/assignments.npz')
        assert orig.keys()==new.keys()
        for k in orig:np.testing.assert_allclose(orig[k],new[k],rtol=1e-7,atol=1e-8)
        for func in [report,summarize,simple,continuation,stress,released]:func(work)
        total=0
        for p in sorted((src/'tables').glob('*.csv')):
            a,b=read(p),read(work/'tables'/p.name)
            assert len(a)==len(b) and a[0].keys()==b[0].keys()
            for i,(x,y) in enumerate(zip(a,b)):
                for k in x:
                    if x[k]!=y[k]:
                        assert isclose(float(x[k]),float(y[k]),rel_tol=1e-6,abs_tol=1e-8),(p.name,i,k,x[k],y[k])
            print(p.name,len(a))
            total+=len(a)
        print('PASS',total,'table rows')
if __name__=='__main__':check()
