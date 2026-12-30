"""Recompute the paired-outcome follow-ups without simulator or neural inference."""
from analyze import *
from cross import main as isolate
import tempfile
here=Path(__file__).resolve().parent
for path in here.glob('lock*.txt'):
    for line in path.read_text().splitlines():
        digest,name=line.split()
        assert hashlib.sha256((here/name).read_bytes()).hexdigest().upper()==digest,(path,name)
with tempfile.TemporaryDirectory() as p:
    dest=Path(p)
    for f in [retention,phase,isolate]:f(here,dest)
    count=0
    for src in (here/'tables').glob('*.csv'):
        a,b=read(src),read(dest/src.name)
        assert len(a)==len(b)
        for u,v in zip(a,b):
            assert u.keys()==v.keys()
            for k in u:
                if u[k]!=v[k]:assert abs(float(u[k])-float(v[k]))<1e-8,(src,k,u[k],v[k])
        count+=len(a)
        print(src.name,len(a))
    print('PASS',count,'rows including example cases')
