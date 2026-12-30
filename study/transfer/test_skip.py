from itertools import product
from skipcheck import paired_query,assess,upper
from scipy.stats import binom
import numpy as np
for y in product((0,1),repeat=3):
    for w in [0,1,2]:
        seen=[]
        def run(j):
            assert j not in seen
            seen.append(j);return y[j]
        truth=max(y[0],y[1])-y[w]
        for s in [False,True]:
            seen.clear()
            val,h=paired_query(0,1,w,run,signed=s)
            assert val==(truth if s else max(0,truth))
            assert h==len(seen)<=3
assert upper(512,0)>0
assert assess([0]*512)['decision']=='exclude_at_delta'
assert assess([0]*10)['decision']=='unresolved'
for bad in [(0,0,None),(5,-1,2),(5,3,3),(100,120,None)]:
    try:upper(*bad)
    except ValueError:continue
    raise AssertionError(bad)
for n in [5,20,100,512]:
    up=np.array([upper(n,x) for x in range(n+1)])
    for p in np.linspace(0,1,201):
        assert binom.pmf(np.arange(n+1),n,p)[up<p].sum()<=.05000000001
print('PASS all binary triples, identity cases, callback counts and grid coverage checks')
