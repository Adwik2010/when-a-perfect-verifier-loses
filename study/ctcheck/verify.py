"""Use binomial tail root inversion on the observed signed differences."""
import csv,sys
from collections import Counter
from pathlib import Path
from scipy.stats import binom
from scipy.optimize import brentq
src,frozen=map(Path,sys.argv[1:])
pick,=[r["direct"] for r in csv.DictReader(frozen.open()) if r["task"]=="4" and r["n"]=="512"]
rows=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(src.open())]
n=len(rows)
assert [r["seed"] for r in rows]==list(range(1240000,1242560))
for r in rows:
    assert 0<=r['p']<16 and 0<=r['q']<16 and r['p']!=r['q']
    assert r['w24']==r['w']
    assert r['w18']==r['p'] or r['w18'] in (16,17)
    assert r['w']==r['w18'] or 18<=r['w']<24
    assert all(r[k+str(j)] in (r['p'],r['q']) for j in range(4) for k in "vb")
    for k in 'pqw':
        h,a,b,c=[r[k+s] for s in "HABC"]
        assert 0<=h<=a<=1 and 0<=h<=b<=c<=1
        if r[k]==r['w']:
            assert all(r[k+s]==r["w"+s] for s in 'HABC')
print("rows",n,"direct",pick,"W versus P",sum(r['w']!=r['p'] for r in rows))
print("W HABC",Counter(tuple(r['w'+s] for s in 'HABC') for r in rows))
def interval(a,b):
    gain=sum(x>y for x,y in zip(a,b))
    loss=sum(x<y for x,y in zip(a,b))
    alpha=.05/16
    def lo(k):
        return 0 if k==0 else brentq(lambda p:binom.sf(k-1,n,p)-alpha,0,1,xtol=1e-15)
    def hi(k):
        return 1 if k==n else brentq(lambda p:binom.cdf(k,n,p)-alpha,0,1,xtol=1e-15)
    return dict(gain=gain,loss=loss,diff=(gain-loss)/n,lower=lo(gain)-hi(loss),upper=hi(gain)-lo(loss))
o,w={},{}
for s in 'HABC':
    p,q,w[s]=[[r[k+s] for r in rows] for k in 'pqw']
    o[s]=list(map(max,p,q))
    d=[r[next(k for k in 'pqw' if r[k]==r[pick])+s] for r in rows]
    print(s,"P Q W O direct",*[sum(z) for z in [p,q,w[s],o[s],d]])
    if s!='H':
        print('O-W',interval(o[s],w[s]))
print('WA-WB',interval(w['A'],w['B']))
for t in 'BC':
    move=sum(o[t])-sum(o['A'])
    shift=sum(w[t])-sum(w['A'])
    print('A to',t,'oracle, W, gap moves in counts',move,shift,move-shift,'pp',move*100/n,shift*100/n,(move-shift)*100/n)
print('distinct initial plans',sum(len({r[k] for k in 'pqw'}) for r in rows))
