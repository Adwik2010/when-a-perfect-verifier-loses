"""Usage: python -B refit.py SOFTWARE BANKS RESULTS. Read-only, one CPU thread."""
import csv, os, sys, hashlib
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
software,banks,results=map(Path,sys.argv[1:4])
sys.path.insert(0,str(software))
import net
import numpy as np
from scipy.stats import binomtest

def rows(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def check(row,**metrics):
    for key,want in metrics.items():
        if isinstance(want,str):
            assert row[key]==want, (row,key,want)
        else:
            np.testing.assert_allclose(float(row[key]),want,rtol=0,atol=2e-10,err_msg=key)

def choose(p,v,k):
    picks=[]
    for i,a in enumerate(p):
        top,runner=sorted(range(16),key=lambda j:-a[j])[:2]
        z={'p':top, 'q':runner, 'w':a[:k].argmax(), 'w18':a[:18].argmax()}
        for j,s in enumerate(v[:,i]):
            for prefix,score in [('v',s),('b',s+a)]:
                z[prefix+str(j)]=max((top,runner),key=score.__getitem__)
        picks.append(z)
    return {m:np.array([x[m] for x in picks]) for m in picks[0]}

def cp(d,family):
    pos,neg=int((d>0).sum()),int((d<0).sum())
    ci=lambda c:binomtest(c,len(d)).proportion_ci(.0+1-.05/(2*family),method='exact')
    a,b=ci(pos),ci(neg)
    return pos,neg,a.low-b.high,a.high-b.low

def corr(a,b):
    if min(a.std(),b.std())==0:return 0.
    return np.corrcoef(a.ravel(),b.ravel())[0,1]

def calibrate(d,p,v,k,t):
    idx=choose(p,v,k)
    z=d['success'].astype(float)
    y=.75*d['success']+.25*d['quality']
    for n in (64,128,256,512):
        r=next(r for r in frozen if (int(r['task']),int(r['n']))==(t,n))
        a=np.arange(n)
        S={m:z[a,j[:n]] for m,j in idx.items()}
        base=S['p']
        mx=np.maximum(base,S['q'])
        gap=mx-S['w']
        pos,neg,lo,hi=cp(gap,5)
        menu='w p v0 v1 v2 v3 b0 b1 b2 b3'.split()
        win=lambda names:max(names,key=lambda m:S[m].sum())
        direct=win(menu)
        if not t: pt[n]=win(menu[2:])
        err=lambda a:(a[:n,:2]-y[:n,:2]).flatten()
        accuracy='v'+str(np.argmin([np.mean(err(b)**2) for b in v]))
        correlation='v'+str(np.argmin([corr(err(p),err(b)) for b in v]))
        def queries(names):
            return [(i,j) for i in a for j in {idx[m][i] for m in names}]
        calls=queries(['p','q','w'])
        steps=d['lengths']
        check(r,k=k,positive=pos,negative=neg,lower=lo,upper=hi,skip=str(hi<.05),
              rescue=(mx-base).mean(),wider=(S['w']-base).mean(),gap=gap.mean(),
              labels=len(calls),controls=sum(int(steps[i,j]) for i,j in calls),
              cheap_labels=len(queries(['p','w']))+n-base.sum(),
              ordinary_labels=2*n,ordinary_controls=steps[:n,:2].sum(),changes=len(calls)-2*n,
              direct=direct,gate='w' if hi<.05 else direct,
              cautious=direct if (S[direct]-S['w']).mean()>=.05 else 'w',
              cheap=win(['w','p','v0','b0']),accuracy=accuracy,correlation=correlation,
              bestv=win(menu[2:]),fixedPT=pt[n],
              **{'n_'+m:S[m].sum() for m in menu})
        if n==512:
            print(t,'cal gate/direct',r['gate'],direct,'signs',pos,neg,'full',len(calls),
                  'shortcut oracle',r['cheap_labels'],'cheap-direct distinct menu',len(queries(['w','p','v0','b0'])),flush=True)

def test(d,p,v,k,t):
    ix=choose(p,v,k)
    a=np.arange(len(p))
    S={m:d['success'][a,j].astype(float) for m,j in ix.items()}
    logs=rows(results/'timing'/f'timing{t}.csv')
    timed={}
    change=0
    for m in ix:
        if m=='q': continue
        logs_m=[r for r in logs if r['policy']==m]
        np.testing.assert_array_equal(d['seed'],[int(r['seed']) for r in logs_m])
        j=np.array([int(r['choice']) for r in logs_m])
        change+=int((j!=ix[m]).sum())
        tm=np.array([float(r['total_ms']) for r in logs_m])
        timed[m]=d['success'][a,j].astype(float)*(tm<=25)
    for row in rows(results/'tables'/'decisions.csv'):
        if int(row['task'])!=t:continue
        fr=next(q for q in frozen if q['task']==str(t) and q['n']==row['n'])
        pick=fr.get(row['rule'],row['rule'])
        check(row,pick=pick,on_time=timed[pick].sum(),untimed=S[pick].sum())
        if row['rule']=='gate' and row['n']=='512':
            for ctrl in ['w','direct']:
                m=fr.get(ctrl,ctrl)
                diff=timed[pick]-timed[m]
                vals=cp(diff,4) if pick!=m else (0,0,0,0)
                check(row,**{ctrl+'_'+key:x for key,x in zip(['delta','plus','minus','lo','hi'],[diff.mean(),*vals])})
    print(t,'test W,P,Q,V0,V2',*[int(S[m].sum()) for m in ('w','p','q','v0','v2')],'online index discrepancies',change,flush=True)

if __name__=='__main__':
    assert __debug__
    locked=set()
    for path in software.glob('lock_*.txt'):
        for line in path.read_text().splitlines():
            sha,name=line.split()
            assert hashlib.sha256((software/name).read_bytes()).hexdigest()==sha.lower(),name
            locked.add(name)
    print('Verified',len(locked),'locked files',sorted(locked),flush=True)
    frozen=rows(results/'frozen'/'choices.csv')
    pt={}
    for t in range(5):
        pilot=rows(results/'timing'/f'pilot{t}.csv')
        k=max(w for w in (16,18,20,24) if np.quantile([float(x['total_ms']) for x in pilot if x['policy']=='w'+str(w)],.95)<=25)
        manifest=rows(results/'data'/f'source{t}.csv')
        for s,offset,n,b in [('train',0,512,8),('cal',1000,512,24),('test',2000,768,24)]:
            d=net.load(banks/f'{t}_{s}.npz')
            np.testing.assert_array_equal(d['seed'],900000+t*10000+offset+np.arange(n))
            assert d['success'].shape==(n,b)
            rec={a['key']:a for a in manifest if a['split']==s}
            assert set(rec)==set(d)
            for key,x in d.items():
                assert np.isfinite(x).all()
                check(rec[key],shape=str(x.shape),dtype=str(x.dtype),sha256=hashlib.sha256(x.tobytes()).hexdigest())
            if s=='train':
                model=net.learn(d,39801)
                continue
            label=net.load(results/'data'/f'{t}_{s}.npz')
            for key,x in label.items(): np.testing.assert_array_equal(d[key],x)
            masked={m:d[m] for m in ('prop','rgb','actions')}
            obs=masked['obs']=d['obs'].copy()
            obs[:,:-3 if t else -4]=np.nan
            p,v=net.predict(model,masked)
            saved=net.load(results/'data'/f'{t}_{s}_39801.npz')
            for key,x in [('p',p),('v',v)]:
                assert np.isfinite(x).all()
                np.testing.assert_array_equal(x,saved[key])
            print(t,s,'exact scores',p.size+v.size,'raw digest and labels OK',flush=True)
            (calibrate if s=='cal' else test)(d,p[0],v,k,t)
    print('PASS')
