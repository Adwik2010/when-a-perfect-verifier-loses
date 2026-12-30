"""Independent calculations from original banks and archived scores. Does not import study code."""
import numpy as np
import sys,csv,hashlib
from pathlib import Path
from scipy.optimize import brentq
from scipy.stats import binom
R=Path(sys.argv[1])/'results'
B=Path(sys.argv[2])
def rows(name):
    with (R/name).open() as f: return list(csv.DictReader(f))
def upper(k,n,a):
    if k==n: return 1.
    return brentq(lambda p:binom.cdf(k,n,p)-a,0,1)
def lower(k,n,a): return 1-upper(n-k,n,a)
def limits(d,family):
    a=.05/(4*family)
    n=len(d)
    g=sum(d>0)
    l=sum(d<0)
    return lower(g,n,a)-upper(l,n,a),upper(g,n,a)-lower(l,n,a)
def verify(row,**values):
    assert set(row)==set(values),set(row)^set(values)
    for k,x in values.items():
        if isinstance(x,str): assert row[k]==x,(k,row[k],x)
        else: np.testing.assert_allclose(x,float(row[k]),rtol=1e-7,atol=1e-10,err_msg=k)
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def push_actions(prop,a):
    # Ten nominal steps represented by the homogeneous transition operator.
    A=np.array([[.99,.008,.01],[-1.,.8,1.],[0.,0.,1.]])
    A2=A@A
    A4=A2@A2
    step=A2@(A4@A4)
    targets=((a+1)*256).astype('d')
    u=np.zeros_like(targets)
    x,v=prop[:2],prop[2:]
    for j,target in enumerate(targets.swapaxes(0,1)):
        u[:,j]=(target-x)/100.
        x,v=[b*x+c*v+d*target for b,c,d in step[:2]]
    return u
for t in [0,3,4]:
    table=rows('tables/released.csv')
    with np.load(B/f'{t}_test.npz',allow_pickle=False) as z:
        bank={k:z[k] for k in z.files}
    digests={r['key']:r['sha256'] for r in rows(f'data/source{t}.csv') if r['split']=='test'}
    assert digests=={k:sha(v) for k,v in bank.items()}
    with np.load(R/f'data/{t}_test.npz',allow_pickle=False) as z:
        for k in z.files:np.testing.assert_array_equal(bank[k],z[k])
    traces={k:rows(f'native/{t}_{k}.csv') for k in ['dino','jepa']}
    assert [len(d) for d in traces.values()]==[24,24]
    for j in range(24):
        u=bank['actions'][j,:6]
        if t==0:u=push_actions(bank['prop'][j],u)
        u=np.pad(u,[(0,0),(0,2 if t else 3),(0,0)])
        for trace in traces.values():
            assert int(trace[j]['seed'])==bank['seed'][j]
            assert sha(u)==trace[j]['sha_actions'],(t,j)
    for model,other in [('jepa','dino'),('dino','jepa')]:
        vals=[]
        for i,(x,y) in enumerate(zip(traces[model],traces[other])):
            score=lambda j: float(x['cost'+str(j)])
            p,q=sorted(range(4),key=score)[:2]
            w=min(range(6),key=score)
            c=min([p,q],key=lambda j:float(y['cost'+str(j)]))
            P,Q,W,C=map(int,bank['success'][i,[p,q,w,c]])
            vals.append([P,W,C,max(P,Q),c!=p,C>P,C<P,*bank['quality'][i,[p,w,c]],float(x['encode_sec'])+float(x['roll_sec']),float(x['rss_mb'])])
        z=np.asarray(vals)
        sums=z[:,:7].sum(0).astype(int)
        lo,hi=limits(z[:,2]-z[:,1],1)
        expect=next(r for r in table if r['planner']==model and int(r['task'])==t)
        verify(expect,task=t,planner=model,n=24,**dict(zip(['p','w','c','oracle','changes','gains','losses'],sums)),random=bank['success'][:24,:6].mean(),lo=lo,hi=hi,q_p=z[:,7].mean(),q_w=z[:,8].mean(),q_c=z[:,9].mean(),med=np.quantile(z[:,10],.5),p95=np.quantile(z[:,10],.95),rss=z[:,11].max())
        print('released',t,model,'p,w,c,ideal,switch,gain,loss',sums.tolist(), 'interval pp',round(lo*100,4),round(hi*100,4))
print('PASS released, 27 test-array digests, 144 action hashes and all 6 rows')
screen_limits=[]
diffs=[]
for t in range(1,5):
    with np.load(R/f'stress/raw{t}.npz',allow_pickle=False) as f:z={k:f[k] for k in f.files}
    np.testing.assert_array_equal(z['seed'],np.arange(2304)+1100000+10000*t)
    np.testing.assert_array_equal(z['bias'],[np.random.default_rng([int(seed),7342]).normal(size=3) for seed in z['seed']])
    assert np.isfinite(z['p']).all() and np.isfinite(z['v']).all()
    assert z['success'].shape==(2304,2,3)
    assert np.isin(z['success'][:1280],[0,1]).all() and np.all(z['success'][1280:,:,:2]==-1)
    assert np.isin(z['success'][:,:,2],[0,1]).all()
    menu=['w','p','v0','v1','v2','v3','b0','b1','b2','b3']
    policies=[]
    for i,(s,v) in enumerate(zip(z['p'],z['v'])):
        p,q=sorted(range(16),key=lambda j:-s[j])[:2]
        w=max(range(24),key=s.__getitem__)
        assert (p,q,w)==tuple(z['ids'][i])
        if i>=1280: continue
        if p==w: assert np.all(z['success'][i,:,0]==z['success'][i,:,2])
        policies.append([2,0]+[int(a[q]>a[p]) for a in [*v,*(v+s)]])
    for h,scale in enumerate([.12,.35]):
        hits=z['success'][:,h,:].astype(int)
        y=np.array([a[b] for a,b in zip(hits,policies)])
        best=int(y[:512].sum(0).argmax())
        w=y[512:,0]
        d=y[512:,best]
        gap=hits[:1280,:2].max(1)-hits[:1280,2]
        pos=sum(gap[:512]==1)
        neg=sum(gap[:512]==-1)
        f1=sum(hits[:512,2]==0)
        f2=f1+sum(hits[1280:,2]==0)
        a=.05/32
        limits4=[upper(f1,512,a),upper(f2,1536,a),upper(pos,512,a),upper(pos,512,a/2)-lower(neg,512,a/2)]
        screen_limits+=limits4
        lo,hi=limits(gap[512:],8)
        nres=nsig=nfull=nunion=0
        for i,(p,q,wid) in enumerate(z['ids'][:512]):
            P,Q,W=hits[i]
            nres+=len(set([wid]+([] if W else [p]+([] if P else [q]))))
            nsig+=len(set([wid,p]+([] if P else [q])))
            nfull+=len(set([wid,p,q]))
            nunion+=len(set(z['ids'][i,policies[i]]))
        expect=next(r for r in rows('tables/stress.csv') if int(r['task'])==t and float(r['scale'])==scale)
        verify(expect,task=t,scale=scale,w_fail=f1,fail_long=f2,pos=pos,neg=neg,**dict(zip(['w_hi','long_hi','rescue_hi','signed_hi'],limits4)),rescue_labels=nres,signed_labels=nsig,full_labels=nfull,deployed_labels=nfull,best=menu[best],w=w.mean(),direct=d.mean(),test_gap=gap[512:].mean(),lo=lo,hi=hi)
        diffs.append(int((d-w).sum()))
        print('stress',t,scale,'upper limits pp',np.round(np.array(limits4)*100,3).tolist(),'test gap count',sum(gap[512:]),'direct',menu[best],'minus W count',diffs[-1],'full vs menu union',nfull,nunion)
assert min(screen_limits)>.05 and sum(v>0 for v in diffs)==1
print('PASS stress, 9216 seeds and bias vectors, all 8 rows, minimum upper limit pp',min(screen_limits)*100)
ct=rows('continuation/4.csv')
assert [int(r['seed']) for r in ct]==list(range(1240000,1242560))
direct=next(r['direct'] for r in rows('frozen/choices.csv') if r['task']=='4' and r['n']=='512')
assert direct=='v1'
assert all(r[direct] in (r['p'],r['q']) for r in ct)
assert all(r[k+'H']=='0' for r in ct for k in 'pqw')
for index,phase in enumerate('ABC'):
    w,p,q=np.array([[int(r[k+phase]) for r in ct] for k in 'wpq'])
    d=np.array([int(r[('p' if r[direct]==r['p'] else 'q')+phase]) for r in ct])
    ideal=np.maximum(p,q)
    assert (w.sum(), ideal.sum(), d.sum())==[(2557,2560,2557),(2374,2525,2386),(2382,2527,2394)][index]
    print('continuation',phase,'W ideal direct',w.sum(),ideal.sum(),d.sum(),'gap limits pp',np.round(np.array(limits(ideal-w,4))*100,4))
changes=np.array([int(r['wA'])-int(r['wB']) for r in ct])
assert sum(changes>0)==185 and sum(changes<0)==2
print('PASS Button Press keep vs replan at 28 controls',changes.sum(),'net gain, interval pp',np.round(np.array(limits(changes,4))*100,4))
