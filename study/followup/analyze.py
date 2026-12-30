"""Compare complete first-choice outcomes under executable continuations."""
from pathlib import Path
import sys,csv,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'transfer'))
from audit import bounds,read,write,np,student
from check_continuation import compare
def inputs(files,family=None):
    r=[x for p in files for x in read(p) if family is None or x['family']==family]
    r.sort(key=lambda a:int(a['seed']))
    return {k:np.array([int(x[k]) for x in r]) for k in r[0] if k!='family'}
def test(x,name,family):
    lo,hi=bounds(x,family)
    return dict(contrast=name,plus=sum(x>0),minus=sum(x<0),gap=x.mean(),lo=lo,hi=hi)
def choice(d,z,k):
    a=d[k]
    assert np.all((a==d['p'])|(a==d['q']))
    return np.where(a==d['p'],d['p'+z],d['q'+z])
def rates(d,t,group,z,mask):
    p,q,w,k=[d[x][mask] for x in ['p'+z,'q'+z,'w'+z,'wK']]
    o=np.maximum(p,q)
    names=['own','sibling','other']
    C=[choice(d,z,key)[mask] for key in names]
    return dict(task=t,group=group,condition=z,n=len(w),p=p.sum(),q=q.sum(),w=w.sum(),ideal=o.sum(),
        own=C[0].sum(),sibling=C[1].sum(),other=C[2].sum(),rescues=sum(o>w),
        overlap=sum((o>w)&(k==1)),lost=sum(o<w),early=d['wH'][mask].sum(),
        kept=sum(d['wid'+z][mask]==24),possible=sum(d['attainable'][mask]) if 'attainable' in d else '')
def contrasts(t,group,d,phase):
    k=d['wK'];w=d['wF'];r=d['wR']
    of=np.maximum(d['pF'],d['qF']);orr=np.maximum(d['pR'],d['qR'])
    arr=[(of-w,'OF-WF'),(of-k,'OF-WK'),(r-w,'WR-WF')]
    if phase:arr.append((k-w,'WK-WF'))
    else:arr.extend([(orr-r,'OR-WR'),(orr-k,'OR-WK')])
    return [dict(task=t,group=group,n=len(k),**test(a,key,16 if phase else 20)) for a,key in arr]
def retention(src,out):
    rows=[];tests=[];sensitivity=[];cases=[]
    for t in range(1,5):
        d=inputs(list((src/'raw').glob(f'{t}_*.csv')))
        n=4096 if t==4 else 2048
        assert np.array_equal(d['seed'],1300000+10000*t+np.arange(n))
        assert np.all(d['attainable']>=d['wF'])
        for z in 'KFRLZ':
            rows.append(rates(d,t,'mix',z,slice(None)))
            for f in range(39801,39809):
                sensitivity.append(rates(d,t,f,z,d['fit']==f))
        tests+=contrasts(t,'mix',d,False)
        check=compare(d['pF'],d['qF'],d['wF'],d['wK'],families=10)
        assert np.isclose(check['versus_keep']['hi'],tests[-4]['hi'])
        if t==4:cases=[dict(p=p,q=q,replace=r,keep=k) for p,q,r,k in zip(d['pF'],d['qF'],d['wF'],d['wK'])]
    for name,records in [('retention',rows),('retention_tests',tests),('retention_fits',sensitivity),('example',cases)]:
        write(out/(name+'.csv'),records)
def phase(src,out):
    rows=[];tests=[];waves=[]
    for t in [2,4]:
        contrast=[]
        for group in ['C','I']:
            d=inputs(list((src/'phase').glob(f'phase{t}_*.csv')),group)
            assert np.array_equal(d['seed'],1500000+10000*t+np.arange(1024))
            for z in 'KFRS':
                rows.append(rates(d,t,group,z,slice(None)))
            tests+=contrasts(t,group,d,True)
            contrast.append(d['wK']-d['wF'])
        x=contrast[0]-contrast[1]
        rad=student.ppf(1-.05/4,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        waves.append(dict(task=t,mean=x.mean(),lo=x.mean()-rad,hi=x.mean()+rad))
    for name,records in [('phase',rows),('phase_tests',tests),('interaction',waves)]:write(out/(name+'.csv'),records)
if __name__=='__main__':
    src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    for name in sys.argv[3:]:{'retention':retention,'phase':phase}[name](src,out)
