"""Budgeted shortlist audits for paired binary outcomes and matched role rotations."""
import sys,os,csv,json,hashlib
from pathlib import Path
from net import load
import numpy as np
from scipy.stats import beta,t as student
from assignment import contrast
from latency import width,DEADLINE
K=['v'+str(i) for i in range(4)]+['b'+str(i) for i in range(4)]
MENU=['w','p']+K
FITS=range(39801,39809)
def write(path,rows):
    with path.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
def read(path):
    with path.open(encoding='utf8') as f:return list(csv.DictReader(f))
def bounds(d,family=1,alpha=.05):
    """Lower, upper simultaneous limits for differences in binary success."""
    d=np.asarray(d)
    if d.ndim!=1 or not np.isin(d,[-1,0,1]).all() or len(d)==0:raise ValueError('paired signs required')
    n=len(d);a=alpha/(4*family)
    pos,neg=np.sum(d>0),np.sum(d<0)
    def lo(i):return beta.ppf(a,i,n-i+1) if i>0 else 0.
    def hi(i):return beta.ppf(1-a,i+1,n-i) if i<n else 1.
    return lo(pos)-hi(neg),hi(pos)-lo(neg)
def screen(p,q,w,delta=.05,family=5):
    p,q,w=[np.asarray(x,dtype=float) for x in (p,q,w)]
    if p.shape!=w.shape or q.shape!=w.shape or not np.isin([p,q,w],[0,1]).all():
        raise ValueError('paired binary outcomes required')
    z=np.maximum(p,q)-w
    lo,hi=bounds(z,family)
    return dict(positive=int(sum(z>0)),negative=int(sum(z<0)),rescue=float((np.maximum(p,q)-p).mean()),
                wider=float((w-p).mean()),gap=float(z.mean()),lower=float(lo),upper=float(hi),skip=bool(hi<delta))
def choices(p,v,k):
    """One planner, four verifiers. Scores have shape N x A and V x N x A."""
    a=np.argsort(-p[:,:16],axis=1,kind='stable')[:,:2]
    r=np.arange(len(p))
    out={'p':a[:,0],'q':a[:,1],'w':p[:,:k].argmax(1),'w18':p[:,:18].argmax(1)}
    diff=p[r,a[:,1]]-p[r,a[:,0]]
    for i,z in enumerate(v):
        vd=z[r,a[:,1]]-z[r,a[:,0]]
        for x,d in [('v',vd),('b',vd+diff)]:out[x+str(i)]=np.where(d>0,a[:,1],a[:,0])
    return out
def take(x,j):
    return x[np.arange(len(j)),j].astype(float)
def corr(x,y):
    a=x.ravel()-x.mean();b=y.ravel()-y.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den else 0.
def moments(p,v,y):
    def errors(a):return (a[:,:,1]-a[:,:,0])*(y[:,1]-y[:,0])<0
    def cen(a):return a-a.mean(-1,keepdims=True)
    f,g=p-y,v-y
    out=np.empty((3,4,4))
    for i in range(4):
        for j in range(4):
            out[:,i,j]=[corr(f[i],g[j]),corr(cen(f[i]),cen(g[j])),np.mean(errors(p)[i]&errors(v)[j])]
    return out
def targets():
    return dict(exact=np.eye(4),image=np.equal.outer(np.arange(4)//2,np.arange(4)//2).astype(float),cyclic=np.roll(np.eye(4),1,1))
def scores(root,t,part,fit):
    d=load(root/'data'/f'{t}_{part}.npz')
    y=.75*d['success']+.25*d['quality']
    s=load(root/'data'/f'{t}_{part}_{fit}.npz')
    return d,s['p'],s['v'],y
def choose(p,v,y,d,k,n):
    index=choices(p,v,k)
    def outcome(name):return take(d['success'],index[name][:n])
    P,Q,W=[outcome(x) for x in ['p','q','w']]
    result=screen(P,Q,W)
    C={x:outcome(x).sum() for x in MENU}
    score=lambda menu:max(menu,key=C.get)
    direct=score(MENU)
    def ordinary(j,mode):
        a=(p-y)[:n,:2];b=(v[j]-y)[:n,:2]
        return np.mean(b*b) if mode=='accuracy' else corr(a,b)
    ordinary_winners={m:'v'+str(min(range(4),key=lambda j:ordinary(j,m))) for m in ['accuracy','correlation']}
    picks=dict(gate='w' if result['skip'] else direct,direct=direct,
               cautious=direct if C[direct]-C['w']>=.05*n else 'w',
               cheap=score(['w','p','v0','b0']),**ordinary_winners)
    steps=d['lengths']
    extra=(index['p'][:n]!=index['w'][:n])
    def count(x):return take(steps,index[x][:n])
    result.update(labels=int(2*n+extra.sum()),controls=int((count('p')+count('q')+extra*count('w')).sum()),
                  cheap_labels=int(n+extra.sum()+sum(P==0)),
                  ordinary_labels=n*2,ordinary_controls=int(steps[:n,:2].sum()),
                  changes=int(extra.sum()),bestv=score(K),**picks)
    for key,value in C.items():result['n_'+key]=int(value)
    return result
def freeze(root):
    directory=root/'frozen';directory.mkdir(exist_ok=False)
    rows=[];lp={}
    for t in range(5):
        k=width(root/'timing'/f'pilot{t}.csv')
        for f in FITS:
            d,p,v,y=scores(root,t,'cal',f)
            if f==39801:
                for n in [64,128,256,512]:
                    r=choose(p[0],v,y,d,k,n)
                    r['fixedPT']=r['bestv'] if t==0 else next(a['bestv'] for a in rows if a['task']==0 and a['n']==n)
                    rows.append(dict(task=t,n=n,k=k,**r))
            mom=moments(p,v,y)
            for name,target in targets().items():
                h,l,_=contrast(target,*mom)
                lp[f'{t}_{f}_{name}']=np.stack([h,l])
    write(directory/'choices.csv',rows)
    np.savez(directory/'assignments.npz',**lp)
    print('choices and assignments frozen',flush=True)
def timing(root,t,d,idx):
    logs=read(root/'timing'/f'timing{t}.csv')
    stats=[];test={};ms={}
    for name in MENU+['w18']:
        selected=[r for r in logs if r['policy']==name]
        assert np.array_equal(d['seed'],[int(z['seed']) for z in selected])
        ch=np.array([int(z['choice']) for z in selected])
        tm=np.array([float(z['total_ms']) for z in selected])
        late=tm>DEADLINE
        actual=take(d['success'],ch)
        test[name]=actual*(~late)
        ms[name]=tm
        stats.append(dict(task=t,policy=name,n=len(ch),med=np.median(tm),p95=np.percentile(tm,95),
                          late=late.sum(),rss=max(float(r['rss_mb']) for r in selected),
                          model=np.median([float(r['net_ms']) for r in selected]),
                          different=(ch!=idx[name]).sum(),timed=test[name].sum(),all=actual.sum()))
    return stats,test,ms
def rotate(t,f,d,p,v,y,k,lp):
    mom=moments(p,v,y);z=d['success']
    pay=np.zeros((4,4,len(y)))
    pairs=[]
    for i in range(4):
        ix=choices(p[i],v,k)
        default=take(z,ix['p'])
        for j in range(4):
            a=ix['v'+str(j)]
            s=pay[i,j]=take(z,a)
            pairs.append(dict(task=t,fit=f,i=i,j=j,mse=np.mean((v[j]-y)**2),planner_mse=np.mean((p[i]-y)**2),
                 pooled=mom[0,i,j],local=mom[1,i,j],joint=mom[2,i,j],base=default.mean(),
                 changed=np.mean(ix['p']!=a),rescues=np.sum(s>default),harms=np.sum(s<default),rate=s.mean()))
    widths=[]
    for name,target in targets().items():
        h,l=lp[f'{t}_{f}_{name}']
        diff=h-l
        a,b,_=contrast(target,*mom)
        drift=(diff*mom).sum((1,2))
        widths.append(dict(task=t,fit=f,target=name,width=(target*diff).sum(),post_width=(target*(a-b)).sum(),
                           mean_gap=(diff*pay.mean(2)).sum(),pool=drift[0],local=drift[1],joint=drift[2]))
    i=np.arange(4)
    own=pay[i,i].mean(0);sibling=pay[i,i^1].mean(0)
    other=pay[i//2!=i[:,None]//2].mean(0)
    return np.stack([own,sibling,other]),pairs,widths
def report(root):
    dst=root/'tables';dst.mkdir(exist_ok=False)
    sel=read(root/'frozen/choices.csv')
    lp=load(root/'frozen/assignments.npz')
    costs=[];out=[];pairs=[];widths=[];rot=[];refits=[];baselines=[]
    for t in range(5):
        rr=[z for z in sel if int(z['task'])==t]
        k=int(rr[0]['k'])
        runs=[]
        for f in FITS:
            d,p,v,y=scores(root,t,'test',f)
            r,h,g=rotate(t,f,d,p,v,y,k,lp)
            runs.append(r);pairs+=h;widths+=g
            refits.append(dict(task=t,fit=f,own=r[0].mean(),sibling=r[1].mean(),other=r[2].mean()))
            if f!=39801:continue
            ix=choices(p[0],v,k)
            z=d['success']
            raw={name:take(z,i) for name,i in ix.items()}
            for name,a in ix.items():
                baselines.append(dict(task=t,policy=name,success=raw[name].sum(),quality=take(d['quality'],a).mean(),
                     switches=sum(a!=ix['p']),improve=sum(raw[name]>raw['p']),harm=sum(raw[name]<raw['p'])))
            baselines.append(dict(task=t,policy='random',success=z.mean(1).sum(),quality=d['quality'].mean(),
                                  switches='',improve='',harm=''))
            baselines.append(dict(task=t,policy='oracle',success=np.maximum(raw['p'],raw['q']).sum(),
                                  quality='',switches='',improve=sum(raw['q']>raw['p']),harm=0))
            logs,timed,ms=timing(root,t,d,ix);costs+=logs
            for a in rr:
                for name in ['gate','direct','cautious','cheap','accuracy','correlation','fixedPT',*MENU,'w18']:
                    pol=a.get(name,name)
                    s=timed[pol]
                    row=dict(task=t,n=a['n'],rule=name,pick=pol,on_time=s.sum(),untimed=raw[pol].sum(),
                             ms=np.median(ms[pol]),p95=np.percentile(ms[pol],95))
                    for ctrl in ['direct','w']:
                        q=a.get(ctrl,ctrl);dd=s-timed[q]
                        lo,hi=(0,0) if pol==q else bounds(dd,4)
                        for x,y0 in dict(delta=dd.mean(),plus=(dd>0).sum(),minus=(dd<0).sum(),lo=lo,hi=hi).items():
                            row[ctrl+'_'+x]=y0
                    out.append(row)
        o,b,c=np.mean(runs,axis=0)
        for label,a,z0,j in [('sibling-own',b,o,1),('other-sibling',c,b,2)]:
            delta=a-z0;rad=student.ppf(1-.05/20,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
            effect=np.array([(r[j]-r[j-1]).mean() for r in runs])
            rot.append(dict(task=t,contrast=label,left=a.mean(),right=z0.mean(),gap=delta.mean(),lo=delta.mean()-rad,
                            hi=delta.mean()+rad,min_fit=effect.min(),max_fit=effect.max(),positive=sum(effect>0)))
    for name,rows in [('timing',costs),('decisions',out),('pairs',pairs),('widths',widths),('rotation',rot),
                      ('refits',refits),('baseline',baselines)]:write(dst/f'{name}.csv',rows)
if __name__=='__main__':
    {'freeze':freeze,'report':report}[sys.argv[2]](Path(sys.argv[1]))
