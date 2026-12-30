"""Summaries from feedback, frozen policies, stress outcomes and released models."""
from audit import *
def summarize(root):
    dst=root/'tables'
    picks={int(z['task']):z for z in read(root/'frozen/choices.csv') if z['n']=='512'}
    fb=[];base=[];cost=[];sp=[]
    for t in range(5):
        data=[json.loads(x) for x in (root/'feedback'/f'{t}.jsonl').read_text().splitlines()]
        assert len(data)==256
        for key in ['gate','direct','accuracy','correlation',*MENU,'w18','q']:
            label=picks[t].get(key,key)
            fb.append(dict(task=t,policy=key,pick=label,oracle=sum(x['oracle'] for x in data),
                first=sum(x['first_only_success'][label] for x in data),both=sum(x['success'][label] for x in data),
                quality=np.mean([x['quality'][label] for x in data]),histories=sum(x['n_histories'] for x in data)))
        widths=[r for r in read(dst/'widths.csv') if int(r['task'])==t]
        for target in targets():
            w=[r for r in widths if r['target']==target]
            sp.append(dict(task=t,target=target,**{k:np.mean([float(r[k]) for r in w]) for k in ['width','post_width','mean_gap']},
                **{k:np.mean([abs(float(r[k])) for r in w]) for k in ['pool','local','joint']}))
        ft=read(root/'data'/f'fit{t}.csv')
        times=np.array([[float(a[k]) for k in ['one','two','three','four','rss_mb']] for a in ft])
        c=picks[t]
        wfail=512-int(c['n_w'])
        cost.append(dict(task=t,one=times[0,0],extra=times[0,3]-times[0,0],median_extra=np.median(times[:,3]-times[:,0]),
                    rss=times[:,4].max(),w_fail=wfail,w_only_hi=beta.ppf(1-.05/5,wfail+1,512-wfail),
                    pos=c['positive'],neg=c['negative'],hi=c['upper'],lo=c['lower'],gate=c['gate'],direct=c['direct'],
                    direct_cost=c['labels'],oracle_cost=c['cheap_labels']))
        r={x['policy']:x for x in read(dst/'baseline.csv') if int(x['task'])==t}
        for n in ['random','p','w18','w','v0','v1','v2','v3','b3','oracle']:
            base.append(r[n])
    for name,rows in [('feedback',fb),('specificity',sp),('cost',cost),('primary',base)]:
        write(dst/f'{name}.csv',rows)
def stress(root):
    dst=root/'tables'
    a=.05/32
    def hi(x,n,err=a):return beta.ppf(1-err,x+1,n-x) if x<n else 1.
    def lo(x,n,err=a/2):return beta.ppf(err,x,n-x+1) if x else 0.
    out=[]
    for t in range(1,5):
        d=load(root/'stress'/f'raw{t}.npz')
        j=choices(d['p'],d['v'].transpose(1,0,2),24)
        assert np.array_equal(d['ids'],np.stack([j[x] for x in ['p','q','w']],axis=1))
        for h,level in enumerate([.12,.35]):
            P,Q,W=d['success'][:,h].astype(float).T
            assert np.isin([P[:1280],Q[:1280],W[:1280]],[0,1]).all()
            ix=slice(512,1280)
            value={key:W if key=='w' else np.where(j[key]==j['p'],P,Q) for key in MENU}
            best=max(MENU,key=lambda k:value[k][:512].sum())
            gap=np.maximum(P,Q)-W
            p,q,w=P[:512],Q[:512],W[:512]
            first=gap[:512]
            npos,nneg=(first>0).sum(),(first<0).sum()
            f=int(512-w.sum());ff=int(f+1024-W[1280:].sum())
            u=hi(npos,512);v=hi(npos,512,a/2)-lo(nneg,512)
            extra=j['p'][:512]!=j['w'][:512]
            count=512+np.sum(extra&(w==0))+np.sum((w==0)&(p==0))
            exact=512+extra.sum()+(p==0).sum()
            full=1024+extra.sum()
            lower,upper=bounds(gap[ix],8)
            out.append(dict(task=t,scale=level,w_fail=f,fail_long=ff,pos=npos,neg=nneg,w_hi=hi(f,512),long_hi=hi(ff,1536),
                       rescue_hi=u,signed_hi=v,rescue_labels=count,signed_labels=exact,full_labels=full,
                       deployed_labels=count if u<.05 else full,best=best,w=W[ix].mean(),direct=value[best][ix].mean(),
                       test_gap=gap[ix].mean(),lo=lower,hi=upper))
    write(dst/'stress.csv',out)
def released(root):
    rows=[]
    for t in [0,3,4]:
        d=load(root/'data'/f'{t}_test.npz')
        scores={};hashes=[]
        for name in ['jepa','dino']:
            data=read(root/'native'/f'{t}_{name}.csv')
            assert len(data)==24 and np.array_equal(d['seed'][:24],[int(r['seed']) for r in data])
            hashes.append([r['sha_actions'] for r in data])
            scores[name]=np.array([[float(x['cost'+str(i)]) for i in range(6)] for x in data])
        assert hashes[0]==hashes[1]
        for name,other in [('jepa','dino'),('dino','jepa')]:
            data=read(root/'native'/f'{t}_{name}.csv')
            s=scores[name];v=scores[other];r=np.arange(24)
            a=np.argsort(s[:,:4],axis=1,kind='stable')
            p,q=a[:,0],a[:,1];w=s.argmin(1)
            c=np.where(v[r,q]<v[r,p],q,p)
            z=d['success'][:24];y=d['quality'][:24]
            P,Q,W,C=[take(z,j) for j in [p,q,w,c]]
            lo,hi=bounds(C-W)
            times=np.array([float(x['encode_sec'])+float(x['roll_sec']) for x in data])
            rows.append(dict(task=t,planner=name,n=24,p=P.sum(),w=W.sum(),c=C.sum(),oracle=np.maximum(P,Q).sum(),
                       random=z[:,:6].mean(),changes=sum(p!=c),gains=sum(C>P),losses=sum(C<P),lo=lo,hi=hi,
                       q_p=take(y,p).mean(),q_w=take(y,w).mean(),q_c=take(y,c).mean(),
                       med=np.median(times),p95=np.percentile(times,95),rss=max(float(x['rss_mb']) for x in data)))
    write(root/'tables/released.csv',rows)
if __name__=='__main__':
    {'summary':summarize,'stress':stress,'released':released}[sys.argv[2]](Path(sys.argv[1]))
