"""Secondary replay. Uses frozen source arrays. See continuation.md."""
from audit import *
from skipcheck import paired_query,upper
def simple(root):
    rows=[];rev=[]
    save=root/'tables'
    for t in range(5):
        d,p,v,y=scores(root,t,'cal',39801)
        ids=choices(p[0],v,24)
        cases=[]
        for i,s in enumerate(d['success']):
            P,Q,W=[ids[k][i] for k in ['p','q','w']]
            def run(j):return s[j]
            a,n=paired_query(P,Q,W,run)
            b,m=paired_query(P,Q,W,run,True)
            assert a==max(0,b)
            cases.append([1-int(s[W]),a,n,m,len({ids[k][i] for k in MENU}),
                          len({ids[k][i] for k in ['w','p','v0','b0']}),2+int(W!=P),b])
        f,x,n,m,c,z,full,_=map(int,np.sum(cases,0))
        w=upper(512,f,comparisons=10);res=upper(512,x,comparisons=10)
        staged=512 if w<.05 else (n if res<.05 else full)
        rows.append(dict(task=t,w=w,rescue=res,rescue_queries=n,signed_queries=m,direct_union=c,cheap_union=z,
                         full=full,staged=staged))
        for fit in FITS:
            d,p,v,y=scores(root,t,'test',fit)
            line=dict(task=t,fit=fit)
            for i in range(4):
                ix=choices(p[i],v,24)
                line['p'+str(i)]=int((take(d['success'],ix['v2'])-take(d['success'],ix['v0'])).sum())
            line['separation']=(line['p0']-line['p2'])/2
            rev.append(line)
    write(save/'simple.csv',rows);write(save/'reverse.csv',rev)
def continuation(root):
    rows=[];picks={int(z['task']):z['direct'] for z in read(root/'frozen/choices.csv') if z['n']=='512'}
    for t in [4,1,2,3]:
        data=read(root/'continuation'/f'{t}.csv')
        assert len(data)==(2560 if t==4 else 512)
        a={k:np.array([int(d[k]) for d in data]) for k in data[0]}
        assert np.array_equal(a['seed'],1200000+10000*t+np.arange(len(data)))
        for key in 'HABC':
            p,q,w=[a[k+key] for k in 'pqw']
            direct=np.where(a[picks[t]]==a['p'],p,np.where(a[picks[t]]==a['q'],q,w))
            oracle=np.maximum(p,q)
            lo,hi=bounds(oracle-w,4)
            delta=a['wA']-w
            l,h=bounds(delta,4)
            rows.append(dict(task=t,trial=key,n=len(w),p=p.sum(),q=q.sum(),w=w.sum(),oracle=oracle.sum(),direct=direct.sum(),
                gap=(oracle-w).mean(),positive=sum(oracle>w),negative=sum(oracle<w),lo=lo,hi=hi,
                loss=delta.mean(),loss_lo=l,loss_hi=h,wins=sum(delta>0),losses=sum(delta<0)))
    write(root/'tables/continuation.csv',rows)
if __name__=='__main__':
    {'simple':simple,'continuation':continuation}[sys.argv[2]](Path(sys.argv[1]))
