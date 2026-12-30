"""Usage: python -B rotations.py SOFTWARE BANKS RESULTS.
Use the convex hull of 24 scaled permutation matrices, not the study LP.
"""
from refit import rows,check,corr,np,results
from itertools import permutations,product
import warnings
from scipy.stats import t as student
from scipy.optimize import linprog,OptimizeWarning

def bykey(filename,*keys):
    return {tuple(r[k] if k in ('target','contrast') else int(r[k]) for k in keys):r
            for r in rows(results/'tables'/(filename+'.csv'))}

pairs=bykey('pairs','task','fit','i','j')
fits=bykey('refits','task','fit')
widths=bykey('widths','task','fit','target')
rotation=bykey('rotation','task','contrast')
eye=np.eye(4)
targets={'exact':eye,'image':np.kron(np.eye(2),np.ones((2,2))),'cyclic':eye[[1,2,3,0]]}
vertices=np.array([eye[list(order)]/4 for order in permutations(range(4))])
joint=np.concatenate([vertices,-vertices])
base=np.repeat(np.eye(2),24,axis=1)

def solve(outcome,moments):
    cost=-(joint*outcome).sum((1,2))
    eq=np.vstack([base,np.einsum('aij,bij->ab',moments,joint)])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options detected',category=OptimizeWarning)
        lp=linprog(cost,A_eq=eq,b_eq=[1,1,0,0,0],method='highs-ipm',
                   options={'threads':1,'primal_feasibility_tolerance':1e-10,
                            'dual_feasibility_tolerance':1e-10,'ipm_optimality_tolerance':1e-11})
    assert lp.success,lp.message
    return -lp.fun

def reconstruct(t,f,s):
    with np.load(results/'data'/f'{t}_{s}.npz') as d:
        z=d['success'].astype(float)
        y=.75*d['success']+.25*d['quality']
    with np.load(results/'data'/f'{t}_{s}_{f}.npz') as d:
        p,v=d['p'],d['v']
    mom=np.empty((3,4,4))
    pay=np.empty((4,4,len(z)))
    a=np.arange(len(z))
    for i,j in product(range(4),repeat=2):
        u,w=p[i],v[j]
        eu,ew=u-y,w-y
        mistake=lambda x: (np.sign(x[:,0]-x[:,1])*np.sign(y[:,0]-y[:,1]))==-1
        center=lambda e:e-e.mean(1)[:,None]
        pool=corr(eu,ew)
        local=corr(center(eu),center(ew))
        pair=np.logical_and(mistake(u),mistake(w)).mean()
        mom[:,i,j]=pool,local,pair
        if s=='cal':continue
        best=u[:,:16].argmax(1)
        tmp=u[:,:16].copy()
        tmp[a,best]=-np.inf
        runner=tmp.argmax(1)
        switch=w[a,runner]>w[a,best]
        one=z[a,best]
        two=z[a,np.where(switch,runner,best)]
        pay[i,j]=two
        check(pairs[t,f,i,j],mse=np.mean(ew**2),planner_mse=np.mean(eu**2),pooled=pool,
              local=local,joint=pair,base=one.mean(),changed=switch.mean(),rescues=(two>one).sum(),
              harms=(two<one).sum(),rate=two.mean())
    return mom,pay

assert __debug__
errors=[]
with np.load(results/'frozen'/'assignments.npz') as designs:
    for t in range(5):
        records=[]
        for f in range(39801,39809):
            cal,_=reconstruct(t,f,'cal')
            test,pay=reconstruct(t,f,'test')
            for name,target in targets.items():
                design=designs[f'{t}_{f}_{name}']
                assert design.min()>-1e-8
                np.testing.assert_allclose(design.sum(1),.25,atol=1e-8,rtol=0)
                np.testing.assert_allclose(design.sum(2),.25,atol=1e-8,rtol=0)
                delta=design[0]-design[1]
                imbalance=(cal*delta).sum((1,2))
                drift=(test*delta).sum((1,2))
                saved=widths[t,f,name]
                width=np.sum(target*delta)
                check(saved,width=width,mean_gap=(delta*pay.mean(2)).sum(),pool=drift[0],local=drift[1],joint=drift[2])
                errors.append((max(abs(imbalance)),abs(width-solve(target,cal)),abs(float(saved['post_width'])-solve(target,test))))
            role=np.stack([pay[mask].mean(0) for mask in
                           [eye==1,targets['image']-eye==1,targets['image']==0]])
            records.append(role)
            check(fits[t,f],**dict(zip(['own','sibling','other'],role.mean(1))))
        changes=np.diff(np.array(records),axis=1)
        rates=np.mean(records,axis=(0,2))
        for j,key in enumerate(['sibling-own','other-sibling']):
            d=changes[:,j].mean(0)
            byfit=changes[:,j].mean(1)
            radius=student.isf(.0025,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
            check(rotation[t,key],left=rates[j+1],right=rates[j],gap=d.mean(),lo=d.mean()-radius,
                  hi=d.mean()+radius,min_fit=byfit.min(),max_fit=byfit.max(),positive=(byfit>0).sum())
        print(t,'128 test pairs, 8 refits, 2 rotation rows, 24 assignment pairs and 48 independent LPs OK',flush=True)
print('Max calibration moment imbalance, absolute calibration and test width error:',np.max(errors,0))
assert np.max(errors)<1e-7
print('PASS')
