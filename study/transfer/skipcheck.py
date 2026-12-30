"""Check whether a binary-success reranker could beat a wider planner.

Only Python 3 and SciPy are required. See SKIPCHECK.md. Each input case
is an independent start under the same horizon and continuation policy.
"""
import argparse,csv,json
from scipy.stats import beta

def paired_query(p,q,w,execute,signed=False):
    """p,q,w are hashable complete plan identities, not scores.

    Callback execute(plan) must reset to the same start and use the same
    continuation rule after each plan. Returns (observed cell, calls).
    """
    history={}
    def hit(plan):
        if plan not in history:
            y=execute(plan)
            if y not in (0,1):raise ValueError("binary success required")
            history[plan]=int(y)
        return history[plan]
    baseline=hit(w)
    if baseline and not signed:return 0,len(history)
    if baseline and w in (p,q):return 0,len(history)
    cell=(hit(p) or hit(q))-baseline
    return cell,len(history)

def upper(n,wins,losses=None,*,alpha=.05,comparisons=1):
    """Fixed-n one-sided upper bound. Omit losses for a rescue-only audit."""
    if not isinstance(comparisons,int) or comparisons<1 or not 0<alpha<1:
        raise ValueError('positive comparison count and valid alpha required')
    if not all(type(x)==int and x>=0 for x in [n,wins,0 if losses is None else losses]):
        raise ValueError('counts must be nonnegative integers')
    if n<1 or wins+(losses or 0)>n:raise ValueError('invalid disjoint counts')
    err=alpha/comparisons/(1 if losses is None else 2)
    hi=1.0 if wins==n else float(beta.ppf(1-err,wins+1,n-wins))
    lo=0.0 if not losses else float(beta.ppf(err,losses,n-losses+1))
    return hi-lo

def assess(cells,*,signed=False,delta=.05,alpha=.05,comparisons=1):
    cells=list(cells)
    if not 0<=delta<=1:raise ValueError('delta must be in [0,1]')
    if any(x not in ([-1,0,1] if signed else [0,1]) for x in cells):
        raise ValueError('cells outside allowed set')
    wins=cells.count(1)
    losses=cells.count(-1) if signed else None
    hi=upper(len(cells),wins,losses,alpha=alpha,comparisons=comparisons)
    return dict(starts=len(cells),wins=wins,losses=losses,upper=hi,delta=delta,
                decision='exclude_at_delta' if hi<delta else 'unresolved')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('filename',help='CSV with one integer cell per row under column cell')
    parser.add_argument('--signed',action='store_true')
    parser.add_argument('--delta',type=float,default=.05)
    parser.add_argument('--alpha',type=float,default=.05)
    parser.add_argument('--comparisons',type=int,required=True)
    args=vars(parser.parse_args())
    with open(args.pop('filename'),encoding='utf-8-sig') as f:
        x=[int(r['cell']) for r in csv.DictReader(f)]
    print(json.dumps(assess(x,**args),indent=2))
