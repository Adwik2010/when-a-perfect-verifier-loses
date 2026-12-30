"""Price a two-plan oracle against each of two executable baselines.

Input CSV header p,q,replace,keep, one row per independent start. No
models are trained. Complete binary outcomes required for each row.
"""
import csv,argparse,json
from skipcheck import upper
def compare(p,q,replace,keep,*,families=1,alpha=.05):
    """Use simultaneous paired exact limits for two differences per family."""
    cols=[list(a) for a in [p,q,replace,keep]]
    n=len(cols[0])
    if not n or any(len(a)!=n or any(x not in (0,1) for x in a) for a in cols):
        raise ValueError('four nonempty paired binary columns required')
    a,b,c,d=cols
    oracle=[max(x,y) for x,y in zip(a,b)]
    def bound(control):
        x=sum(int(i>j) for i,j in zip(oracle,control))
        y=sum(int(i<j) for i,j in zip(oracle,control))
        def limit(w,l):return upper(n,w,l,alpha=alpha,comparisons=4*families)
        return dict(wins=x,losses=y,mean=(x-y)/n,lo=-limit(y,x),hi=limit(x,y))
    same=bound(c);other=bound(d)
    shared=sum(int(i and not j and k) for i,j,k in zip(oracle,c,d))
    return dict(n=n,ideal=sum(int(x) for x in oracle),versus_replacement=same,
                versus_keep=other,apparent_rescues_already_solved=shared,
                reversal=bool(same['lo']>0 and other['hi']<0))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file')
    p.add_argument('--families',type=int,required=True)
    p.add_argument('--alpha',type=float,default=.05)
    args=p.parse_args()
    with open(args.file,encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    print(json.dumps(compare(*[[int(row[k]) for row in data] for k in ['p','q','replace','keep']],
        families=args.families,alpha=args.alpha),indent=2))
