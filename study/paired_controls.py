"""Descriptive post-review checks from completed paired paths, no new outcomes."""
import csv,sys
from pathlib import Path
def rows(root):
    for task in [1,2,3,4]:
        records=[]
        for f in sorted((root/'raw').glob(f'{task}_*.csv')):
            with f.open(encoding='utf-8') as h:records.extend([{k:int(v) for k,v in x.items()} for x in csv.DictReader(h)])
        assert len(records)==(4096 if task==4 else 2048)
        def total(fn):return sum(int(fn(r)) for r in records)
        def ideal(r,alts):return max(r[key+z] for key in 'pq' for z in alts)
        def checker(r,key):
            assert r[key] in (r['p'],r['q'])
            return r['qF'] if r[key]==r['q'] else r['pF']
        a=dict(task=task,n=len(records),keep=total(lambda r:r['wK']),forced=total(lambda r:r['wF']),
            ideal_forced=total(lambda r:ideal(r,'F')),ideal_kept=total(lambda r:ideal(r,'K')),
            flexible=total(lambda r:ideal(r,'KF')),new_wins=total(lambda r:ideal(r,'K')>ideal(r,'F')),
            shared=total(lambda r:checker(r,'own')),sibling=total(lambda r:checker(r,'sibling')),
            separate=total(lambda r:checker(r,'other')),fresh23=total(lambda r:r['wL']),
            offer=total(lambda r:r['wR']),offer_wins=total(lambda r:r['wR']>r['wL']),
            offer_losses=total(lambda r:r['wR']<r['wL']),tail_chosen=total(lambda r:r['widR']==24),
            remove_wins=total(lambda r:r['wL']>r['wF']),remove_losses=total(lambda r:r['wL']<r['wF']))
        assert a['ideal_forced']+a['new_wins']==a['flexible']
        assert a['offer']-a['fresh23']==a['offer_wins']-a['offer_losses']
        assert a['fresh23']-a['forced']==a['remove_wins']-a['remove_losses']
        yield a
if __name__=='__main__':
    out=list(rows(Path(sys.argv[1])))
    w=csv.DictWriter(sys.stdout,list(out[0]));w.writeheader();w.writerows(out)
