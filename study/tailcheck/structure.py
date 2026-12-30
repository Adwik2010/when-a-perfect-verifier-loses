"""Mechanical consistency checks on all completed CSV shards. Inputs: raw and phase."""
import csv
from pathlib import Path
import sys
from numpy.random import default_rng as rng

def check(r,phase):
    p,q,w=r['p'],r['q'],r['w']
    assert p!=q and min(p,q)>=0 and max(p,q)<16 and (w==p or 16<=w<24)
    assert all(r[k] in (p,q) for k in ('own','sibling','other'))
    for k in 'pqw':
        hit=r[k+'H']
        assert hit in (0,1)
        ids={z:r[k+'id'+z] for z in ('KFRS' if phase else 'KFRLZ')}
        assert ids['K']==24 and 0<=ids['F']<24 and ids['R'] in [*range(23),24]
        if ids['F']!=23: assert ids['R'] in (24,ids['F'])
        if phase:
            assert 25<=ids['S']<49
        else:
            assert 0<=ids['L']<23 and ids['F'] in (ids['L'],23)
            assert all(ids[z] in (ids['L'],24) for z in 'RZ')
        same={}
        for z,j in ids.items():
            y=r[k+z]
            assert y in (0,1) and y>=hit
            assert y==same.setdefault(j,y)
        if k=='w' and p==w:
            for z in ['H',*ids,*('id'+z for z in ids)]: assert r['w'+z]==r['p'+z]
    if not phase:
        f=r['fresh_hits']
        assert 0<=f<=24 and int(f>0)==r['attainable']
        if r['wH']: assert f==24
        if f in (0,24): assert r['wF']==r['wL']==int(f>0)

def shard(path,phase,t,start):
    lines=path.read_bytes().splitlines()
    assert len(lines)==(513 if phase else 1025)
    for j,row in enumerate(csv.DictReader(line.decode('utf8') for line in lines)):
        r={k:(int(v) if k!='family' else v) for k,v in row.items()}
        s=r['seed']
        assert r['task']==t and 0<=r['model']<4
        if phase:
            assert s==1500000+t*10000+start+j//2 and r['family']=='CI'[j%2]
            assert r['model']==rng([s,18837]).integers(4)
        else:
            assert s==1300000+t*10000+start+j
            assert 4*(r['fit']-39801)+r['model']==rng([s,73159]).integers(32)
        check(r,phase)
    print('OK',path.name,len(lines)-1)

if __name__=='__main__':
    assert __debug__
    raw,phase=map(Path,sys.argv[1:])
    for t in (1,2,3,4):
        for start in range(0,4096 if t==4 else 2048,1024):
            shard(raw/f'{t}_{start}.csv',False,t,start)
    for t in (2,4):
        for start in range(0,1024,256):
            shard(phase/f'phase{t}_{start}.csv',True,t,start)
