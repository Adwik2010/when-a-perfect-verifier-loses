"""Task 4 stock replay. Inputs are transfer source, task 4 training data and CSV."""
from pathlib import Path
import csv, sys, hashlib
import numpy as np
source,bank,csvfile=map(Path,sys.argv[1:4])
sys.path.insert(0,str(source.resolve()))
import continuation as ct
import mwsim as m
import net

task="button-press-v3"
for pair in (source/"lock_continuation.txt").read_text().splitlines():
    digest,name=pair.split()
    assert hashlib.sha256((source/name).read_bytes()).hexdigest().upper()==digest
print('Lock checks OK')
rows={int(row['seed']):{k:int(v) for k,v in row.items()} for row in csv.DictReader(csvfile.open())}
model=net.learn(net.load(bank),39801)
def score(e,x,seed):
    a=m._bank(seed,x,task,24)
    f=dict(rgb=m._frame(e),obs=x.astype('f'),prop=x[:4].astype('f'),actions=a)
    pred=net.predict(model,{k:v[None] for k,v in f.items()})[:,:,0,:].swapaxes(0,1)
    base=pred[0,0]
    ranks=sorted(range(16), key=lambda i:-base[i])
    picks=dict(p=ranks[0],q=ranks[1],w=int(base.argmax()),w18=int(base[:18].argmax()),w24=int(base.argmax()))
    for j in range(4):
        for name,scores in [('v',pred[j,1]),('b',pred[j,1]+base)]:
            picks[name+str(j)]=max(ranks[:2],key=scores.__getitem__)
    return picks,a
def advance(e,u):
    x,_,done,cut,info=e.step(u)
    assert not done and not cut and not e._did_see_sim_exception
    return x,int(info['success'])
def play(seed,i,replan,first):
    # Separate fresh reset per complete trajectory, including approach.
    e,x=m._reset(seed,task)
    target=x[4:7]+[-.003,-.094,.001]
    for _ in range(32):
        u=np.zeros(4,np.float32)
        u[:3]=np.clip((target-e.data.mocap_pos[0])/e.action_scale,-1,1)
        x,_=advance(e,u)
    picks,a=score(e,x,seed)
    assert picks==first,(seed,picks,first)
    hist=[]
    for u in a[i,:14]:
        x,y=advance(e,u)
        hist.append(y)
    if replan:
        second,b=score(e,x,seed*(2**32)+0x46424532)
        tail=b[second['w']]
    else:
        second=None
        tail=a[i,14:]
    for u in tail:
        x,y=advance(e,u)
        hist.append(y)
    assert len(hist)==(42 if replan else 28)
    assert e.curr_path_length==32+len(hist)
    return hist, second
# Separately trace the reference's choices, as second indices are absent from the CSV.
original=ct.choices
def capture(*args):
    decision=original(*args)
    trace.append(decision)
    return decision
ct.choices=capture
# Include both ends of the file and rare patterns of W successes.
seeds=[1240000,1240002,1240022,1240114,1240397,1241344,1242144,1242348,1242555,1242559]
n=0
for seed in seeds:
    row=rows[seed]
    trace=[]
    assert ct.one(seed,task,model)==row
    first=trace[0]
    ids=sorted({row[k] for k in 'pqw'})
    assert len(trace)==len(ids)+1
    for i,expected in zip(ids,trace[1:]):
        A,_=play(seed,i,False,first)
        C,second=play(seed,i,True,first)
        assert second==expected,(seed,i,second,expected)
        assert A[:14]==C[:14]
        result=[max(A[:14]),max(A),max(C[:28]),max(C)]
        names=[k for k in 'pqw' if row[k]==i]
        for k in names:
            assert result==[row[k+s] for s in 'HABC'], (seed,i,k,result)
        print(seed,''.join(names),'first',i,'second W',second['w'],'HABC',''.join(map(str,result)),flush=True)
        n+=1
print(len(seeds),'seeds',n,'indices',2*n,'fresh resets',32*n*2,'prefix',70*n,'scored stock controls, all matched')
m.close()

