"""Small, controlled models. All encoders fit the same observed training cases.
The action representation is fitted on full future state, reward and success.
No simulator labels are passed to predictions. Pure NumPy inference.
"""
import os
for n in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[n]='1'
import numpy as np
import cv2,time
cv2.setNumThreads(1)
def load(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)

def normalize(x,floor=.001):
    return x.mean(0),np.maximum(x.std(0),floor)
def standard(x,stats):
    return np.clip((x-stats[0])/stats[1],-5,5).astype('f')

def fit(x,y,seed,width=64,epochs=30):
    # Same initialization law and minibatch order for each role.
    r=np.random.default_rng(seed)
    def weights(a,b):
        return r.normal(0,np.sqrt(2/(a+b)),(a,b)).astype('f'),np.zeros(b,'f')
    w=(*weights(x.shape[1],width),*weights(width,width),*weights(width,y.shape[1]))
    m=[np.zeros_like(a) for a in w];v=[q.copy() for q in m]
    s=np.random.default_rng(3701)
    it=0
    x=x.astype('f');y=y.astype('f')
    for _ in range(epochs):
        order=s.permutation(len(x))
        for j in range(0,len(x),64):
            i=order[j:j+64]
            u=x[i];a=np.tanh(u@w[0]+w[1])
            h=np.tanh(a@w[2]+w[3])
            dy=(h@w[4]+w[5]-y[i])/len(i)
            dh=(dy@w[4].T)*(1-h*h)
            da=(dh@w[2].T)*(1-a*a)
            grads=(u.T@da,da.sum(0),a.T@dh,dh.sum(0),h.T@dy,dy.sum(0))
            it+=1
            eta=.002*np.sqrt(1-.999**it)/(1-.9**it)
            for z,g,ma,va in zip(w,grads,m,v):
                ma*=.9;ma+=.1*g;va*=.999;va+=.001*g*g
                z-=eta*ma/(np.sqrt(va)+1e-8)
    return w[:4]

def apply(net,x):
    a,b,c,d=net
    return np.tanh(np.tanh(x@a+b)@c+d)

def pixels(rgb):
    return (np.stack([cv2.resize(x,(16,16),interpolation=cv2.INTER_AREA) for x in rgb]).reshape(len(rgb),-1)/255.).astype('f')

def motor(obs,prop,u):
    n,k,t,d=u.shape
    # Privileged state goes only to the proposal sampler. Proprioception
    # and known target coordinates accompany the rendered observation.
    goal=obs[:,-4:] if d==2 else obs[:,-3:]
    base=np.c_[prop,goal].astype('f')
    delta=u[:,:,1:]-u[:,:,:-1]
    return np.concatenate([np.broadcast_to(base[:,None,:],(n,k,base.shape[1])),
                           u.reshape(n,k,-1),delta.reshape(n,k,-1)],axis=2).astype('f')
def join(m,z):
    return np.concatenate([m,np.broadcast_to(z[:,None],(*m.shape[:2],z.shape[1]))*.5],axis=2)
def readout(h,y):
    h=h.reshape(-1,h.shape[-1]).astype(float)
    x=np.c_[h,np.ones(len(h))]
    g=4*np.eye(x.shape[1]);g[-1,-1]=0
    return np.linalg.solve(x.T@x+g,x.T@y.ravel())

def learn(data,seed,split=(320,416),count=4):
    n,p=split
    r=np.random.default_rng(seed)
    starts=r.integers(1,2**31,size=6)
    tic=time.perf_counter()
    pix=pixels(data['rgb'])
    dx=normalize(pix[:n],.025)
    pix=standard(pix,dx)
    state=data['obs'][:n]
    image_labels=standard(state,normalize(state,.01))
    mo=motor(data['obs'],data['prop'],data['actions'])
    dm=normalize(mo[:n].reshape(-1,mo.shape[-1]),.015)
    mo=standard(mo,dm)
    f=data['end'][:n].reshape(n*mo.shape[1],-1).astype('f')
    ff=standard(f,normalize(f,.01))
    # Multiple outcomes from the same fixed episodes.
    target=np.c_[ff,5*data['quality'][:n].ravel(),5*data['success'][:n].ravel()]
    models=[];times=[]
    images=[]
    vals=.75*data['success']+.25*data['quality']
    for j in range(count):
        if not j%2:
            im=fit(pix[:n],image_labels,starts[j//2],width=48,epochs=35)
            images.append(im)
            z=apply(im,pix)
        q=join(mo,z)
        layer=fit(q[:n].reshape(-1,q.shape[-1]),target,starts[2+j],epochs=20)
        h=apply(layer,q[n:])
        heads=[readout(h[:p-n],vals[n:p]),readout(h[p-n:],vals[p:])]
        models.append((layer,*heads))
        times.append(time.perf_counter()-tic)
    return dict(dx=dx,dm=dm,images=images,models=models,times=times)

def predict(net,d):
    pix=standard(pixels(d['rgb']),net['dx'])
    a=standard(motor(d['obs'],d['prop'],d['actions']),net['dm'])
    z=[apply(im,pix) for im in net['images']]
    out=[]
    for j,(layer,p,v) in enumerate(net['models']):
        h=apply(layer,join(a,z[j//2]))
        out.append([h@w[:-1]+w[-1] for w in [p,v]])
    return np.stack(out,1)

def online(net,d,k,ver=None,blend=False,i=0):
    """Batch one start. Reuse encoder or action features when shared."""
    pix=standard(pixels(d['rgb'][None]),net['dx'])
    def img(j):
        return apply(net['images'][j//2],pix)
    z=img(i)
    mo=standard(motor(d['obs'][None],d['prop'][None],d['actions'][None,:k]),net['dm'])
    layer,p,_=net['models'][i]
    h=apply(layer,join(mo,z))[0]
    pred=h@p[:-1]+p[-1]
    idx=np.argsort(-pred,kind='stable')[:2]
    if ver is None: return int(idx[0])
    layer,_,v=net['models'][ver]
    q=h[idx] if ver==i else apply(layer,join(mo[:,idx],z if i//2==ver//2 else img(ver)))[0]
    judge=q@v[:-1]+v[-1]
    if blend:judge+=pred[idx]
    return int(idx[int(judge[1]>judge[0])])
