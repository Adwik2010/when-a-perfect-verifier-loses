from analyze import *
def main(src,out):
    rows=[]
    for t in [2,4]:
        r=[x for f in (src/'control').glob(f'control{t}_*.csv') for x in read(f)]
        for sd in ['0.0','0.12']:
            sub=sorted([x for x in r if x['sd']==sd],key=lambda x:int(x['seed']))
            assert len(sub)==1536
            a={k:np.array([int(x[k]) for x in sub]) for k in ['seed','K','J','M','early','m','j']}
            assert np.array_equal(a['seed'],np.arange(1536)+1600000+t*10000)
            for first,last in ['MJ','MK','JK']:
                z=a[first]-a[last]
                rows.append(dict(task=t,scale=sd,early=sum(a['early']),n=len(z),K=sum(a['K']),J=sum(a['J']),M=sum(a['M']),
                    switch=sum(a['j']!=a['m']),**test(z,first+'-'+last,12)))
    write(out/'scores.csv',rows)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
