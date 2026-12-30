from pathlib import Path
import sys,requests,hashlib,concurrent.futures,time
d=Path(sys.executable).resolve().parents[2]/'weights'
d.mkdir(exist_ok=True)
names={'dinov2_s':'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'}
for domain,short in [('pusht','pt'),('metaworld','mw')]:
    for m in ['jepa','dino']:
        names[short+'_'+m]=f'https://huggingface.co/facebook/jepa-wms/resolve/main/{m}_wm_{domain}.pth.tar'
def get(k):
    u=names[k]
    p=d/(k+'.pth')
    if p.exists():
        print('existing',k,p.stat().st_size)
        return
    tries=[u]
    if k!='dinov2_s':
        tries.append('https://dl.fbaipublicfiles.com/jepa-wms/'+k+'-wm.pth.tar')
    for link in tries:
        try:
            with requests.get(link,stream=True,timeout=50) as r:
                print(k,link,r.status_code,r.headers.get('Content-Length'),flush=True)
                r.raise_for_status()
                h=hashlib.sha256()
                with p.with_suffix('.part').open('wb') as f:
                    for blob in r.iter_content(1024*512):
                        f.write(blob)
                        h.update(blob)
                assert p.with_suffix('.part').stat().st_size>1000000
                p.with_suffix('.part').rename(p)
                print(k,h.hexdigest(),p.stat().st_size,flush=True)
                return
        except Exception as e:
            print(k,type(e).__name__,flush=True)
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    list(pool.map(get,names))
