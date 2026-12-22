"""Additional analyses. Run with Python 3 + NumPy, passing the path to repository revision 2f458b6."""
import csv,gzip,json,sys
from pathlib import Path
import numpy as np
base=Path(sys.argv[1])/'results'/'supplementary'
def load(study,folder):
    with gzip.open(base/study/folder/'units.jsonl.gz') as f:
        return [json.loads(row)['data'] for row in f]
def interval(z):
    rng=np.random.default_rng(4201)
    d,n=z.shape
    i=rng.integers(d,size=(10000,d,1))
    j=rng.integers(n,size=(10000,1,n))
    v=z[i,j].mean((1,2))
    return np.round([z.mean(),*np.percentile(v,[2.5,97.5])],4)
def catalog(study,folders,domain='both'):
    groups=[[r for r in load(study,f) if r['domain']==domain] for f in folders]
    ids=[x['unit'] for x in groups[0]]
    assert all([x['unit'] for x in g]==ids for g in groups)
    a={m:np.array([[r['results'][m]['correct'] for r in g] for g in groups],float) for m in groups[0][0]['results']}
    return ids,a,np.array([r['position'] for r in groups[0]])
def macro(study):
    rows=load(study,'main')
    data=[ [r for r in rows if r['domain']==d] for d in sorted(set(r['domain'] for r in rows))]
    rng=np.random.default_rng(4201)
    ids=[rng.integers(len(g),size=(10000,len(g))) for g in data]
    for m in rows[0]['results']:
        z=[np.array([r['results'][m]['score']-r['results']['parent']['score'] for r in g]) for g in data]
        v=np.mean([u[i].mean(1) for u,i in zip(z,ids)],0)
        print(study,m,np.round([np.mean(z),*np.percentile(v,[2.5,97.5])],4))
for study in ['ruler','longbench']:macro(study)
folders=['draw'+str(i) for i in range(5)]
forms=[]
for domain in ['fixed','both']:
    ids,a,pos=catalog('ablations_confirm',folders,domain)
    forms.append((ids,a))
    for m,b in [('top','parent'),('a0','parent'),('a0','diag')]:
        z=a[m]-a[b]
        print(domain,m,b,'wins losses',int((z>0).sum()),int((z<0).sum()),'quarter net', [int(z[:,pos//4096==i].sum()) for i in range(4)])
        print('excluding protected record starts',interval(100*(z*((pos>=8)&(pos<15872))).sum(2)/((pos>=8)&(pos<15872)).sum(1)))
        if domain=='both':
            print('draws 3,4 mean',100*z[3:].mean(),'leave-one-out',[round(float(100*np.delete(z,i,0).mean()),3) for i in range(5)])
assert forms[0][0]==forms[1][0]
f,b=[p[1] for p in forms]
print('top vs A0 by form',interval(100*((b['top']-b['a0'])-(f['top']-f['a0'])).mean(2)))
_,a,_=catalog('frames',['main'])
pre=a['mra_parent']-a['shuffled_parent']
post=a['mra_a0']-a['shuffled_a0']
print('frame before, after, interaction',*[interval(100*v.mean(2)) for v in (pre,post,post-pre)])
_,a,_=catalog('precision',folders[:3])
for m in ['top__ranked','a0__trajectory']:
    print('precision',m,interval(100*(a[m]-a['parent__preserved']).mean(2)))
for f in folders:
    with gzip.open(base/'ablations_confirm'/f/'maps.json.gz') as fp: data=json.load(fp)
    for m in ['a0','diag','top']:
        print(f,m,'new',sum(i>=len(row) for layer in data['axes'][m] for row in layer for i in row))
runs=[json.loads(p.read_text()) for p in base.glob('*/*/complete.json')]
print('launches, units, launch hours, max GiB',len(runs),sum(r['count'] for r in runs),sum(r['this_launch_s'] for r in runs)/3600,max(r['peak_bytes'] for r in runs)/2**30)
