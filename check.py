"""Check exported summaries against saved paired draws without model inference."""
from pathlib import Path
import numpy as np
import csv
base=Path(__file__).parent
data=np.load(base/"paired.npz",allow_pickle=False)
x=data["results"]
assert x.shape==(3,2,504,6)
labels=list(data["labels"])
avg=x.mean(axis=0)
delta=avg[1]-avg[0]
sets=["full","without_9999938","without_9999952","without_both"]
rows=list(csv.DictReader((base/"test-dev-estimates.csv").open()))
assert len(rows)==24
for row in rows:
    i=sets.index(row['subset'])
    j=labels.index(row['metric'])
    np.testing.assert_allclose([avg[0,i,j],avg[1,i,j],delta[i,j]],
                               [float(row[k]) for k in ('fixed_768','adaptive','adaptive_minus_fixed')])
    if i==0:
        q=np.percentile(delta[4:,j],[2.5,97.5])
        np.testing.assert_allclose(q,[float(row[k]) for k in ('lower_95','upper_95')])
        print(labels[j],round(delta[i,j],4),q)
print("Verified 24 rows and 6 intervals.")

import json
plans=np.load(base/'complement/plans.npz',allow_pickle=False)
sens=np.load(base/'sensitivity/sensitivity.npz',allow_pickle=False)
np.testing.assert_array_equal(sens['names'],plans['names'])
np.testing.assert_array_equal(sens['weights'],data['weights'][4:])
np.testing.assert_allclose(sens['actual'],x[:,1,4:,:2])
pfx=np.array([name.split('_')[0] for name in plans['names']])
for key in ['global','within','fast']:
    assert ((plans[key]==896).sum(axis=1)==825).all()
for group in np.unique(pfx):
    mask=pfx==group
    n=(plans['fast'][0,mask]==896).sum()
    for choices in [plans['within'],sens['controls']]:
        assert ((choices[:,mask]==896).sum(axis=1)==n).all()
scores=np.mean([np.load(base/'allocation'/f'scores-{seed}.npy') for seed in [42,137,2027]],axis=0)
summary=json.loads((base/'allocation/summary.json').read_text())
for m,key in enumerate(sets):
    np.testing.assert_allclose(scores[m,0],avg[1,m,:2])
    for k,sel in [('global',slice(1,101)),('within',slice(101,201))]:
        if m and k=='global':
            continue
        z=scores[m,sel]
        estimate=scores[m,0]-z.mean(axis=0)
        np.testing.assert_allclose(estimate,summary[key][k]['delta'])
        print(key,k,estimate,(z>=scores[m,0]).sum(axis=0))
gap=(sens['actual']-sens['random']).mean(axis=0)
s=json.loads((base/'sensitivity/summary.json').read_text())
np.testing.assert_allclose(np.percentile(gap,[2.5,50,97.5],axis=0),s['percentiles'])
np.testing.assert_array_equal((gap<=0).sum(axis=0),s['nonpositive'])
print('Joint sensitivity percentiles',s['percentiles'],'nonpositive',s['nonpositive'])

audit=base/'det-audit'
summ=json.loads((audit/'summary.json').read_text())
for m in (0,1):
    for label in ('toolkit','macro'):
        vals=[]
        for seed in (42,137,2027):
            with np.load(audit/f'ap-{seed}-{m}.npz') as a:
                assert a['matrix'].shape==(102,10,10)
                wt=a['weights'] if label=='toolkit' else None
                vals.append(np.average(a['matrix'],axis=1,weights=wt).mean(axis=1))
        v=np.mean(vals,axis=0)
        table=summ[f'{label}-{m}']
        np.testing.assert_allclose([v[0],v[1],v[2:].mean(),v[1]-v[0],v[1]-v[2:].mean()],
          [table[k] for k in ['fixed','fast','within','vs_fixed','vs_within']])
        print('Verified DET',m,label,table['vs_fixed'],table['vs_within'])

blocks=base/'blocks'
design=np.load(blocks/'design.npz')
np.testing.assert_array_equal(design['names'],plans['names'])
sizes=design['sizes']
np.testing.assert_array_equal(sizes[0],plans['fast'][0])
block_ap=np.mean([np.load(blocks/f'scores-{seed}.npy') for seed in [42,137,2027]],axis=0)
summ=json.loads((blocks/'summary.json').read_text())
for m,key in enumerate(['full','without_both']):
    include=np.ones(len(pfx),bool) if m==0 else ~np.isin(pfx,['9999938','9999952'])
    mixed=[]
    count=0
    for group in np.unique(pfx[include]):
        ix=np.flatnonzero(pfx==group)
        for j in range(0,len(ix),10):
            part=sizes[:,ix[j:j+10]]
            count+=1
            assert (part.sum(1)==part[0].sum()).all()
            if np.unique(part[0]).size>1: mixed.append(part.shape[1])
    rec=json.loads((blocks/'design.json').read_text())[m]
    assert [count,len(mixed),sum(mixed)]==[rec[k] for k in ('blocks','mixed','eligible')]
    np.testing.assert_allclose((sizes[1:,include]!=sizes[0,include]).sum(1).mean(),rec['changed'])
    detail=block_ap[m,0]
    baseline=block_ap[m,1:]
    np.testing.assert_allclose(detail,avg[1,m*3,:2])
    np.testing.assert_allclose(detail-baseline.mean(0),summ[key]['delta'])
    np.testing.assert_array_equal((baseline>=detail).sum(0),summ[key]['ge'])
    print('Verified blocks',key,len(mixed),sum(mixed),summ[key]['delta'])
