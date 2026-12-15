"""Paired scene bootstrap. Each sampled group contributes all of its images."""
from collections import defaultdict
import numpy as np
from replay import read


def bootstrap(rows, groups, contrasts, seed, draws, alpha):
    index = defaultdict(list)
    for i, r in enumerate(rows):
        index[groups[r['id']]].append(i)
    order = sorted(index) if seed == 104 else sorted(index,key=lambda g:min(rows[i]['id'] for i in index[g]))
    counts = np.array([len(index[g]) for g in order])
    rng = np.random.default_rng(seed)
    sample = rng.integers(0,len(order),size=(draws,len(order)))
    denominator = counts[sample].sum(1)
    for name, weights in contrasts.items():
        delta = [sum(w * (r[k] == r['label']) for k,w in weights.items()) for r in rows]
        sums = np.array([sum(delta[i] for i in index[g]) for g in order])
        values = sums[sample].sum(1) / denominator
        bounds = np.quantile(values,[alpha/2,1-alpha/2])*100
        print(name, round(np.mean(delta)*100,2), np.round(bounds,2))


groups = {r['id']:r['scene_group'] for r in read('split.csv')}
for split in ['test','validation']:
    rows = [r for r in read('answers.csv') if r['split']==split]
    print(split, 'accuracy changes and adjusted intervals (percentage points)')
    bootstrap(rows,groups,{
        'Released':{'base_explain':1,'base_direct':-1},
        'LoRA':{'lora_explain':1,'lora_direct':-1},
        'Interaction':{'lora_explain':1,'lora_direct':-1,'base_explain':-1,'base_direct':1}
    },20261105,20000,.05/3)
print('Validation controls, 95% intervals')
rows = [dict(r,id=r['image']) for r in read('controls.csv')]
bootstrap(rows,groups,{b+' minus '+a:{a:-1,b:1} for a,b in [
    ('DE','EE'),('DD','EE'),('DEadj','EE'),('EE','text')]},104,10000,.05)
