"""Recompute the reported counts from per-image predictions. Python 3.10+."""
from pathlib import Path
from collections import Counter, defaultdict
import csv

DATA = Path(__file__).resolve().parent / 'results'


def read(name):
    with (DATA / name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def summarize(rows, key):
    tp, tn, fp, fn = (sum(r['label'] == y and r[key] == h for r in rows)
                      for y, h in ['11', '00', '01', '10'])
    assert tp + tn + fp + fn == len(rows)
    macro = tp / (2*tp+fp+fn) + tn / (2*tn+fp+fn)
    print(f'{key:20} {tp+tn:3}/{len(rows)}  {(tp+tn)/len(rows):6.2%}  '
          f'macro F1 {macro:.3f}  funny {tp+fp}')
    return tp + tn


def main():
    manifest = read('split.csv')
    groups = {}
    for r in manifest:
        assert groups.setdefault(r['scene_group'], r['split']) == r['split']
    print('Images by partition and label', Counter((r['split'], r['label']) for r in manifest))
    assert len(groups) == 2164
    images = read('answers.csv')
    for split in ['test', 'validation']:
        rows = [r for r in images if r['split'] == split]
        by_id = {r['id']: r for r in rows}
        assert len(rows) == len(by_id)
        assert {i: r['label'] for i, r in by_id.items()} == {
            r['id']: r['label'] for r in manifest if r['split'] == split}
        print('\n', split)
        for model in ['base', 'lora']:
            d, e = [model + '_' + x for x in ('direct', 'explain')]
            summarize(rows, d)
            summarize(rows, e)
            changes = Counter((r['label'], r[d], r[e]) for r in rows if r[d] != r[e])
            print('Switches (human, direct, explanation)', dict(changes))
            if split == 'test':
                pairs = read('pairs.csv')
                for key in (d, e):
                    both = sum(all(by_id[p[s]][key] == by_id[p[s]]['label']
                                   for s in ('a','b')) for p in pairs)
                    print(key, 'both correct', both, '/', len(pairs))
    print('\nTwo-turn validation pilots')
    pilots = read('pilots.csv')
    for name in sorted({r['sample'] for r in pilots}):
        rows = [r for r in pilots if r['sample'] == name]
        print(name)
        for k in ('describe', 'explain'):
            summarize(rows, k)
        print('Fixed / introduced', [sum(r['describe'] != r['explain'] and r[k] == r['label']
                                          for r in rows) for k in ('explain', 'describe')])
    print('\nValidation probes (correct out of 710)')
    val = {r['id']: r['label'] for r in images if r['split'] == 'validation'}
    layers = defaultdict(list)
    for r in read('probes.csv'):
        layers[int(r['layer'])].append(r)
    print('Layer  DD  DE  ED  EE')
    for i in range(1, 25):
        rows = layers[i]
        assert len(rows) == 710 and {r['id']:r['label'] for r in rows} == val
        print(f'{i:5}', *(sum(r[k] == r['label'] for r in rows) for k in ['DD','DE','ED','EE']))
    checks = read('controls.csv')
    assert {r['image']:r['label'] for r in checks} == val
    last = {r['id']:r for r in layers[24]}
    print('\nLayer 24 and controls')
    for k in ['DD','DE','DEadj','ED','EDadj','EE','text']:
        if len(k) == 2:
            assert all(last[r['image']][k] == r[k] for r in checks)
        summarize(checks, k)
    print('All ID, label, group and layer-24 consistency checks passed.')


if __name__ == '__main__':
    main()
