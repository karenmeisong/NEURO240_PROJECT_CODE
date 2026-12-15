"""Fit text baseline or extract all layers and fit paired linear probes."""
import json, re, sys
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from scipy.optimize import brentq
from experiment import HERE, ROOT, DIRECT, EXPLAIN, inputs, records, load_model


def clean(text):
    match = re.search(r'(?i)\bLabel:\s*(?:NOT_FUNNY|FUNNY)\s*[.!]?\s*$',text)
    if not match:
        raise ValueError('Missing final answer')
    return re.sub(r'\b(?:NOT_FUNNY|FUNNY)\b','[category]',text[:match.start()].rstrip())


def classifier():
    return LogisticRegression(C=1, solver='liblinear', random_state=104, max_iter=1000)


def extract():
    import torch
    p, m = load_model(ROOT/'checkpoints/lora/epoch-1')
    decoder, = [mod for mod in m.modules() if type(mod).__name__ == 'Qwen3_5TextModel']
    assert len(decoder.layers) == 24
    cache = {}
    def capture(i):
        def hook(module, args, output):
            cache[i] = output[0,-1,:].clone()
        return hook
    for i, layer in enumerate(decoder.layers):
        layer.register_forward_hook(capture(i))
    prefix = p.tokenizer.encode('Label:', add_special_tokens=False)
    assert p.tokenizer.decode(prefix[-1:]) == ':'
    for split, rows in [('train',train),('validation',val)]:
        for kind, prompt in [('D',DIRECT),('E',EXPLAIN)]:
            dest = np.lib.format.open_memmap(ROOT/f'{split}-{kind}.npy', mode='w+',
                                              dtype='float16', shape=(len(rows),24,2048))
            for j, row in enumerate(rows):
                batch = inputs(p,row,prompt)
                content = (texts[row['id']]+'\n\n' if kind=='E' else '')+'Label:'
                suffix = p.tokenizer.encode(content, add_special_tokens=False)
                assert suffix[-len(prefix):] == prefix
                batch['input_ids'] = torch.cat((batch.input_ids,torch.tensor([suffix])),dim=1)
                for key in ['attention_mask','mm_token_type_ids','token_type_ids']:
                    if key in batch:
                        old = batch[key]
                        tail = old.new_full((1,len(suffix)),int(key=='attention_mask'))
                        batch[key] = torch.cat((old,tail),dim=1)
                cache.clear()
                with torch.inference_mode():
                    m(**batch.to('cuda'),use_cache=False,logits_to_keep=1)
                dest[j] = torch.stack([cache[k] for k in range(24)]).float().cpu().numpy()
            dest.flush()


def fit():
    arrays = {(s,k):np.load(ROOT/f'{s}-{k}.npy',mmap_mode='r')
              for s in ['train','validation'] for k in 'DE'}
    for layer in range(24):
        x = {k:np.ascontiguousarray(a[:,layer],dtype=np.float32) for k,a in arrays.items()}
        for source in 'DE':
            model = make_pipeline(StandardScaler(),classifier()).fit(x['train',source],y)
            for target in 'DE':
                scores = model.decision_function(x['validation',target])
                print(layer+1,source+target,int(((scores>=0)==z).sum()))
                if layer==23 and source!=target:
                    s = model.decision_function(x['train',target])
                    offset = brentq(lambda b:expit(s+b).mean()-y.mean(),-500,500)
                    print('Adjusted',source+target,int(((scores+offset>=0)==z).sum()))


if __name__ == '__main__':
    train, val = records('train'), records('validation')
    y,z = [np.array([r['label'] for r in rows]) for rows in (train,val)]
    with (HERE/'results/prose.jsonl').open(encoding='utf8') as f:
        texts = {r['id']:clean(r['text']) for r in map(json.loads,f)}
    if sys.argv[1:] == ['text']:
        model = make_pipeline(TfidfVectorizer(min_df=2),classifier())
        model.fit([texts[r['id']] for r in train],y)
        pred = model.predict([texts[r['id']] for r in val])
        print('Text only:',int((pred==z).sum()),'of',len(z))
    elif sys.argv[1:] == ['extract']:
        extract()
    elif sys.argv[1:] == ['fit']:
        fit()
    else:
        raise SystemExit('Use text, extract or fit')
