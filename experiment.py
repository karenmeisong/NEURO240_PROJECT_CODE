"""Portable version of the study runner. Fresh outputs are isolated in work/."""
from pathlib import Path
import argparse, csv, hashlib, json, random, re
HERE = Path(__file__).resolve().parent
ROOT = HERE/'work'
MODEL='Qwen/Qwen3.5-2B'
MR='15852e8c16360a2fea060d615a32b45270f8a8fc'
DR='d08336cca09d37f95afe7a9ae2ee1f65fba45f2b'
SEED=20261105
CONTROL_VERSION='group-disjoint-v1'
COMMON='Is this image humorous? Classify it as FUNNY or NOT_FUNNY.'
FINAL='End with exactly one final line: Label: FUNNY or Label: NOT_FUNNY.'
DIRECT=COMMON+' Give no explanation. '+FINAL
TRAIN_PROMPT='Is this image humorous? Answer with exactly one label: FUNNY or NOT_FUNNY.'
EXPLAIN=COMMON+' Before the final line, describe the relevant visible details and explain your classification in at most three sentences. '+FINAL

def write(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def digest(b): return hashlib.sha256(b).hexdigest()
def records(split,limit=0):
    rows=[r for r in manifest() if r['split']==split]
    if split not in ['train','validation','test']: raise RuntimeError('No inference/training on quarantined data')
    random.Random(SEED).shuffle(rows)
    return rows[:limit] if limit else rows

def load_model(adapter=None,training=False):
    import torch
    from transformers import AutoProcessor,AutoModelForImageTextToText
    from peft import PeftModel
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required; refusing accidental CPU run')
    torch.manual_seed(SEED); random.seed(SEED)
    p=AutoProcessor.from_pretrained(ROOT/'models/Qwen3.5-2B',local_files_only=True)
    p.image_processor.size={'shortest_edge':4*32*32,'longest_edge':256*32*32}
    m=AutoModelForImageTextToText.from_pretrained(ROOT/'models/Qwen3.5-2B',dtype=torch.bfloat16,
        attn_implementation='sdpa',local_files_only=True).to('cuda')
    if adapter: m=PeftModel.from_pretrained(m,adapter)
    if not training: m.eval()
    return p,m
def inputs(p,row,prompt,answer=None):
    from PIL import Image
    with Image.open(ROOT/row['image']) as im: image=im.convert('RGB')
    msg=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':prompt}]}]
    if answer is not None: msg.append({'role':'assistant','content':[{'type':'text','text':answer}]})
    return p.apply_chat_template(msg,tokenize=True,add_generation_prompt=answer is None,
        enable_thinking=False,return_dict=True,return_tensors='pt')
def parse_label(text):
    matches=re.findall(r'\bLabel:\s*(NOT_FUNNY|FUNNY)\b',text,re.I)
    final=re.search(r'\bLabel:\s*(NOT_FUNNY|FUNNY)\s*[.!]?\s*$',text,re.I)
    if len(matches)==1 and final: return int(final[1].upper()=='FUNNY')
    return {'FUNNY':1,'NOT_FUNNY':0}.get(text.strip().upper().rstrip('.!'))
def train(args):
    import torch
    from peft import LoraConfig,get_peft_model
    p,m=load_model(training=True)
    m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,bias='none',task_type='CAUSAL_LM',
        target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj)$'))
    m.print_trainable_parameters(); m.config.use_cache=False
    m.gradient_checkpointing_enable(); m.enable_input_require_grads(); m.train()
    out=ROOT/'checkpoints'/args.name; out.mkdir(parents=True,exist_ok=False)
    (out/'runner-snapshot.py').write_bytes(Path(__file__).read_bytes())
    write(out/'config.json',vars(args)|{'seed':SEED,'lr':0.0001,'rank':16,'alpha':32,'dropout':0.05,
        'accumulation':16,'model_revision':MR,'dataset_revision':DR,'train_prompt':TRAIN_PROMPT,
        'enable_thinking':False,'visual_tokens_max':256,'supervision':'assistant label tokens only'})
    optimizer=torch.optim.AdamW([v for v in m.parameters() if v.requires_grad],lr=1e-4)
    rows=records('train',args.limit); optimizer.zero_grad(); step=0
    with (out/'loss.jsonl').open('w') as log:
        for epoch in range(args.epochs):
            random.Random(SEED+epoch).shuffle(rows)
            for i,row in enumerate(rows):
                prefix=inputs(p,row,TRAIN_PROMPT); batch=inputs(p,row,TRAIN_PROMPT,'FUNNY' if row['label'] else 'NOT_FUNNY')
                length=prefix['input_ids'].shape[1]
                if not torch.equal(prefix['input_ids'][0],batch['input_ids'][0,:length]):
                    raise RuntimeError('Assistant masking prefix mismatch; refusing corrupted supervision')
                batch=batch.to('cuda'); labels=batch['input_ids'].clone(); labels[:,:length]=-100
                loss=m(**batch,labels=labels,use_cache=False).loss
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
                group_size=min(16,len(rows)-(i//16)*16); (loss/group_size).backward()
                if (i+1)%16==0 or i+1==len(rows):
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); optimizer.step(); optimizer.zero_grad(); step+=1
                record={'epoch':epoch+1,'image':i+1,'optimizer_step':step,'loss':float(loss.detach()),'id':row['id']}
                log.write(json.dumps(record)+'\n'); log.flush()
                if i%8==0: print(record,flush=True)
            m.save_pretrained(out/f'epoch-{epoch+1}'); p.save_pretrained(out/f'epoch-{epoch+1}')
    write(out/'completed.json',{'epochs':args.epochs,'examples_per_epoch':len(rows),'optimizer_steps':step,
          'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'status':'completed'})
def prepare():
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq
    wanted = {r['id']:r for r in manifest()}
    data = Path(snapshot_download('kreimanlab/HumorDB', repo_type='dataset', revision=DR))
    for f in sorted((data/'data').glob('*.parquet')):
        for x in pq.read_table(f).to_pylist():
            name = Path(x['image']['path']).name
            if name not in wanted:
                continue
            r = wanted.pop(name)
            raw = x['image']['bytes']
            if digest(raw) != r['sha256'] or int(x['binary_rating']) != int(r['label']):
                raise ValueError(name)
            (ROOT/'images').mkdir(exist_ok=True)
            (ROOT/'images'/name).write_bytes(raw)
    if wanted:
        raise ValueError('Missing images', len(wanted))
    snapshot_download(MODEL, revision=MR, local_dir=ROOT/'models/Qwen3.5-2B')


def manifest():
    with (HERE/'results/split.csv').open(encoding='utf8') as f:
        return [dict(r, label=int(r['label']), image='images/'+r['id']) for r in csv.DictReader(f)]


def generate(p, m, batch):
    import torch
    with torch.inference_mode():
        seq = m.generate(**batch.to('cuda'), max_new_tokens=192, do_sample=False, use_cache=True)
    return p.decode(seq[0, batch.input_ids.shape[1]:], skip_special_tokens=True)


def evaluate(split, adapter):
    p, m = load_model(adapter)
    name = ('base' if adapter is None else 'lora') + '-' + split
    with (ROOT/(name+'.jsonl')).open('x', encoding='utf8') as f:
        for row in records(split):
            for mode, prompt in [('D', DIRECT), ('E', EXPLAIN)]:
                text = generate(p, m, inputs(p, row, prompt))
                print(json.dumps(dict(id=row['id'], label=row['label'], mode=mode,
                                      prediction=parse_label(text), text=text)), file=f, flush=True)


def pilots(adapter):
    from PIL import Image
    p, m = load_model(adapter)
    model = 'base' if adapter is None else 'lora'
    prompts = {'describe':'Describe what is visible in this image in at most three sentences.',
               'explain':'Describe what is visible in this image and explain whether you find it humorous in at most three sentences.'}
    with (HERE/'results/pilots.csv').open() as f:
        ids = [r['id'] for r in csv.DictReader(f) if r['sample'].startswith(model)]
    def reply(chat):
        batch = p.apply_chat_template(chat, tokenize=True, return_dict=True, return_tensors='pt',
                                      add_generation_prompt=True, enable_thinking=False)
        return generate(p, m, batch)
    with (ROOT/(model+'-pilots.jsonl')).open('x', encoding='utf8') as f:
        for name in ids:
            image = Image.open(ROOT/'images'/name).convert('RGB')
            for branch, prompt in prompts.items():
                chat = [{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':prompt}]}]
                response = reply(chat)
                chat.extend([{'role':'assistant','content':[{'type':'text','text':response}]},
                             {'role':'user','content':[{'type':'text','text':DIRECT}]}])
                print(json.dumps(dict(id=name, branch=branch, description=response,
                                      prediction=parse_label(reply(chat)))), file=f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare','train','evaluate','pilots'])
    parser.add_argument('--model', choices=['base','lora'], default='base')
    parser.add_argument('--split', choices=['validation','test'], default='validation')
    args = parser.parse_args()
    adapter = ROOT/'checkpoints/lora/epoch-1' if args.model == 'lora' else None
    if args.action == 'prepare':
        prepare()
    elif args.action == 'train':
        train(argparse.Namespace(name='lora', epochs=1, limit=0))
    elif args.action == 'evaluate':
        evaluate(args.split, adapter)
    else:
        pilots(adapter)
