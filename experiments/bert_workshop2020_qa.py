"""Modern BERT training with the original HW4-3 SQuAD feature and decoding code."""
import sys, importlib.util, json, math, time, gc, csv, collections
import numpy as np
import torch
from transformers.models.bert import tokenization_bert
from transformers import BertForQuestionAnswering
import bert_workshop2020 as w
def original_modules():
    base=w.ROOT/'sources/code/bertworkshop2020-qa/examples'
    # The old import path changed; the original feature/decoder source stays intact.
    sys.modules['transformers.tokenization_bert']=tokenization_bert
    modules=[]
    for name,file in [('utils_squad_evaluate','utils_squad_evaluate.py'),('hw4_original_squad','utils_squad.py')]:
        spec=importlib.util.spec_from_file_location(name,base/file);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);modules.append(m)
    return modules[1],modules[0]
def flatten(d):
    return [dict(title=a.get('title',''),context=p['context'],qa=q) for a in d['data'] for p in a['paragraphs'] for q in p['qas']]
def as_squad(rows):
    return dict(version='v1.1',data=[dict(title=r['title'],paragraphs=[dict(context=r['context'],qas=[r['qa']])]) for r in rows])
def prepare():
    u,e=original_modules();tok=w.tokenizer();rng=np.random.default_rng(w.SEED+12);selected={};meta={};features={};tensors={}
    for split,n in [('train',64),('dev',48),('test',24)]:
        d=json.loads((w.ROOT/f'sources/code/bertworkshop2020-qa/Data/hw4-3_{split}.json').read_text(encoding='utf-8'))
        rows=flatten(d);idx=rng.permutation(len(rows))[:n];chosen=[dict(index=int(i),**rows[int(i)]) for i in idx]
        selected[split]=chosen;w.dump(f'qa-{split}-source.json',as_squad(chosen))
        examples=u.read_squad_examples(str(w.OUT/f'qa-{split}-source.json'),is_training=split=='train',version_2_with_negative=False)
        fs=u.convert_examples_to_features(examples,tok,w.QA_MAXLEN,w.QA_STRIDE,32,is_training=split=='train')
        features[split]=[vars(f) for f in fs];w.dump(f'qa-{split}-features.json',features[split])
        t=dict(input_ids=torch.tensor([f.input_ids for f in fs]),attention_mask=torch.tensor([f.input_mask for f in fs]),token_type_ids=torch.tensor([f.segment_ids for f in fs]))
        if split=='train':t.update(start_positions=torch.tensor([f.start_position for f in fs]),end_positions=torch.tensor([f.end_position for f in fs]))
        tensors[split]=t
        original_offsets_valid=None if split=='test' else sum(r['context'][a['answer_start']:a['answer_start']+len(a['text'])]==a['text'] for r in chosen for a in r['qa']['answers'])
        meta[split]=dict(source_questions=len(rows),selected_questions=n,examples_after_original_reader=len(examples),windows=len(fs),answer_windows=sum(f.start_position!=0 for f in fs) if split=='train' else None,source_indices=idx.tolist(),valid_original_answer_offsets=original_offsets_valid,reference_answers=None if split=='test' else sum(len(r['qa']['answers']) for r in chosen))
    torch.save(tensors,w.OUT/'qa-data.pt');w.dump('qa-dataset.json',dict(metadata=meta,rows=selected))
    return meta
def char_f1(gold,pred):
    _,e=original_modules() if 'utils_squad_evaluate' not in sys.modules else (None,sys.modules['utils_squad_evaluate'])
    a=list(e.normalize_answer(gold).replace(' ',''));b=list(e.normalize_answer(pred).replace(' ',''))
    if not a or not b:return float(a==b)
    common=sum((collections.Counter(a)&collections.Counter(b)).values())
    return 2*common/(len(a)+len(b))
def restore_features(split):
    u,e=original_modules()
    rows=w.load(f'qa-{split}-features.json');features=[]
    for r in rows:
        r['token_to_orig_map']={int(k):v for k,v in r['token_to_orig_map'].items()}
        r['token_is_max_context']={int(k):v for k,v in r['token_is_max_context'].items()}
        features.append(u.InputFeatures(**r))
    examples=u.read_squad_examples(str(w.OUT/f'qa-{split}-source.json'),False,False)
    return u,e,examples,features
def decode_arrays(start,end,split,stem,max_answer_length=30):
    u,e,examples,fs=restore_features(split)
    rr=[u.RawResult(f.unique_id,a.tolist(),b.tolist()) for f,a,b in zip(fs,start,end)]
    predictions=u.write_predictions(examples,fs,rr,20,max_answer_length,False,str(w.OUT/(stem+'-predictions.json')),str(w.OUT/(stem+'-nbest.json')),None,False,False,0.)
    if split=='test':
        return dict(questions=len(predictions),reference_scoring=False,predictions=predictions)
    d=w.load(f'qa-{split}-source.json');exact,f1=e.get_raw_scores(d['data'],predictions)
    rows=w.load('qa-dataset.json')['rows'][split];cf={r['qa']['id']:max(char_f1(a['text'],predictions[r['qa']['id']]) for a in r['qa']['answers']) for r in rows}
    detail=[dict(id=r['qa']['id'],question=r['qa']['question'],answers=r['qa']['answers'],prediction=predictions[r['qa']['id']],exact=exact[r['qa']['id']],original_word_f1=f1[r['qa']['id']],character_f1=cf[r['qa']['id']]) for r in rows]
    w.dump(stem+'-scored.json',detail)
    return dict(questions=len(exact),exact=float(np.mean(list(exact.values()))),original_word_f1=float(np.mean(list(f1.values()))),character_f1=float(np.mean(list(cf.values()))))
def evaluate(model,tensors,split,stem):
    model.eval();starts=[];ends=[]
    with torch.no_grad():
        for s in range(0,len(tensors['input_ids']),w.BATCH):
            b={k:v[s:s+w.BATCH] for k,v in tensors.items() if k not in ['start_positions','end_positions']}
            o=model(**b);starts.append(o.start_logits.numpy());ends.append(o.end_logits.numpy())
    a=np.concatenate(starts);b=np.concatenate(ends);np.savez(w.OUT/(stem+'-logits.npz'),start=a,end=b)
    return decode_arrays(a,b,split,stem)
def train(route='default',lr=None):
    lr=w.QA_LR if lr is None else lr
    torch.manual_seed(w.SEED);data=torch.load(w.OUT/'qa-data.pt',weights_only=True)
    model=BertForQuestionAnswering.from_pretrained(w.MODEL,local_files_only=True,attn_implementation='eager')
    w.checkpoint(model,f'qa-{route}-initial.pt')
    plan=w.batch_plan(len(data['train']['input_ids']),w.QA_UPDATES,w.SEED+13);w.dump('qa-batches.json',plan)
    opt=w.optimizer(model,lr)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda s: s/10 if s<10 else max(0.,(w.QA_UPDATES-s)/(w.QA_UPDATES-10)))
    history=[];best=-1;beststep=0;started=time.time()
    for step,ids in enumerate(plan,1):
        model.train();opt.zero_grad(set_to_none=True);o=model(**w.get_batch(data['train'],ids));o.loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));used_lr=opt.param_groups[0]['lr'];opt.step();scheduler.step()
        if step==1 or step%20==0 or step==len(plan):
            score=evaluate(model,data['dev'],'dev',f'qa-{route}-step{step}-dev')
            history.append(dict(step=step,train_batch_loss=float(o.loss),learning_rate=used_lr,gradient_norm_before_clip=grad,dev=score,elapsed=time.time()-started))
            if score['original_word_f1']>best:
                best=score['original_word_f1'];beststep=step;w.checkpoint(model,f'qa-{route}-best.pt')
            w.dump(f'qa-{route}-history.json',history);print('QA',route,step,score,flush=True)
    w.checkpoint(model,f'qa-{route}-final.pt')
    model.load_state_dict(torch.load(w.OUT/f'qa-{route}-best.pt',weights_only=True))
    result=dict(route=route,learning_rate=lr,warmup=10,updates=w.QA_UPDATES,selected_step=beststep,parameters=sum(p.numel() for p in model.parameters()),elapsed=time.time()-started)
    for split in ['dev','test']:
        result[split]=evaluate(model,data[split],split,f'qa-{route}-best-{split}')
    # Original hand-in formatter removes ASCII commas; save both forms.
    pred=result['test'].pop('predictions')
    with (w.OUT/f'qa-{route}-submission.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['ID','Answer'])
        for k,v in pred.items():writer.writerow([k,v.replace(',','')])
    result['test']['comma_changed_answers']=sum(',' in x for x in pred.values())
    w.dump(f'qa-{route}-results.json',result)
    del model,opt;gc.collect();return result
def decoding_followup():
    x=np.load(w.OUT/'qa-default-best-dev-logits.npz')
    return w.dump('qa-answer-length-followup.json',{str(n):decode_arrays(x['start'],x['end'],'dev',f'qa-default-length{n}',n) for n in [10,30]})
