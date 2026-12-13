"""Score all five options, preserving each next-word probability."""
from pathlib import Path
import argparse,csv,json,math,re,time
import numpy as np
import torch
from train_language_model import ClassRNNLM
from count_language_model import load_model,sentence_terms
from prepare_corpus import tokens

def summarize(predictions,gold):
    rows=[]
    for name,p in predictions.items():
        correct=np.asarray(p)==gold
        rows.append({'model':name,'development_correct':int(correct[:520].sum()),'development_total':520,'development_accuracy':float(correct[:520].mean()),'test_correct':int(correct[520:].sum()),'test_total':520,'test_accuracy':float(correct[520:].mean()),'all_correct':int(correct.sum()),'all_total':1040,'all_accuracy':float(correct.mean())})
    return rows

def score(data_dir,training_dir,count_dir,source_dir,out,threads=4):
    data_dir=Path(data_dir);training_dir=Path(training_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(threads);t0=time.perf_counter()
    q=json.loads((data_dir/'questions.json').read_text(encoding='utf-8'));vocab=json.loads((data_dir/'vocabulary.json').read_text(encoding='utf-8'))['tokens']
    saved=torch.load(training_dir/'best.pt',map_location='cpu',weights_only=False);cfg=saved['config']
    model=ClassRNNLM(saved['vocab_size'],cfg['hidden'],cfg['classes']);model.load_state_dict(saved['state_dict']);model.eval()
    count_model=load_model(count_dir)
    candidates=[c|{'question_id':g['id']} for g in q for c in g['candidates']]
    lengths=np.asarray([len(c['ids'])-1 for c in candidates]);losses=[None]*len(candidates)
    # Lexicographic sequence comparison groups complete equal inputs without hashing.
    # Keep the first candidate as the representative, then retain the original
    # length-sorted batching order for those representatives.
    representative=np.empty(len(candidates),dtype=np.int64);unique_indices=[]
    previous_ids=None;leader=None
    for i in sorted(range(len(candidates)),key=lambda j:candidates[j]['ids']):
        ids=candidates[i]['ids']
        if previous_ids is None or ids!=previous_ids:
            leader=i;unique_indices.append(i);previous_ids=ids
        representative[i]=leader
    unique_indices.sort()
    order=np.asarray(sorted(unique_indices,key=lambda i:-lengths[i]),dtype=np.int64)
    with torch.no_grad():
        for start in range(0,len(order),128):
            ix=order[start:start+128];ln=lengths[ix];x=np.zeros((len(ix),int(ln.max())),np.int64);y=np.zeros_like(x)
            for j,i in enumerate(ix):
                ids=candidates[i]['ids'];x[j,:len(ids)-1]=ids[:-1];y[j,:len(ids)-1]=ids[1:]
            nll=model.token_losses(torch.from_numpy(x),torch.from_numpy(y),torch.as_tensor(ln.copy())).double().numpy()
            for j,i in enumerate(ix):losses[i]=nll[j,:ln[j]].copy()
    # Reuse the full next-token loss sequence; each candidate still uses its own
    # blank position and span below.
    losses=[losses[int(representative[i])] for i in range(len(candidates))]
    methods=['unigram','bigram','rnn_blank','rnn_whole'];scores={k:np.zeros((len(q),5)) for k in methods}
    mixtures={lam:np.zeros((len(q),5)) for lam in [0.,.25,.5,.75,1.]};term_rows=[];candidate_rows=[];unknown_choices=[]
    for i,(c,nll) in enumerate(zip(candidates,losses)):
        bi,uni,pair_count,row_count=sentence_terms(c['ids'],count_model);lp=-nll
        prefix_length=len(tokens(c['prefix']));span=len(tokens(c['word']))
        gi=i//5;j=i%5
        scores['unigram'][gi,j]=uni.sum();scores['bigram'][gi,j]=bi.sum();scores['rnn_blank'][gi,j]=lp[prefix_length:prefix_length+span].sum();scores['rnn_whole'][gi,j]=lp.sum()
        for lam in mixtures:
            mix=bi if lam==0 else lp if lam==1 else np.logaddexp(math.log(lam)+lp,math.log1p(-lam)+bi)
            mixtures[lam][gi,j]=mix.sum()
        unknown_ids=[k for k in range(prefix_length,prefix_length+span) if c['ids'][k+1]==3]
        if unknown_ids:unknown_choices.append({'question_id':c['question_id'],'option':c['option'],'word':c['word'],'unknown_positions':unknown_ids})
        candidate_rows.append({'id':c['question_id'],'option':c['option'],'word':c['word'],'target_tokens':len(lp),'blank_start':prefix_length,'blank_tokens':span,'unknown_blank_tokens':len(unknown_ids),**{k:float(scores[k][gi,j]) for k in methods},**{'mixture_'+str(lam):float(a[gi,j]) for lam,a in mixtures.items()}})
        for t in range(len(lp)):
            term_rows.append({'id':c['question_id'],'option':c['option'],'position':t,'is_candidate_token':prefix_length<=t<prefix_length+span,'history_id':c['ids'][t],'history_word':vocab[c['ids'][t]],'target_id':c['ids'][t+1],'target_word':vocab[c['ids'][t+1]],'original_token':(c['tokens']+['</s>'])[t],'bigram_count':int(pair_count[t]),'history_count':int(row_count[t]),'unigram_log_probability':float(uni[t]),'bigram_log_probability':float(bi[t]),'rnn_log_probability':float(lp[t])})
    for name,rows in [('candidate-scores.csv',candidate_rows),('token-scores.csv',term_rows)]:
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(out/'question-scores.npz',**scores,**{'mixture_'+str(l):a for l,a in mixtures.items()})
    goldlines=(Path(source_dir)/'MSR_Sentence_Completion_Challenge_V1/Data/Holmes.machine_format.answers.txt').read_text(encoding='utf-8').splitlines()
    gold=np.asarray(['abcde'.index(re.match(r'(\d+)([a-e])\)',s).group(2)) for s in goldlines]);assert len(gold)==len(q)==1040
    predictions={k:a.argmax(axis=1) for k,a in scores.items()}
    dev_selection=[{'rnn_weight':lam,'development_correct':int((a[:520].argmax(axis=1)==gold[:520]).sum())} for lam,a in mixtures.items()]
    best_lam=max(dev_selection,key=lambda r:r['development_correct'])['rnn_weight']
    predictions['mixture_selected']=mixtures[best_lam].argmax(axis=1)
    for name,pred in predictions.items():
        with (out/(name+'-answers.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['Id','Answer']);w.writerows((i+1,'abcde'[int(v)]) for i,v in enumerate(pred))
    exact_ties={name:int(sum(np.count_nonzero(row==row.max())>1 for row in a)) for name,a in scores.items()}
    collisions=[]
    for g in q:
        repeated=[]
        for a in range(5):
            for b in range(a+1,5):
                if g['candidates'][a]['ids']==g['candidates'][b]['ids']:repeated.append([a,b])
        if repeated:collisions.append({'id':g['id'],'identical_token_id_pairs':repeated})
    report={'status':'completed','model_checkpoint':(training_dir/'best.pt').as_posix(),'best_step':saved['step'],'vocabulary':len(vocab),'score_definition':'sum log P(next token|prefix), includingEOS; blank mode sums only the inserted word token(s)','candidate_rows':len(candidate_rows),'token_rows':len(term_rows),'question_sets':{'development':[1,520],'test':[521,1040]},'tie_rule':'first option among exact float64 score ties; complete identical token-ID sequences share the same per-token model probabilities','unique_model_sequences':len(unique_indices),'reused_candidate_sequences':len(candidates)-len(unique_indices),'forward_reuse':'Complete token-ID sequences compared exactly in lexicographic order; first candidate is evaluated once, and its per-token losses are reused. Blank scores still use each candidate blank position and span.','count_model':count_model['report'],'mixture_selection':dev_selection,'selected_rnn_weight':best_lam,'selection_scope':'RNN checkpoint and bigram alpha selected using validation books. Mixture coefficient selected using first520question answers. Last520questions used for the reported final scores.','results':summarize(predictions,gold),'unknown_candidate_rows':unknown_choices,'unknown_candidate_count':len(unknown_choices),'token_id_collision_questions':collisions,'collision_question_count':len(collisions),'exact_max_tie_questions':exact_ties,'evaluation_seconds':time.perf_counter()-t0}
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    examples=[]
    for gi in range(len(q)):
        if gi<5 or predictions['rnn_blank'][gi]!=predictions['rnn_whole'][gi] and len(examples)<15:
            examples.append({'question':q[gi],'correct_option':'abcde'[gold[gi]],'predictions':{k:'abcde'[p[gi]] for k,p in predictions.items()},'scores':candidate_rows[gi*5:gi*5+5]})
    (out/'worked-questions.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['status','best_step','candidate_rows','token_rows','results','selected_rnn_weight','unknown_candidate_count','collision_question_count','evaluation_seconds']},ensure_ascii=False),flush=True)
    return report
if __name__=='__main__':
    here=Path(__file__).parent;ap=argparse.ArgumentParser()
    ap.add_argument('--data',default=str(here/'data'));ap.add_argument('--training',default=str(here/'training'));ap.add_argument('--counts',default=str(here/'count-model'));ap.add_argument('--source',default='sources/data/ml2015-spring-hw3/original');ap.add_argument('--out',default=str(here/'evaluation'));ap.add_argument('--threads',type=int,default=4)
    a=ap.parse_args();score(a.data,a.training,a.counts,a.source,a.out,a.threads)
