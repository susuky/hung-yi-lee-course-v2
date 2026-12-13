"""Real-treebank span parsing, chart decoding, and action tracing for DLHLP 2020."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import json, math, random, time, re
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import nltk
from nltk import Tree
from nltk.corpus.reader import BracketParseCorpusReader

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'sources/data/constituency2020-treebank/treebank/combined'
OUT = ROOT / 'experiments/output/constituency-parsing-2020'
FIG = ROOT / 'assets/diagrams/constituency-parsing-2020'
SEED = 20261114
TRAIN_UPDATES = 600
BATCH_SIZE = 8
MIN_WORDS, MAX_WORDS = 4, 18
CAPS = {'train':480, 'dev':80, 'test':80}
PUNCT = {'.', ',', ':', '``', "''", '-LRB-', '-RRB-'}
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(2)

def clean_tree(tree):
    label = tree.label()
    if label == '-NONE-' or label in PUNCT:
        return None
    if len(tree) == 1 and isinstance(tree[0], str):
        return tree[0]
    children = [clean_tree(c) if isinstance(c, Tree) else c for c in tree]
    children = [c for c in children if c is not None]
    if not children:
        return None
    label = re.split(r'[-=]', label)[0]
    if label in {'', 'TOP', 'ROOT'} and len(children) == 1:
        return children[0]
    return Tree(label or 'ROOT', children)

def span_records(tree):
    labels = {}
    def visit(node, left):
        if isinstance(node, str):
            return left + 1
        right = left + len(node.leaves())
        labels.setdefault((left, right), []).append(node.label())
        cursor = left
        for child in node:
            cursor = visit(child, cursor)
        return cursor
    visit(tree, 0)
    return [[i,j,'+'.join(chain)] for (i,j),chain in sorted(labels.items())]

def prepare_data():
    # This directory is the user-requested, locally downloaded corpus.
    nltk.data.path.append(str(DATA))
    reader = BracketParseCorpusReader(str(DATA), r'.*\.mrg')
    groups = {'train':[], 'dev':[], 'test':[]}
    raw_counts = Counter()
    for file_id in reader.fileids():
        number = int(re.search(r'(\d+)', file_id).group(1))
        split = 'train' if number <= 149 else ('dev' if number <= 174 else 'test')
        for index, raw in enumerate(reader.parsed_sents(file_id)):
            raw_counts[split] += 1
            cleaned = clean_tree(raw)
            if not isinstance(cleaned, Tree):
                continue
            tokens = cleaned.leaves()
            if MIN_WORDS <= len(tokens) <= MAX_WORDS:
                groups[split].append({
                    'id':f'{file_id}:{index}', 'file':file_id,
                    'sentence_index':index, 'tokens':tokens,
                    'raw_tree':raw.pformat(margin=100000),
                    'tree':cleaned.pformat(margin=100000),
                    'spans':span_records(cleaned)})
    selected = {}
    for split, rows in groups.items():
        indices = np.linspace(0, len(rows)-1, min(CAPS[split],len(rows)), dtype=int)
        selected[split] = [dict(rows[i], split_index=k) for k,i in enumerate(indices)]
    vocab = ['<PAD>','<UNK>','<BOS>','<EOS>'] + sorted({
        w.lower() for r in selected['train'] for w in r['tokens']})
    labels = ['<NULL>'] + sorted({s[2] for r in selected['train'] for s in r['spans']})
    meta = {
        'source':'https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/treebank.zip',
        'files':len(reader.fileids()), 'raw_sentences':sum(raw_counts.values()),
        'raw_split_counts':dict(raw_counts),
        'eligible_counts':{k:len(v) for k,v in groups.items()},
        'selected_counts':{k:len(v) for k,v in selected.items()},
        'file_split':{'train':'wsj_0001..0149','dev':'wsj_0150..0174','test':'wsj_0175..0199'},
        'length_range':[MIN_WORDS,MAX_WORDS], 'selection':'np.linspace over file/sentence order',
        'removed_preterminals':sorted(PUNCT | {'-NONE-'}),
        'function_labels':'strip suffix after first hyphen or equals',
        'input':'lowercased word IDs, train-only vocabulary; no POS inputs',
        'gold':'nonterminal spans; unary chains joined by +; includes root and length-one phrases',
        'vocab_size':len(vocab), 'label_count':len(labels),
        'unknown_words':{}, 'unseen_gold_labels':{},
        'versions':{'torch':torch.__version__, 'numpy':np.__version__, 'nltk':nltk.__version__}}
    meta['span_counts'] = {split: {'all':sum(len(r['tokens'])*(len(r['tokens'])+1)//2 for r in rows), 'nonnull':sum(len(r['spans']) for r in rows)} for split,rows in selected.items()}
    for split,rows in selected.items():
        meta['unknown_words'][split] = {
            'tokens':sum(w.lower() not in vocab for r in rows for w in r['tokens']),
            'total':sum(len(r['tokens']) for r in rows)}
        meta['unseen_gold_labels'][split] = dict(Counter(s[2] for r in rows for s in r['spans'] if s[2] not in labels))
    data = {'metadata':meta, 'vocab':vocab, 'labels':labels, **selected}
    save_json('dataset.json',data)
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    return data

def all_spans(n):
    return [(i,j) for width in range(1,n+1) for i in range(n-width+1) for j in [i+width]]

class SpanParser(nn.Module):
    def __init__(self, vocab_size, label_count, emb=32, hidden=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.encoder = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.hidden = hidden
        self.mlp = nn.Sequential(nn.Linear(2*hidden,64), nn.ReLU(), nn.Dropout(.1), nn.Linear(64,label_count))
    def forward(self, rows, vocab):
        word_id = {w:i for i,w in enumerate(vocab)}
        lengths = [len(r['tokens'])+2 for r in rows]
        ids = torch.zeros((len(rows),max(lengths)), dtype=torch.long)
        for b,row in enumerate(rows):
            sequence = [2]+[word_id.get(w.lower(),1) for w in row['tokens']]+[3]
            ids[b,:len(sequence)] = torch.tensor(sequence)
        embedded = self.embedding(ids)
        packed = nn.utils.rnn.pack_padded_sequence(embedded,lengths,batch_first=True,enforce_sorted=False)
        packed_out,_ = self.encoder(packed)
        encoded,_ = nn.utils.rnn.pad_packed_sequence(packed_out,batch_first=True)
        outputs = []
        for b,row in enumerate(rows):
            n = len(row['tokens']); pairs = all_spans(n)
            i = torch.tensor([p[0] for p in pairs]); j = torch.tensor([p[1] for p in pairs])
            forward = encoded[b,:n+1,:self.hidden]
            backward = encoded[b,1:n+2,self.hidden:]
            features = torch.cat([forward[j]-forward[i], backward[i]-backward[j]],dim=-1)
            outputs.append(self.mlp(features))
        return outputs

def gold_targets(row, labels):
    label_id = {v:i for i,v in enumerate(labels)}
    gold = {(i,j):label_id[label] for i,j,label in row['spans']}
    return torch.tensor([gold.get(p,0) for p in all_spans(len(row['tokens']))], dtype=torch.long)

def chart_decode(logits, tokens, labels):
    """Exact max-sum tree with NULL labels and an explicitly non-NULL root."""
    scores = np.asarray(logits,dtype=float)
    scores = scores - scores[:,[0]]
    n = len(tokens)
    pairs = all_spans(n); idx = {p:k for k,p in enumerate(pairs)}
    chart = np.full((n,n+1),np.nan); label_at={}; split_at={}
    for i,j in pairs:
        row = scores[idx[i,j]]
        label = 1+int(row[1:].argmax()) if (i,j)==(0,n) else int(row.argmax())
        label_at[i,j] = label
        if j-i==1:
            chart[i,j] = row[label]
        else:
            splits = [chart[i,k]+chart[k,j] for k in range(i+1,j)]
            k = i+1+int(np.argmax(splits))
            split_at[i,j] = k
            chart[i,j] = row[label]+max(splits)
    spans=[]; chosen=[]
    def build(i,j):
        label = label_at[i,j]
        chosen.append([i,j,label])
        if j-i==1: children=[tokens[i]]
        else:
            k=split_at[i,j]
            children=build(i,k)+build(k,j)
        if label==0:
            return children
        chain=labels[label].split('+')
        spans.append([i,j,labels[label]])
        for name in reversed(chain):
            children=[Tree(name,children)]
        return children
    result=build(0,n)[0]
    return {'score':float(chart[0,n]),'spans':sorted(spans),
            'tree':result.pformat(margin=100000), 'chosen':chosen,
            'chart':[[None if np.isnan(x) else float(x) for x in row] for row in chart],
            'splits':[[i,j,k] for (i,j),k in sorted(split_at.items())]}

def local_decode(logits, n, labels):
    ids=np.asarray(logits).argmax(-1)
    return [[i,j,labels[label]] for (i,j),label in zip(all_spans(n),ids) if label]

def crossing_pairs(spans):
    pairs=[]
    for a in range(len(spans)):
        i,j,_=spans[a]
        for b in range(a+1,len(spans)):
            k,l,_=spans[b]
            if i<k<j<l or k<i<l<j:
                pairs.append([spans[a],spans[b]])
    return pairs

def score_predictions(predictions, rows, field='cky'):
    tp=pred_total=gold_total=exact=unlabeled_tp=0
    crossing_sentences=crossings=0
    for pred,row in zip(predictions,rows):
        predicted={tuple(s) for s in pred[field]['spans']}
        gold={tuple(s) for s in row['spans']}
        tp+=len(predicted & gold); pred_total+=len(predicted); gold_total+=len(gold)
        unlabeled_tp+=len({s[:2] for s in predicted} & {s[:2] for s in gold})
        exact+=predicted==gold
        count=len(crossing_pairs(pred[field]['spans']))
        crossings+=count; crossing_sentences+=count>0
    precision=tp/pred_total if pred_total else 0.
    recall=tp/gold_total if gold_total else 0.
    return {'true_positive':tp,'predicted':pred_total,'gold':gold_total,
            'precision':precision,'recall':recall,'f1':2*tp/(pred_total+gold_total),
            'unlabeled_f1':2*unlabeled_tp/(pred_total+gold_total),
            'exact_trees':exact,'sentences':len(rows),
            'crossing_sentences':crossing_sentences,'crossing_pairs':crossings}

@torch.no_grad()
def evaluate(model,rows,data,save_prefix=None):
    model.eval(); predictions=[]; arrays={}
    for start in range(0,len(rows),BATCH_SIZE):
        batch=rows[start:start+BATCH_SIZE]
        for offset,(row,logits) in enumerate(zip(batch,model(batch,data['vocab']))):
            values=logits.cpu().numpy()
            decoded=chart_decode(values,row['tokens'],data['labels'])
            local={'spans':local_decode(values,len(row['tokens']),data['labels'])}
            predictions.append({'id':row['id'],'tokens':row['tokens'],
                'gold_spans':row['spans'],'gold_tree':row['tree'],'local':local,'cky':decoded})
            arrays[f'logits_{start+offset:03d}']=values
    metrics={field:score_predictions(predictions,rows,field) for field in ['local','cky']}
    if save_prefix:
        save_json(save_prefix+'-predictions.json',predictions)
        np.savez_compressed(OUT/(save_prefix+'-logits.npz'),**arrays)
    return metrics,predictions

def train_parser(data=None):
    data = data or json.loads((OUT/'dataset.json').read_text(encoding='utf-8'))
    seed_everything()
    model=SpanParser(len(data['vocab']),len(data['labels']))
    config={'seed':SEED,'updates':TRAIN_UPDATES,'batch_size':BATCH_SIZE,
        'learning_rate':.003,'embedding_dim':32,'hidden_per_direction':32,
        'mlp_hidden':64,'dropout':.1,'vocab_size':len(data['vocab']),
        'label_count':len(data['labels']),'parameters':sum(p.numel() for p in model.parameters()),
        'loss':'per-sentence mean cross entropy over every nonempty span, then batch mean',
        'selection':'fixed final update; dev observed at 0,100,...; no early stopping'}
    save_json('config.json',config)
    torch.save(model.state_dict(),OUT/'initial-weights.pt')
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    rng=np.random.default_rng(SEED+1)
    initial,_=evaluate(model,data['dev'],data,'initial-dev')
    history=[{'step':0,'batch_loss':None,'dev':initial}]
    start_time=time.perf_counter()
    for step in range(1,TRAIN_UPDATES+1):
        model.train()
        indices=rng.choice(len(data['train']),size=BATCH_SIZE,replace=False)
        rows=[data['train'][int(i)] for i in indices]
        logits=model(rows,data['vocab'])
        loss=torch.stack([F.cross_entropy(x,gold_targets(r,data['labels'])) for x,r in zip(logits,rows)]).mean()
        optimizer.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        if step%100==0 or step==TRAIN_UPDATES:
            metrics,_=evaluate(model,data['dev'],data)
            history.append({'step':step,'batch_loss':float(loss.detach()),'dev':metrics})
            print(json.dumps({'step':step,'loss':float(loss.detach()),'dev_f1':metrics['cky']['f1']}),flush=True)
    torch.save(model.state_dict(),OUT/'final-weights.pt')
    final={}
    predictions={}
    for split in ['train','dev','test']:
        final[split],predictions[split]=evaluate(model,data[split],data,'final-'+split)
    elapsed=time.perf_counter()-start_time
    result={'config':config,'initial_dev':initial,'final':final,'history':history,'elapsed_seconds':elapsed}
    save_json('training.json',result)
    save_json('training-history.json',history)
    print(json.dumps({'parameters':config['parameters'],'elapsed_seconds':elapsed,'final':final}),flush=True)
    return model,result,predictions

def load_model(which='final'):
    data=json.loads((OUT/'dataset.json').read_text(encoding='utf-8'))
    model=SpanParser(len(data['vocab']),len(data['labels']))
    model.load_state_dict(torch.load(OUT/(which+'-weights.pt'),map_location='cpu',weights_only=True))
    model.eval()
    return model,data

@lru_cache(None)
def binary_shapes(i,j):
    if j-i==1:
        return ((i,),)
    return tuple((left,right) for k in range(i+1,j)
                 for left in binary_shapes(i,k) for right in binary_shapes(k,j))

def shape_spans(shape):
    if len(shape)==1 and isinstance(shape[0],int):
        return shape[0],shape[0]+1,[]
    i,k,left=shape_spans(shape[0]); _,j,right=shape_spans(shape[1])
    return i,j,left+right+[(i,j)]

def score_shapes(n,weights):
    rows=[]
    for shape in binary_shapes(0,n):
        _,_,spans=shape_spans(shape)
        rows.append({'shape':shape,'spans':spans,'score':sum(weights.get(p,0.) for p in spans)})
    return rows

def scalar_chart(n,weights):
    values=np.zeros((n,n+1)); pointers={}
    for width in range(2,n+1):
        for i in range(n-width+1):
            j=i+width
            alternatives=[values[i,k]+values[k,j] for k in range(i+1,j)]
            k=i+1+int(np.argmax(alternatives))
            values[i,j]=weights.get((i,j),0.)+max(alternatives)
            pointers[i,j]=k
    def trace(i,j):
        if j-i==1:return (i,)
        k=pointers[i,j]
        return (trace(i,k),trace(k,j))
    return {'score':float(values[0,n]),'tree':trace(0,n),
            'chart':values.tolist(),'splits':[[i,j,k] for (i,j),k in sorted(pointers.items())]}

def greedy_shape(i,j,weights):
    if j-i==1:return (i,)
    candidates=[weights.get((i,k),0.)+weights.get((k,j),0.) for k in range(i+1,j)]
    k=i+1+int(np.argmax(candidates))
    return (greedy_shape(i,k,weights),greedy_shape(k,j,weights))

def chart_mechanics():
    weights={(0,2):4.,(2,4):4.,(1,4):7.,(1,3):7.}
    enumeration=score_shapes(4,weights)
    greedy=greedy_shape(0,4,weights)
    _,_,greedy_spans=shape_spans(greedy)
    gold={(0,2),(2,4),(0,4)}
    augmented=[]
    for row in enumeration:
        cost=len(set(row['spans'])-gold)
        augmented.append(dict(row,cost=cost,augmented=row['score']+cost))
    offender=max(augmented,key=lambda x:x['augmented'])
    keys=all_spans(4)
    theta=torch.tensor([weights.get(p,0.) for p in keys],dtype=torch.float64,requires_grad=True)
    gold_score=sum(theta[keys.index(p)] for p in gold)
    bad_score=sum(theta[keys.index(tuple(p))] for p in offender['spans'])
    loss=torch.clamp(bad_score+offender['cost']-gold_score,min=0.)
    loss.backward()
    after=(theta-.25*theta.grad).detach().numpy()
    revised={p:float(x) for p,x in zip(keys,after)}
    five_weights={(0,2):3.,(3,5):2.,(2,5):3.,(0,5):1.,(0,3):4.}
    result={'three_word_lecture':{'first':.1+.9,'second':.8+.9},
        'four_word':{'weights':[[i,j,v] for (i,j),v in sorted(weights.items())],
            'enumeration':enumeration,'chart':scalar_chart(4,weights),
            'greedy':{'shape':greedy,'spans':greedy_spans,'score':sum(weights.get(p,0.) for p in greedy_spans)}},
        'hinge':{'gold_spans':sorted(gold),'gold_score':float(gold_score.detach()),'offender':offender,
            'loss':float(loss.detach()),'gradient':[[i,j,float(g)] for (i,j),g in zip(keys,theta.grad)],
            'learning_rate':.25,'after_weights':[[i,j,v] for (i,j),v in sorted(revised.items())]},
        'five_word':{'weights':[[i,j,v] for (i,j),v in sorted(five_weights.items())],
            'enumeration':score_shapes(5,five_weights),'chart':scalar_chart(5,five_weights)},
        'counts':[{'words':n,'all_spans':n*(n+1)//2,'multiword_spans':n*(n-1)//2,
                   'binary_trees':math.comb(2*(n-1),n-1)//n,'split_tests':math.comb(n+1,3)}
                  for n in [3,4,5,10,18,20]]}
    save_json('chart-mechanics.json',result)
    return result

def topdown_actions(tree):
    if isinstance(tree,str): return ['SHIFT']
    result=['CREATE('+tree.label()+')']
    for child in tree: result+=topdown_actions(child)
    return result+['REDUCE']

def inorder_actions(tree):
    if isinstance(tree,str): return ['SHIFT']
    result=inorder_actions(tree[0])+['PROJECT('+tree.label()+')']
    for child in tree[1:]: result+=inorder_actions(child)
    return result+['REDUCE']

def stack_text(stack):
    return [x.pformat(margin=100000) if isinstance(x,Tree)
            else '('+x[1] if isinstance(x,tuple) else x for x in stack]

def legal_topdown(stack,cursor,n,labels):
    opened=sum(isinstance(x,tuple) for x in stack)
    allowed=[]
    if cursor<n and opened<100:
        allowed+=['CREATE('+label+')' for label in labels]
    if cursor<n and opened>=1:
        allowed.append('SHIFT')
    if stack and not isinstance(stack[-1],tuple) and (opened>=2 or cursor==n):
        if opened>=1: allowed.append('REDUCE')
    return allowed

def execute_actions(actions,words,inorder=False):
    stack=[];cursor=0;trace=[];finished=None
    labels=['S','NP','VP','ADJP']
    for step,action in enumerate(actions,1):
        before=stack_text(stack)
        allowed=legal_topdown(stack,cursor,len(words),labels) if not inorder else None
        if action.startswith('CREATE(') or action.startswith('PROJECT('):
            stack.append(('OPEN',action.split('(',1)[1][:-1]))
        elif action=='SHIFT':
            stack.append(words[cursor]);cursor+=1
        elif action=='REDUCE':
            children=[]
            while not isinstance(stack[-1],tuple): children.insert(0,stack.pop())
            _,label=stack.pop()
            if inorder: children.insert(0,stack.pop())
            stack.append(Tree(label,children))
        elif action=='FINISH':
            finished=stack.pop()
        trace.append({'step':step,'action':action,'before':before,
                      'stack_after':stack_text(stack),'buffer_after':words[cursor:],
                      'legal_before':allowed})
    return {'trace':trace,'tree':(finished if finished is not None else stack[0]).pformat(margin=100000),'remaining_words':words[cursor:]}

def linearize(tree,replace_words=False,label_closes=False):
    if isinstance(tree,str): return ['XX' if replace_words else tree]
    result=['('+tree.label()]
    for child in tree: result+=linearize(child,replace_words,label_closes)
    return result+[')'+tree.label() if label_closes else ')']

def action_mechanics():
    gold=Tree.fromstring('(S (NP deep learning) (VP is (ADJP very powerful)))')
    words=gold.leaves()
    top=topdown_actions(gold)
    inorder=inorder_actions(gold)+['FINISH']
    top_trace=execute_actions(top,words)
    in_trace=execute_actions(inorder,words,True)
    names=['CREATE(S)','CREATE(NP)','CREATE(VP)','CREATE(ADJP)','SHIFT','REDUCE']
    energy=torch.tensor([.1,-.2,.3,-.1,1.1,2.],dtype=torch.float64,requires_grad=True)
    allowed=legal_topdown([('OPEN','S'),('OPEN','NP')],0,len(words),['S','NP','VP','ADJP'])
    mask=torch.tensor([a in allowed for a in names])
    probabilities=F.softmax(energy.masked_fill(~mask,-torch.inf),dim=0)
    loss=-probabilities[4].log();loss.backward()
    result={'words':words,'tree':gold.pformat(margin=100000),'topdown':top_trace,'inorder':in_trace,
        'linearized':linearize(gold),'xx_linearized':linearize(gold,True),
        'labeled_closes':linearize(gold,True,True),
        'action_count':len(top),'inorder_action_count':len(inorder),
        'masked_action':{'state':['(S','(NP'],'action_names':names,'logits':energy.detach().tolist(),
            'allowed':allowed,'probabilities':probabilities.detach().tolist(),
            'loss':float(loss.detach()),'gradient':energy.grad.tolist(),
            'unmasked_probabilities':F.softmax(energy.detach(),dim=0).tolist()},
        'nonbinary':{'tree':'(NP The little boy)','actions':['CREATE(NP)','SHIFT','SHIFT','SHIFT','REDUCE'],
                    'trace':execute_actions(['CREATE(NP)','SHIFT','SHIFT','SHIFT','REDUCE'],['The','little','boy'])}}
    save_json('action-mechanics.json',result)
    return result

def analyze_saved_results():
    data=json.loads((OUT/'dataset.json').read_text(encoding='utf-8'))
    predictions=json.loads((OUT/'final-test-predictions.json').read_text(encoding='utf-8'))
    vocab=set(data['vocab'])
    summary=[]
    for index,(pred,row) in enumerate(zip(predictions,data['test'])):
        gold={tuple(s) for s in row['spans']}
        local={tuple(s) for s in pred['local']['spans']}
        cky={tuple(s) for s in pred['cky']['spans']}
        summary.append({'index':index,'id':row['id'],'words':len(row['tokens']),
            'oov':sum(w.lower() not in vocab for w in row['tokens']),
            'gold':len(gold),'local_tp':len(gold&local),'cky_tp':len(gold&cky),
            'local_fp':len(local-gold),'local_fn':len(gold-local),
            'cky_fp':len(cky-gold),'cky_fn':len(gold-cky),
            'local_crossings':crossing_pairs(pred['local']['spans']),
            'local_f1':2*len(gold&local)/(len(gold)+len(local)),
            'cky_f1':2*len(gold&cky)/(len(gold)+len(cky))})
    short=[r for r in summary if r['words']<=12]
    error=max(short,key=lambda r:r['cky_fp']+r['cky_fn'])
    improvement=max(summary,key=lambda r:r['cky_f1']-r['local_f1'])
    harm=min(summary,key=lambda r:r['cky_f1']-r['local_f1'])
    crossing=max(summary,key=lambda r:len(r['local_crossings']))
    exact=next((r for r in summary if r['cky_fp']==r['cky_fn']==0),summary[0])
    label_counts=Counter(s[2] for row in data['train'] for s in row['spans'])
    by_length=[]
    for low,high in [(4,8),(9,12),(13,18)]:
        indices=[i for i,row in enumerate(data['test']) if low<=len(row['tokens'])<=high]
        chosen=[predictions[i] for i in indices]; gold_rows=[data['test'][i] for i in indices]
        by_length.append({'range':[low,high],'metrics':{f:score_predictions(chosen,gold_rows,f) for f in ['local','cky']}})
    result={'per_sentence':summary,'selected':{'error':error,'improvement':improvement,'harm':harm,'crossing':crossing,'exact':exact},
            'length_groups':by_length,'training_label_counts':dict(label_counts),
            'selection_rules':{'error':'largest FP+FN among test sentences <=12 words, first tie',
                'improvement':'largest CKY F1 minus local F1, first tie',
                'harm':'smallest CKY F1 minus local F1, first tie',
                'crossing':'most crossing local span pairs, first tie','exact':'first exact CKY tree'}}
    save_json('analysis.json',result)
    return result

def make_figures():
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors={'local':'#d48624','cky':'#24639a','gold':'#26836b','error':'#c5574b'}
    mechanics=json.loads((OUT/'chart-mechanics.json').read_text(encoding='utf-8'))
    actions=json.loads((OUT/'action-mechanics.json').read_text(encoding='utf-8'))
    training=json.loads((OUT/'training.json').read_text(encoding='utf-8'))
    analysis=json.loads((OUT/'analysis.json').read_text(encoding='utf-8'))
    predictions=json.loads((OUT/'final-test-predictions.json').read_text(encoding='utf-8'))
    data=json.loads((OUT/'dataset.json').read_text(encoding='utf-8'))
    assets=[]
    def finish(fig,name):
        stream=io.BytesIO()
        fig.savefig(stream,format='png',dpi=140,bbox_inches='tight',facecolor='white')
        stream.seek(0);im=Image.open(stream).convert('RGB')
        path=FIG/name;im.save(path,quality=93)
        assets.append({'path':path.relative_to(ROOT).as_posix(),'width':im.width,'height':im.height})
        plt.close(fig)
    def shape_text(x):
        if len(x)==1 and isinstance(x[0],int):return 'abcd'[x[0]]
        return '('+shape_text(x[0])+shape_text(x[1])+')'
    four=mechanics['four_word']
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),gridspec_kw={'width_ratios':[1,1.4]})
    chart=np.array(four['chart']['chart'])[:,1:]
    mask=np.array([[j<i for j in range(4)] for i in range(4)])
    image=axes[0].imshow(np.ma.masked_array(chart,mask),cmap='Blues',vmin=0,vmax=14)
    splits={(i,j):k for i,j,k in four['chart']['splits']}
    for i in range(4):
        for j in range(i+1,5):
            value=chart[i,j-1]
            label=f'{value:.0f}'+(f'\nk={splits[i,j]}' if (i,j) in splits else '')
            axes[0].text(j-1,i,label,ha='center',va='center',color='white' if value>=9 else '#15283a')
    axes[0].set(xticks=range(4),xticklabels=range(1,5),yticks=range(4),xlabel='Right boundary j',ylabel='Left boundary i',title='Best subtree scores: C[i,j]')
    rows=four['enumeration'];ys=np.arange(len(rows))
    axes[1].barh(ys,[x['score'] for x in rows],color=[colors['cky'] if x['score']==14 else colors['local'] if x['score']==8 else '#b4bec9' for x in rows])
    axes[1].set(yticks=ys,yticklabels=[shape_text(x['shape']) for x in rows],xlabel='Sum of span scores',title='All 5 binary trees for 4 words',xlim=(0,16))
    for y,row in enumerate(rows):axes[1].text(row['score']+.2,y,str(int(row['score'])),va='center')
    fig.suptitle('CKY chooses score 14; the local split heuristic chooses score 8',fontsize=13)
    fig.tight_layout();finish(fig,'01-chart-search.webp')

    h=mechanics['hinge'];gradient=[x for x in h['gradient'] if x[2]!=0]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4))
    axes[0].bar([f'[{i},{j})' for i,j,g in gradient],[g for i,j,g in gradient],color=[colors['error'] if g>0 else colors['gold'] for i,j,g in gradient])
    axes[0].axhline(0,color='#45515d',linewidth=.7)
    axes[0].set(title='Gradient of the structured hinge',ylabel='d loss / d span score',ylim=(-1.35,1.35))
    positions=np.arange(2)
    axes[1].bar(positions-.17,[8,14],width=.34,label='Before',color='#a4afbd')
    axes[1].bar(positions+.17,[8.5,13.5],width=.34,label='After one step',color=colors['cky'])
    axes[1].set(xticks=positions,xticklabels=['Gold tree','Loss-augmented rival'],ylabel='Unaugmented tree score',ylim=(0,16),title='Learning rate 0.25; margin cost stays 2')
    axes[1].legend()
    fig.suptitle('Hinge loss: 14 + 2 - 8 = 8; after the step: 13.5 + 2 - 8.5 = 7',fontsize=12)
    fig.tight_layout();finish(fig,'02-hinge-gradient.webp')

    trace=actions['topdown']['trace']
    fig,ax=plt.subplots(figsize=(12,5.6))
    rows=[[str(x['step']),x['action'],str(len(x['stack_after'])),' '.join(x['buffer_after']) or '(empty)'] for x in trace]
    table=ax.table(cellText=rows,colLabels=['Step','Action','Stack items after action','Buffer after action'],cellLoc='left',loc='center',colWidths=[.07,.22,.22,.49])
    table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,1.48)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('#d9e0e6')
        if r==0:cell.set_facecolor('#e6eef5');cell.set_text_props(weight='bold')
        elif c==1:cell.set_facecolor('#e9f3f0' if rows[r-1][1]=='REDUCE' else '#fff5e4' if rows[r-1][1].startswith('CREATE') else '#edf3f9')
    ax.axis('off');ax.set_title('13 actions build one tree; REDUCE replaces a subtree with one stack item',pad=20,fontsize=13)
    finish(fig,'03-action-trace.webp')

    history=training['history'];steps=[r['step'] for r in history]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4))
    axes[0].plot(steps[1:],[r['batch_loss'] for r in history[1:]],'o-',color=colors['cky'])
    axes[0].set(title='Loss of the recorded training batch',xlabel='Optimizer updates',ylabel='Mean cross entropy')
    for kind in ['local','cky']:
        axes[1].plot(steps,[100*r['dev'][kind]['f1'] for r in history],'o-',label=kind.upper(),color=colors[kind])
    axes[1].set(title=f'The same {len(data["dev"])} development sentences',xlabel='Optimizer updates',ylabel='Labeled span F1 (%)',ylim=(0,60));axes[1].legend()
    fig.suptitle(f'Fixed {training["config"]["updates"]} updates, {len(data["train"])} training sentences, {training["config"]["parameters"]:,} parameters',fontsize=13)
    fig.tight_layout();finish(fig,'04-training.webp')

    test=training['final']['test']
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4))
    x=np.arange(3)
    for offset,kind in [(-.18,'local'),(.18,'cky')]:
        values=[100*test[kind][key] for key in ['precision','recall','f1']]
        bars=axes[0].bar(x+offset,values,.36,label=kind.upper(),color=colors[kind])
        axes[0].bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    axes[0].set(xticks=x,xticklabels=['Precision','Recall','F1'],ylabel='Percent',ylim=(0,76),title=f'{test["cky"]["sentences"]} test sentences; identical saved logits');axes[0].legend()
    x=np.arange(3)
    for offset,kind in [(-.18,'local'),(.18,'cky')]:
        values=[test[kind]['true_positive'],test[kind]['predicted']-test[kind]['true_positive'],test[kind]['gold']-test[kind]['true_positive']]
        bars=axes[1].bar(x+offset,values,.36,label=kind.upper(),color=colors[kind])
        axes[1].bar_label(bars,padding=3,fontsize=9)
    axes[1].set(xticks=x,xticklabels=['Correct spans','False positives','Missed gold spans'],ylabel='Count',ylim=(0,600),title=f'Crossing pairs: {test["local"]["crossing_pairs"]} local, {test["cky"]["crossing_pairs"]} CKY')
    fig.tight_layout();finish(fig,'05-test-results.webp')

    def draw_tree(ax,tree,title):
        tokens=tree.leaves()
        def height(node):
            return 0 if isinstance(node,str) else 1+max(height(c) for c in node)
        def draw(node,start):
            if isinstance(node,str):
                ax.text(start,0,node,ha='center',va='top',fontsize=10)
                return start,0,start+1
            end=start+len(node.leaves());x=(start+end-1)/2;y=height(node)
            cursor=start
            for child in node:
                child_x,child_y,cursor=draw(child,cursor)
                ax.plot([x,child_x],[y-.10,child_y+.18],color='#657689',linewidth=1.25,zorder=1)
            ax.text(x,y,node.label(),ha='center',va='center',fontsize=10,
                    bbox=dict(boxstyle='round,pad=.18',fc='#edf4fa',ec='#8faac1'),zorder=2)
            return x,y,end
        draw(tree,0)
        ax.set(xlim=(-.7,len(tokens)-.3),ylim=(-.7,height(tree)+.7),title=title)
        ax.axis('off')
    fig,axes=plt.subplots(2,2,figsize=(15,8.8))
    for row,key in enumerate(['exact','error']):
        selected=analysis['selected'][key];pred=predictions[selected['index']]
        draw_tree(axes[row,0],Tree.fromstring(pred['gold_tree']),f'Gold: test index {selected["index"]}, {pred["id"]}')
        draw_tree(axes[row,1],Tree.fromstring(pred['cky']['tree']),f'CKY: labeled span F1 = {100*selected["cky_f1"]:.1f}%')
    fig.suptitle('Two actual held-out sentences; unary phrase nodes remain visible',fontsize=14)
    fig.tight_layout();finish(fig,'06-actual-trees.webp')

    selected=analysis['selected']['crossing'];pred=predictions[selected['index']]
    gold={tuple(s) for s in pred['gold_spans']}
    fig,axes=plt.subplots(1,2,figsize=(16,7),sharex=True)
    for ax,kind in zip(axes,['local','cky']):
        spans=sorted(pred[kind]['spans'],key=lambda s:(s[1]-s[0],s[0],s[2]))
        for y,(i,j,label) in enumerate(spans):
            color=colors['gold'] if (i,j,label) in gold else colors['error']
            ax.plot([i,j-1],[y,y],color=color,linewidth=3,marker='|',markersize=7)
            ax.text((i+j-1)/2,y+.16,label,ha='center',va='bottom',fontsize=8,color=color)
        ax.set(xticks=range(len(pred['tokens'])),xticklabels=pred['tokens'],yticks=[],
               ylim=(-.5,len(spans)+.4),xlim=(-.5,len(pred['tokens'])-.5),
               title=f'{kind.upper()}: {len(spans)} predicted spans')
        ax.tick_params(axis='x',labelrotation=65,labelsize=9)
        ax.grid(axis='x',alpha=.15)
    fig.suptitle(f'Test index {selected["index"]}: green = correct label and boundaries; red = false positive\nLocal crossing pairs = {len(selected["local_crossings"])}; CKY = 0',fontsize=13)
    fig.tight_layout();finish(fig,'07-crossing-spans.webp')

    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4))
    lengths=analysis['length_groups'];x=np.arange(len(lengths))
    for offset,kind in [(-.18,'local'),(.18,'cky')]:
        values=[100*r['metrics'][kind]['f1'] for r in lengths]
        bars=axes[0].bar(x+offset,values,.36,label=kind.upper(),color=colors[kind])
        axes[0].bar_label(bars,fmt='%.1f',padding=3)
    axes[0].set(xticks=x,xticklabels=[f'{r["range"][0]}-{r["range"][1]}\n(n={r["metrics"]["cky"]["sentences"]})' for r in lengths],
                xlabel='Cleaned sentence length',ylabel='Labeled span F1 (%)',ylim=(0,80),title='Test results by length');axes[0].legend()
    rows=analysis['per_sentence']
    axes[1].scatter([100*r['oov']/r['words'] for r in rows],[100*r['cky_f1'] for r in rows],s=30,alpha=.55,color=colors['cky'])
    for key in ['exact','error','harm']:
        row=analysis['selected'][key]
        axes[1].annotate(str(row['index']),(100*row['oov']/row['words'],100*row['cky_f1']),xytext=(4,6),textcoords='offset points',fontsize=9)
    axes[1].set(xlabel='Words mapped to UNK (%)',ylabel='CKY labeled span F1 (%)',title='One point per held-out sentence',ylim=(-4,108))
    fig.tight_layout();finish(fig,'08-length-oov.webp')
    save_json('figures.json',assets)
    return assets

def case_details():
    analysis=json.loads((OUT/'analysis.json').read_text(encoding='utf-8'))
    data=json.loads((OUT/'dataset.json').read_text(encoding='utf-8'))
    predictions=json.loads((OUT/'final-test-predictions.json').read_text(encoding='utf-8'))
    arrays=np.load(OUT/'final-test-logits.npz')
    details={}
    for name,selection in analysis['selected'].items():
        index=selection['index'];pred=predictions[index]
        logits=arrays[f'logits_{index:03d}']
        probabilities=np.exp(logits-logits.max(axis=1,keepdims=True));probabilities/=probabilities.sum(axis=1,keepdims=True)
        pairs=all_spans(len(pred['tokens']))
        local={tuple(x) for x in pred['local']['spans']};cky={tuple(x) for x in pred['cky']['spans']}
        table=[]
        gold={(i,j):label for i,j,label in pred['gold_spans']}
        for k,(i,j) in enumerate(pairs):
            label=int(logits[k].argmax())
            if label or (i,j) in gold or any(a==i and b==j for a,b,c in cky):
                table.append({'span':[i,j],'text':' '.join(pred['tokens'][i:j]),'gold':gold.get((i,j),'<NULL>'),
                    'top_label':data['labels'][label],'top_probability':float(probabilities[k,label]),
                    'null_probability':float(probabilities[k,0]),
                    'relative_top_score':float(logits[k,label]-logits[k,0]),
                    'selected_by_cky':[c for a,b,c in cky if (a,b)==(i,j)]})
        details[name]={'selection':selection,'tokens':pred['tokens'],'gold_tree':pred['gold_tree'],
            'cky_tree':pred['cky']['tree'],'removed_from_local':sorted(local-cky),'added_to_local':sorted(cky-local),'spans':table}
    save_json('case-details.json',details)
    return details

def collect_results():
    names=['config','training','analysis','chart-mechanics','action-mechanics','case-details','score-decomposition','figures']
    result={name:json.loads((OUT/(name+'.json')).read_text(encoding='utf-8')) for name in names}
    save_json('results.json',result)
    return result

def probability_decomposition():
    data=json.loads((OUT/'dataset.json').read_text(encoding='utf-8'))
    predictions=json.loads((OUT/'final-test-predictions.json').read_text(encoding='utf-8'))
    arrays=np.load(OUT/'final-test-logits.npz')
    label_id={x:i for i,x in enumerate(data['labels'])}
    results=[]
    for index in [10,15,23,42]:
        pred=predictions[index];n=len(pred['tokens']);pairs=all_spans(n)
        z=arrays[f'logits_{index:03d}'].astype(np.float64)
        logp=z-(z.max(axis=1,keepdims=True)+np.log(np.exp(z-z.max(axis=1,keepdims=True)).sum(axis=1,keepdims=True)))
        null_constant=float(logp[:,0].sum())
        local_joint=float(logp.max(axis=1).sum())
        selected={(i,j):label_id[label] for i,j,label in pred['cky']['spans']}
        ids=np.array([selected.get(pair,0) for pair in pairs])
        tree_joint=float(logp[np.arange(len(pairs)),ids].sum())
        relative=float((z[np.arange(len(pairs)),ids]-z[:,0]).sum())
        results.append({'test_index':index,'id':pred['id'],'null_constant':null_constant,
            'local_log_joint':local_joint,'cky_log_joint':tree_joint,
            'cky_relative_score':relative,'chart_score':pred['cky']['score'],
            'null_plus_relative':null_constant+relative,
            'difference':tree_joint-(null_constant+relative)})
    save_json('score-decomposition.json',results)
    return results

if __name__ == '__main__':
    dataset=prepare_data()
    chart_mechanics();action_mechanics()
    train_parser(dataset)
    analyze_saved_results();case_details();probability_decomposition();make_figures();collect_results()
