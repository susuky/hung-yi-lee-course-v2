r"""ML2022 HW2：原始 LibriPhone 小批資料、上下文與報告實驗。
從專案目錄執行：
.qa\torch-env\Scripts\python.exe experiments/phoneme2022_context_examples.py
"""
from pathlib import Path
import ast
import copy
import csv
import io
import json
import math
import random
import time
import zipfile
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/output/phoneme2022-context'
DATA = ROOT / 'sources/data/ml2022-hw02-mini'
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)

def official_helpers():
    nb = json.loads((ROOT / 'sources/code/ml2022-hw02.ipynb').read_text(encoding='utf-8'))
    namespace = {'torch': torch}
    tree = ast.parse(''.join(nb['cells'][7]['source']))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('shift', 'concat_feat')]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'HW02.ipynb cell 7', 'exec'), namespace)
    exec(compile(''.join(nb['cells'][11]['source']), 'HW02.ipynb cell 11', 'exec'), namespace)
    return namespace

def context_by_index(x, n):
    half = n // 2
    offsets = torch.arange(-half, half + 1)
    rows = (torch.arange(len(x))[:, None] + offsets).clamp(0, len(x) - 1)
    return x[rows].flatten(1)

def count_parameters(input_dim, hidden_layers, hidden_dim, output_dim=41):
    return ((input_dim + 1) * hidden_dim
            + hidden_layers * (hidden_dim + 1) * hidden_dim
            + (hidden_dim + 1) * output_dim)

def load_selected():
    manifest = json.loads((ROOT / 'sources/notes/morning-phoneme-data-20261111.json').read_text(encoding='utf-8'))
    labels = {}
    for line in (DATA / 'train_labels.txt').read_text().splitlines():
        row = line.split()
        labels[row[0]] = torch.tensor([int(v) for v in row[1:]], dtype=torch.long)
    selected = {}
    for split, ids in manifest['selected'].items():
        folder = 'test' if split == 'test' else 'train'
        selected[split] = []
        for name in ids:
            x = torch.load(DATA / 'feat' / folder / (name + '.pt'), map_location='cpu', weights_only=True)
            y = None if split == 'test' else labels[name]
            if y is not None:
                assert len(x) == len(y)
            selected[split].append((name, x, y))
    return manifest, selected

@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    total, correct = 0., 0
    for start in range(0, len(y), 512):
        logits = model(x[start:start+512])
        target = y[start:start+512]
        total += nn.functional.cross_entropy(logits, target, reduction='sum').item()
        correct += (logits.argmax(1) == target).sum().item()
    return {'frames':len(y), 'loss':total/len(y), 'accuracy':correct/len(y)}

def run():
    started = time.monotonic()
    helper = official_helpers()
    manifest, data = load_selected()
    sources = []
    for split, records in data.items():
        for name, x, y in records:
            sources.append({'split':split, 'utterance':name, 'shape':list(x.shape), 'dtype':str(x.dtype),
                            'labels':len(y) if y is not None else None,
                            'first_6_features':x[0,:6].tolist(),
                            'first_12_labels':y[:12].tolist() if y is not None else None})
    toy = torch.arange(4, dtype=torch.float32).reshape(-1,1)
    toy_context = helper['concat_feat'](toy,3)
    assert torch.equal(toy_context, context_by_index(toy,3))
    agree = []
    for split, records in data.items():
        for name, x, y in records:
            for n in [1,3,5,11]:
                actual = helper['concat_feat'](x,n)
                expected = context_by_index(x,n)
                assert torch.equal(actual, expected)
                agree.append({'utterance':name,'n':n,'shape':list(actual.shape)})
    a = torch.tensor([[0.],[1.]])
    b = torch.tensor([[10.],[11.]])
    joined = helper['concat_feat'](torch.cat([a,b]),3)
    separate = torch.cat([helper['concat_feat'](a,3),helper['concat_feat'](b,3)])
    view = torch.empty(10,39)[:4]
    memory = {'toy_visible_bytes':view.numel()*view.element_size(), 'toy_storage_bytes':view.untyped_storage().nbytes(),
              'preallocated':[{ 'n':n, 'bytes':3000000*39*n*4, 'GiB':3000000*39*n*4/2**30}
                              for n in [1,5,11]],
              'all_labeled_frames_n11_bytes':2644158*39*11*4,
              'all_labeled_frames_n11_GiB':2644158*39*11*4/2**30}
    counts = []
    for n in [1,11]:
        for h,w in [(1,256),(6,1024),(2,1700),(6,64),(2,86)]:
            model = helper['Classifier'](39*n,hidden_layers=h,hidden_dim=w)
            actual = sum(p.numel() for p in model.parameters())
            assert actual == count_parameters(39*n,h,w)
            counts.append({'n':n,'hidden_layers_argument':h,'actual_hidden_blocks':h+1,
                           'hidden_dim':w,'parameters':actual})
    matrices = {}
    for n in [1,11]:
        matrices[n] = {}
        for split in ['train','validation']:
            matrices[n][split] = (
                torch.cat([helper['concat_feat'](x,n) for _,x,_ in data[split]]),
                torch.cat([y for _,_,y in data[split]])
            )
    ntrain = len(matrices[11]['train'][1])
    sampling_generator = torch.Generator().manual_seed(20261111)
    batches = [torch.randint(ntrain,(256,),generator=sampling_generator) for _ in range(80)]
    configs = [
        ('single-frame',1,2,86,0.0),
        ('context-shallow',11,2,86,0.0),
        ('context-deep',11,6,64,0.0),
        ('dropout-025',11,2,86,0.25),
        ('dropout-050',11,2,86,0.50),
        ('dropout-075',11,2,86,0.75),
    ]
    runs = []
    selected_model = None
    for label,n,h,w,p in configs:
        torch.manual_seed(20261111)
        model = helper['Classifier'](39*n,hidden_layers=h,hidden_dim=w)
        if p:
            for layer in model.fc:
                if isinstance(layer,helper['BasicBlock']):
                    layer.block.append(nn.Dropout(p))
        optimizer = torch.optim.AdamW(model.parameters(),lr=0.001)
        x,y = matrices[n]['train']
        vx,vy = matrices[n]['validation']
        history = []
        before = model.fc[0].block[0].weight.detach().clone()
        for step,indices in enumerate(batches,1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices])
            loss = nn.functional.cross_entropy(logits,y[indices])
            loss.backward()
            optimizer.step()
            if step in [20,40,60,80]:
                history.append({'step':step, 'train_eval':evaluate(model,x,y),
                                'validation':evaluate(model,vx,vy)})
        entry = {'name':label,'n':n,'hidden_layers_argument':h,'hidden_dim':w,'dropout':p,
                 'parameters':sum(v.numel() for v in model.parameters()),
                 'steps':len(batches),'batch_size':256,'optimizer':'AdamW','learning_rate':0.001,
                 'seed':20261111,'history':history,
                 'first_weight_max_change':(model.fc[0].block[0].weight.detach()-before).abs().max().item()}
        runs.append(entry)
        print('RUN',label,json.dumps(history[-1]),flush=True)
        if label == 'context-shallow':
            selected_model = copy.deepcopy(model).eval()
    check_x = matrices[11]['validation'][0][:8]
    torch.save(selected_model.state_dict(),OUT/'context-shallow.pt')
    reloaded = helper['Classifier'](429,hidden_layers=2,hidden_dim=86)
    reloaded.load_state_dict(torch.load(OUT/'context-shallow.pt',map_location='cpu',weights_only=True))
    reloaded.eval()
    with torch.no_grad():
        reload_error=(selected_model(check_x)-reloaded(check_x)).abs().max().item()
    csv_rows=[]
    boundaries=[]
    with torch.no_grad():
        for name,x,_ in data['test']:
            begin=len(csv_rows)
            pred=selected_model(helper['concat_feat'](x,11)).argmax(1).tolist()
            csv_rows.extend(pred)
            boundaries.append({'utterance':name,'frames':len(x),'Id_start':begin,'Id_stop_exclusive':len(csv_rows)})
    with (OUT/'prediction-mini.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['Id','Class']);w.writerows(enumerate(csv_rows))
    sequence_x=[data['train'][0][1],data['train'][1][1]]
    sequence_y=[data['train'][0][2],data['train'][1][2]]
    lengths=torch.tensor([len(x) for x in sequence_x])
    padded_x=pad_sequence(sequence_x,batch_first=True)
    padded_y=pad_sequence(sequence_y,batch_first=True,padding_value=-100)
    torch.manual_seed(20261111)
    gru=nn.GRU(39,16,batch_first=True,bidirectional=True)
    head=nn.Linear(32,41)
    packed=pack_padded_sequence(padded_x,lengths.cpu(),batch_first=True,enforce_sorted=False)
    hidden,_=gru(packed)
    features,_=pad_packed_sequence(hidden,batch_first=True)
    logits=head(features)
    sequence_loss=nn.functional.cross_entropy(logits.flatten(0,1),padded_y.flatten(),ignore_index=-100)
    sequence_loss.backward()
    valid=padded_y.ne(-100)
    explicit=nn.functional.cross_entropy(logits.detach()[valid],padded_y[valid])
    assert torch.allclose(sequence_loss.detach(),explicit)
    with torch.no_grad():
        solo,_=gru(sequence_x[0].unsqueeze(0))
        same_sequence_error=(head(solo)[0]-logits[0,:lengths[0]]).abs().max().item()
    sequence={'lengths':lengths.tolist(),'padded_input_shape':list(padded_x.shape),
              'logits_shape':list(logits.shape),'real_frames':int(valid.sum()),
              'padded_positions':int((~valid).sum()),'loss_ignore_index':sequence_loss.item(),
              'loss_explicit_mask':explicit.item(),'solo_batch_max_difference':same_sequence_error,
              'gru_weight_gradient_norm':gru.weight_ih_l0.grad.norm().item()}
    fulltest_count=0
    with zipfile.ZipFile(ROOT/'.qa/morning-phoneme-libriphone.zip') as archive:
        for name in (DATA/'test_split.txt').read_text().splitlines():
            x=torch.load(io.BytesIO(archive.read('libriphone/feat/test/'+name+'.pt')),
                         map_location='cpu',weights_only=True)
            fulltest_count+=len(x)
    dropout_demo={}
    ones=torch.ones(2000)
    for p in [.25,.5,.75]:
        torch.manual_seed(42)
        layer=nn.Dropout(p)
        train=layer(ones)
        layer.eval()
        dropout_demo[str(p)]={'train_nonzero_values':train.unique().tolist(),
                              'zero_count':int((train==0).sum()),
                              'eval_unique_values':layer(ones).unique().tolist()}
    result={'runtime':{'torch':torch.__version__,'device':'CPU','threads':torch.get_num_threads()},
            'source_notebook':'sources/code/ml2022-hw02.ipynb','executed_cells':[7,11],
            'source_data':manifest,'data_observations':sources,
            'context':{'toy_source':toy.flatten().tolist(),'toy_n3':toy_context.tolist(),
                       'joined_boundary':joined.tolist(),'separate_boundary':separate.tolist(),
                       'official_indexed_equality_cases':len(agree)},
            'memory':memory,'parameter_counts':counts,'runs':runs,
            'checkpoint_logit_max_difference':reload_error,'csv':{'path':'prediction-mini.csv','rows':len(csv_rows),'boundaries':boundaries,
                                                                  'full_official_test_rows':fulltest_count},
            'sequence':sequence,'dropout':dropout_demo,
            'elapsed_seconds':time.monotonic()-started}
    (OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'result':str(OUT/'results.json'),'full_test_frames':fulltest_count,
                      'mini_test_frames':len(csv_rows),'sequence':sequence,
                      'elapsed_seconds':result['elapsed_seconds']},ensure_ascii=False),flush=True)

if __name__ == '__main__':
    run()
