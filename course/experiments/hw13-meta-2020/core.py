"""2020 HW13：task 抽樣、可微內層更新與各題的共用模型。"""
from pathlib import Path
from collections import OrderedDict
import json, math, time
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

class SineNet(nn.Module):
    def __init__(self):
        super().__init__(); self.hidden1=nn.Linear(1,40); self.hidden2=nn.Linear(40,40); self.out=nn.Linear(40,1)
    def forward(self,x,params=None):
        p=OrderedDict(self.named_parameters()) if params is None else params
        x=F.relu(F.linear(x,p['hidden1.weight'],p['hidden1.bias']))
        x=F.relu(F.linear(x,p['hidden2.weight'],p['hidden2.bias']))
        return F.linear(x,p['out.weight'],p['out.bias'])

class Classifier(nn.Module):
    def __init__(self,ways=5,width=64):
        super().__init__(); self.ways=ways;self.width=width
        for i in range(1,5):
            setattr(self,f'conv{i}',nn.Sequential(nn.Conv2d(1 if i==1 else width,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU(),nn.MaxPool2d(2)))
        self.logits=nn.Linear(width,ways)
    def forward(self,x,params=None):
        p=OrderedDict(self.named_parameters()) if params is None else params
        for i in range(1,5):
            x=F.conv2d(x,p[f'conv{i}.0.weight'],p[f'conv{i}.0.bias'],padding=1)
            # 原作業 functional_forward：每次使用目前這一批的統計。
            x=F.batch_norm(x,None,None,p[f'conv{i}.1.weight'],p[f'conv{i}.1.bias'],training=True)
            x=F.max_pool2d(F.relu(x),2)
        return F.linear(x.flatten(1),p['logits.weight'],p['logits.bias'])

def adapt(model,x,y,steps=1,lr=.4,first_order=False,optimizer='sgd',outer_grad=True,initial=None,eps=1e-8):
    """每個 task 各有 fast weights；AdaGrad 累加器也在 task 開始時歸零。"""
    p=OrderedDict(model.named_parameters()) if initial is None else initial
    sums=OrderedDict((k,torch.zeros_like(v)) for k,v in p.items())
    loss_fn=F.mse_loss if y.is_floating_point() else F.cross_entropy
    for _ in range(steps):
        loss=loss_fn(model(x,p),y)
        grads=torch.autograd.grad(loss,tuple(p.values()),create_graph=outer_grad and not first_order)
        if optimizer=='adagrad':
            sums=OrderedDict((k,sums[k]+g.square()) for k,g in zip(p,grads))
            # epsilon 放在根號內；零梯度座標的二階導數保持可計算。
            p=OrderedDict((k,v-lr*g/(sums[k]+eps).sqrt()) for (k,v),g in zip(p.items(),grads))
        else:p=OrderedDict((k,v-lr*g) for (k,v),g in zip(p.items(),grads))
        if not outer_grad:p=OrderedDict((k,v.detach().requires_grad_()) for k,v in p.items())
    return p

def image_classes(split_dir):
    return sorted(p for p in Path(split_dir).glob('*/character*') if p.is_dir())

def prepare_cache(split_dir,cache_path):
    """把原始28×28 PNG集中存一次，訓練時不必反覆開啟小檔案。"""
    dirs=image_classes(split_dir);cache_path=Path(cache_path);cache_path.parent.mkdir(parents=True,exist_ok=True)
    arrays=[];names=[];files=[]
    for i,d in enumerate(dirs):
        images=sorted(p for p in d.glob('*.png') if not p.name.startswith('._'))
        assert len(images)==20,(d,len(images))
        row=[]
        for p in images:
            with Image.open(p) as im:
                a=np.asarray(im.convert('L'));assert a.shape==(28,28),(p,a.shape);row.append(a.copy())
        arrays.append(np.stack(row));names.append(d.relative_to(split_dir).as_posix());files.append([p.name for p in images])
        if (i+1)%1000==0:print('loaded classes',i+1,flush=True)
    np.savez_compressed(cache_path,images=np.stack(arrays),classes=np.array(names),files=np.array(files))
    print('cache',str(cache_path),len(arrays),flush=True)
    return {'path':str(cache_path),'classes':len(arrays),'images':len(arrays)*20}

class EpisodeBank:
    def __init__(self,cache,indices=None):
        z=np.load(cache);self.images=z['images'];self.names=z['classes'].tolist();self.files=z['files'].tolist()
        self.indices=np.arange(len(self.images)) if indices is None else np.asarray(indices)
    def sample(self,rng,ways=5,shots=1,queries=1,device='cpu',record=False,classes=None):
        classes=rng.choice(self.indices,ways,replace=False) if classes is None else classes
        support=[];query=[];details=[]
        for c in classes:
            ix=rng.choice(20,shots+queries,replace=False)
            support.extend(self.images[c,ix[:shots]]);query.extend(self.images[c,ix[shots:]])
            if record:details.append({'class':self.names[c],'support':[self.files[c][j] for j in ix[:shots]],'query':[self.files[c][j] for j in ix[shots:]]})
        sx=torch.from_numpy(np.stack(support)).unsqueeze(1).float().div(255).to(device)
        qx=torch.from_numpy(np.stack(query)).unsqueeze(1).float().div(255).to(device)
        sy=torch.arange(ways,device=device).repeat_interleave(shots);qy=torch.arange(ways,device=device).repeat_interleave(queries)
        return sx,sy,qx,qy,details

def evaluate(model,bank,tasks=120,seed=72013,inner_steps=3,inner_lr=.4,inner_optimizer='sgd',device='cpu',keep_rows=False,ordered_classes=True):
    rng=np.random.default_rng(seed);order=rng.permutation(bank.indices) if ordered_classes else None
    if ordered_classes: assert tasks*5<=len(order), (tasks,len(order))
    correct=0;n=0;loss_sum=0.;task_accuracies=[];rows=[]
    for task_id in range(tasks):
        sx,sy,qx,qy,detail=bank.sample(rng,device=device,record=keep_rows,classes=order[task_id*5:(task_id+1)*5] if ordered_classes else None)
        p=adapt(model,sx,sy,steps=inner_steps,lr=inner_lr,optimizer=inner_optimizer,outer_grad=False)
        with torch.no_grad():
            logits=model(qx,p);pred=logits.argmax(1);count=int((pred==qy).sum());correct+=count;n+=len(qy)
            loss_sum+=float(F.cross_entropy(logits,qy));task_accuracies.append(count/len(qy))
            if keep_rows:
                for j in range(len(qy)):
                    rows.append({'task':task_id,'class':detail[j]['class'],'support_file':detail[j]['support'][0],'query_file':detail[j]['query'][0],'true':int(qy[j]),'prediction':int(pred[j])})
    return {'tasks':tasks,'queries':n,'correct':correct,'accuracy':correct/n,'mean_task_loss':loss_sum/tasks,'task_accuracy_std':float(np.std(task_accuracies,ddof=1)) if tasks>1 else None,'task_accuracy_se':float(np.std(task_accuracies,ddof=1)/np.sqrt(tasks)) if tasks>1 else None,'seed':seed,'inner_steps':inner_steps,'inner_lr':inner_lr,'inner_optimizer':inner_optimizer,'class_sampling':'one permutation without replacement' if ordered_classes else 'independent episodes','predictions':rows}

CONFIGS={
 'maml':{'first_order':False,'steps':1,'inner_optimizer':'sgd','inner_lr':.4},
 'fomaml':{'first_order':True,'steps':1,'inner_optimizer':'sgd','inner_lr':.4},
 'maml5':{'first_order':False,'steps':5,'inner_optimizer':'sgd','inner_lr':.4},
 'adagrad5':{'first_order':False,'steps':5,'inner_optimizer':'adagrad','inner_lr':.1},
 'cosine':{'first_order':False,'steps':1,'inner_optimizer':'sgd','inner_lr':.4},
 'reptile':{'first_order':True,'steps':5,'inner_optimizer':'sgd','inner_lr':.4}}

def train_classification(variant,train_bank,val_bank,output,updates=400,meta_batch=8,width=64,seed=202013,device='cpu',eval_every=50,eval_tasks=80):
    config=dict(CONFIGS[variant]);torch.manual_seed(seed);model=Classifier(width=width).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.001);rng=np.random.default_rng(seed+1);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    history=[];start=time.perf_counter()
    eval_steps=config['steps'] if config['steps']>1 else 3
    initial=evaluate(model,val_bank,tasks=eval_tasks,seed=62013,inner_steps=eval_steps,inner_lr=config['inner_lr'],inner_optimizer=config['inner_optimizer'],device=device)
    class_order=rng.permutation(train_bank.indices);class_cursor=0
    history.append({'update':0,'validation_accuracy':initial['accuracy'],'validation_correct':initial['correct'],'queries':initial['queries'],'training_query_accuracy':None,'outer_lr':(.1 if variant=='reptile' else .001)})
    for step in range(1,updates+1):
        outer_lr=.001
        if variant=='cosine':outer_lr=.00001+.5*(.001-.00001)*(1+math.cos(math.pi*(step-1)/max(1,updates-1)))
        for group in opt.param_groups:group['lr']=outer_lr
        opt.zero_grad(set_to_none=True);train_correct=0;train_n=0;loss_sum=0.
        if variant=='reptile':
            deltas=OrderedDict((n,torch.zeros_like(p)) for n,p in model.named_parameters())
        for task in range(meta_batch):
            if class_cursor+5>len(class_order): class_order=rng.permutation(train_bank.indices);class_cursor=0
            selected=class_order[class_cursor:class_cursor+5];class_cursor+=5
            sx,sy,qx,qy,_=train_bank.sample(rng,device=device,classes=selected)
            if variant=='reptile':
                p=OrderedDict((k,v.detach().clone().requires_grad_()) for k,v in model.named_parameters())
                # 同一訓練task的兩組樣本交替做五次更新；測試task仍只有一張support/類。
                for inner in range(config['steps']):
                    ix,iy=(sx,sy) if inner%2==0 else (qx,qy)
                    p=adapt(model,ix,iy,steps=1,lr=config['inner_lr'],outer_grad=False,initial=p)
                with torch.no_grad():
                    for k,v in model.named_parameters():deltas[k].add_((p[k]-v)/meta_batch)
            else:
                p=adapt(model,sx,sy,steps=config['steps'],lr=config['inner_lr'],first_order=config['first_order'],optimizer=config['inner_optimizer'])
                logits=model(qx,p);loss=F.cross_entropy(logits,qy);(loss/meta_batch).backward()
                train_correct+=int((logits.detach().argmax(1)==qy).sum());train_n+=len(qy);loss_sum+=float(loss.detach())
        if variant=='reptile':
            outer_lr=.1*(1-(step-1)/max(1,updates))
            with torch.no_grad():
                for k,v in model.named_parameters():v.add_(outer_lr*deltas[k])
        else:opt.step()
        if step%eval_every==0 or step==updates:
            metrics=evaluate(model,val_bank,tasks=eval_tasks,seed=62013,inner_steps=eval_steps,inner_lr=config['inner_lr'],inner_optimizer=config['inner_optimizer'],device=device)
            row={'update':step,'validation_accuracy':metrics['accuracy'],'validation_correct':metrics['correct'],'queries':metrics['queries'],'training_query_accuracy':train_correct/train_n if train_n else None,'training_query_loss':loss_sum/meta_batch if train_n else None,'outer_lr':outer_lr,'elapsed_seconds':time.perf_counter()-start};history.append(row)
            print(variant,json.dumps(row),flush=True)
            torch.save({'state_dict':model.state_dict(),'width':width,'variant':variant,'config':config,'updates':step,'meta_batch':meta_batch,'seed':seed},output/'model.bin')
            (output/'history.json').write_text(json.dumps(history,indent=2)+'\n',encoding='utf-8')
    summary={'variant':variant,'config':config,'updates':updates,'meta_batch':meta_batch,'task_exposures':updates*meta_batch,'width':width,'seed':seed,'device':device,'elapsed_seconds':time.perf_counter()-start,'validation_history':history}
    (output/'training.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return model,summary
