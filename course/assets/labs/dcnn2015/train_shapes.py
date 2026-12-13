"""Train four complete, small image classifiers for the DCNN2015 lessons.

Run: python train_shapes.py --out training --steps 800
Every split, batch, checkpoint, metric and first Adam update is saved.
"""
from __future__ import annotations
import argparse,copy,csv,json,time,platform,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from vision_core import sobel,phog,serializable

HERE=Path(__file__).resolve().parent
DEFAULT=dict(seed=20150522,side=24,per_class_train=192,per_class_valid=64,
    per_class_test=64,steps=800,batch_size=64,evaluation_every=20,
    channels=[8,16,16],threads=2,dtype='float64',
    learning_rates={'histogram':.02,'phog':.02,'cnn_gap':.003,'cnn_spp':.003},
    weight_decay=.0001,adam_betas=[.9,.999],adam_eps=1e-8,
    spp_levels=[1,2,3],foreground_pixels=80,training_intensity_augmentation=False)

def make_split(groups,side,seed,center_range=1.,contrast=False,foreground_pixels=80,intensity_augmentation=False):
    rng=np.random.default_rng(seed);aug_rng=np.random.default_rng(seed+1000000);images=[];labels=[];metadata=[]
    yy,xx=np.mgrid[:side,:side]
    for group in range(groups):
        cx=(side-1)/2+rng.uniform(-center_range,center_range)
        cy=(side-1)/2+rng.uniform(-center_range,center_range)
        theta=rng.uniform(-.12,.12);scale=rng.uniform(.9,1.1)
        x=xx-cx;y=yy-cy
        u=np.cos(theta)*x+np.sin(theta)*y;v=-np.sin(theta)*x+np.cos(theta)*y
        reach=4.8*scale
        penalty=3*np.maximum(np.maximum(abs(u),abs(v))-reach,0)
        distances=[np.minimum(abs(u),abs(v))+penalty,
            np.minimum(abs(u-v),abs(u+v))/np.sqrt(2)+penalty,
            abs(np.hypot(u,v)-4.7*scale),
            abs(np.maximum(abs(u),abs(v))-4.4*scale)]
        # The four classes in a group have exactly the same intensity multiset.
        foreground=.78+.04*rng.random(foreground_pixels)
        background=.10+.02*rng.random(side*side-foreground_pixels)
        gain=1.;offset=0.
        if contrast:gain=.3;offset=.3
        if intensity_augmentation:gain=aug_rng.uniform(.25,.75);offset=aug_rng.uniform(0,.35)
        foreground=offset+gain*foreground;background=offset+gain*background
        for label,dist in enumerate(distances):
            order=np.argsort(dist.ravel(),kind='stable')
            a=np.empty(side*side)
            a[order[:foreground_pixels]]=rng.permutation(foreground)
            a[order[foreground_pixels:]]=rng.permutation(background)
            images.append(a.reshape(1,side,side));labels.append(label)
            metadata.append({'group':group,'class':label,'center':[cx,cy],
                'theta_radians':theta,'scale':scale,'foreground_pixels':foreground_pixels,'intensity_gain':gain,'intensity_offset':offset})
    return np.asarray(images),np.asarray(labels,dtype=np.int64),metadata

def fixed_features(x,kind):
    if kind=='histogram':
        return np.asarray([np.histogram(a,bins=np.linspace(0,1,33))[0]/a.size for a in x])
    if kind=='phog':
        rows=[]
        for a in x:
            gx,gy,mag,angle=sobel(a[0])
            # One Sobel image, all magnitudes: new PHOG-style teaching baseline.
            rows.append(phog(mag,angle,bins=8,levels=2)[0])
        return np.asarray(rows)
    return x

class SmallCNN(nn.Module):
    def __init__(self,channels=(8,16,16),head='gap',levels=(1,2,3)):
        super().__init__()
        a,b,c=channels;self.head=head;self.levels=tuple(levels)
        self.conv1=nn.Conv2d(1,a,3,padding=1)
        self.conv2=nn.Conv2d(a,b,3,padding=1)
        self.conv3=nn.Conv2d(b,c,3,padding=1)
        self.classifier=nn.Conv2d(c,4,1) if head=='gap' else nn.Linear(c*sum(l*l for l in levels),4)
    def forward(self,x,return_features=False):
        f={}
        f['conv1_pre']=self.conv1(x);f['conv1']=F.relu(f['conv1_pre'])
        f['pool1']=F.max_pool2d(f['conv1'],2)
        f['conv2_pre']=self.conv2(f['pool1']);f['conv2']=F.relu(f['conv2_pre'])
        f['pool2']=F.max_pool2d(f['conv2'],2)
        f['conv3_pre']=self.conv3(f['pool2']);f['conv3']=F.relu(f['conv3_pre'])
        if self.head=='gap':
            f['class_maps']=self.classifier(f['conv3'])
            f['pooled']=f['class_maps'].mean((2,3));logits=f['pooled']
        else:
            f['pooled']=torch.cat([F.adaptive_max_pool2d(f['conv3'],(l,l)).flatten(1)
                                    for l in self.levels],1)
            logits=self.classifier(f['pooled'])
        return (logits,f) if return_features else logits

def create_model(name,config):
    if name=='histogram':return nn.Linear(32,4)
    if name=='phog':return nn.Linear(168,4)
    return SmallCNN(config['channels'],'gap' if name=='cnn_gap' else 'spp',config['spp_levels'])

def state_arrays(model):
    return {k:v.detach().cpu().numpy().copy()for k,v in model.state_dict().items()}

def load_arrays(model,arrays):
    model.load_state_dict({k:torch.as_tensor(v,dtype=torch.float64)for k,v in arrays.items()})

def predict(model,x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i+128])for i in range(0,len(x),128)]).numpy()

def metrics(logits,y):
    m=logits.max(1,keepdims=True)
    logsum=m[:,0]+np.log(np.exp(logits-m).sum(1))
    ce=float(np.mean(logsum-logits[np.arange(len(y)),y]))
    pred=np.argmax(logits,axis=1);conf=np.zeros((4,4),dtype=np.int64)
    np.add.at(conf,(y,pred),1)
    return {'cross_entropy':ce,'accuracy':float(np.mean(pred==y)),
        'per_class_accuracy':[float(np.mean(pred[y==k]==k))for k in range(4)],
        'confusion':conf.tolist(),'count':len(y)}

def run(out,config=None):
    cfg=copy.deepcopy(DEFAULT)
    if config:cfg.update(config)
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(cfg['threads']);torch.set_default_dtype(torch.float64)
    torch.manual_seed(cfg['seed'])
    assert cfg['batch_size']%4==0
    start=time.perf_counter();data={};meta={}
    specs=[
        ('train',cfg['per_class_train'],cfg['side'],cfg['seed']+1,1.,False),
        ('valid',cfg['per_class_valid'],cfg['side'],cfg['seed']+2,1.,False),
        ('test',cfg['per_class_test'],cfg['side'],cfg['seed']+3,1.,False),
        ('shift',cfg['per_class_test'],cfg['side'],cfg['seed']+4,4.,False),
        ('contrast',cfg['per_class_test'],cfg['side'],cfg['seed']+3,1.,True),
        ('larger',cfg['per_class_test'],cfg['side']+8,cfg['seed']+5,5.,False)]
    for split,g,side,seed,shift,contrast in specs:
        x,y,md=make_split(g,side,seed,shift,contrast,cfg['foreground_pixels'],split=='train' and cfg['training_intensity_augmentation'])
        data[split]=(x,y);meta[split]=dict(seed=seed,side=side,center_range=shift,
            contrast=contrast,groups=g,samples=md)
    np.savez_compressed(out/'data.npz',**{split+'_'+key:value for split,(x,y)in data.items()
                                        for key,value in [('x',x),('y',y)]})
    (out/'data-description.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    rng=np.random.default_rng(cfg['seed']+50)
    batches=[]
    for step in range(cfg['steps']):
        selected=rng.choice(cfg['per_class_train'],cfg['batch_size']//4,
                           replace=cfg['per_class_train']<cfg['batch_size']//4)
        batches.append(rng.permutation((selected[:,None]*4+np.arange(4)).ravel()))
    batches=np.asarray(batches,dtype=np.int64)
    np.savez_compressed(out/'batches.npz',indices=batches)
    cfg['selection']=f"Minimum valid cross-entropy at step0 and every {cfg['evaluation_every']} updates, including final step; earlier checkpoint retained on exact ties."
    cfg['classes']=['plus','cross','ring','square']
    cfg['environment']={'python':platform.python_version(),'torch':torch.__version__,
        'numpy':np.__version__,'platform':platform.platform(),'device':'cpu'}
    (out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    result={'config':cfg,'models':{},'splits':list(data)};all_history=[]
    for model_index,name in enumerate(['histogram','phog','cnn_gap','cnn_spp']):
        torch.manual_seed(cfg['seed']+100+model_index)
        model=create_model(name,cfg).double()
        x={s:torch.from_numpy(fixed_features(a,name if name in ['histogram','phog']else 'raw'))
           for s,(a,y)in data.items()}
        y={s:torch.from_numpy(b)for s,(a,b)in data.items()}
        feature_dir=out/'features';feature_dir.mkdir(exist_ok=True)
        if name in ['histogram','phog']:
            np.savez_compressed(feature_dir/(name+'.npz'),**{s:a.numpy()for s,a in x.items()})
        opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rates'][name],
            betas=tuple(cfg['adam_betas']),eps=cfg['adam_eps'],weight_decay=cfg['weight_decay'])
        checkpoint_dir=out/'checkpoints'/name;checkpoint_dir.mkdir(parents=True,exist_ok=True)
        best_value=float('inf');best_step=0;best_state=None;initial=state_arrays(model);history=[]
        def evaluate(step):
            nonlocal best_value,best_step,best_state
            tr=predict(model,x['train']);va=predict(model,x['valid'])
            row={'model':name,'step':step,
                'train_cross_entropy':metrics(tr,data['train'][1])['cross_entropy'],
                'train_accuracy':metrics(tr,data['train'][1])['accuracy'],
                'valid_cross_entropy':metrics(va,data['valid'][1])['cross_entropy'],
                'valid_accuracy':metrics(va,data['valid'][1])['accuracy']}
            history.append(row);all_history.append(row)
            params=state_arrays(model)
            np.savez_compressed(checkpoint_dir/f'step-{step:05d}.npz',**params)
            if row['valid_cross_entropy']<best_value:
                best_value=row['valid_cross_entropy'];best_step=step;best_state=params
        evaluate(0)
        first={}
        for step,idx in enumerate(batches,1):
            model.train();opt.zero_grad()
            logits=model(x['train'][idx]);loss=F.cross_entropy(logits,y['train'][idx])
            loss.backward()
            if step==1:
                first.update({'before__'+k:v for k,v in state_arrays(model).items()})
                first.update({'gradient__'+k:p.grad.detach().numpy().copy()for k,p in model.named_parameters()})
                first['batch_indices']=idx;first['logits_before']=logits.detach().numpy().copy()
                first['loss_before']=np.array(loss.item())
            opt.step()
            if step==1:
                first.update({'after__'+k:v for k,v in state_arrays(model).items()})
                for k,p in model.named_parameters():
                    first['adam_m__'+k]=opt.state[p]['exp_avg'].numpy().copy()
                    first['adam_v__'+k]=opt.state[p]['exp_avg_sq'].numpy().copy()
                np.savez_compressed(out/(name+'-first-update.npz'),**first)
            if step%cfg['evaluation_every']==0 or step==cfg['steps']:evaluate(step)
            if step%200==0:print(name,'step',step,'valid',history[-1]['valid_cross_entropy'],flush=True)
        last=state_arrays(model);state_results={}
        for label,params in [('initial',initial),('best',best_state),('last',last)]:
            load_arrays(model,params);predictions={};scores={}
            for split in data:
                logits=predict(model,x[split]);predictions[split]=logits
                scores[split]=metrics(logits,data[split][1])
            np.savez_compressed(out/(name+'-'+label+'-weights.npz'),**params)
            np.savez_compressed(out/(name+'-'+label+'-logits.npz'),**predictions)
            state_results[label]=scores
        load_arrays(model,best_state)
        if name.startswith('cnn'):
            model.eval();probe={}
            for split in data:
                if split=='train':continue
                xx=x[split][:8].clone().requires_grad_(True)
                zz,ff=model(xx,True)
                F.cross_entropy(zz,y[split][:8]).backward()
                probe.update({split+'__'+k:v.detach().numpy()for k,v in ff.items()})
                probe[split+'__logits']=zz.detach().numpy()
                probe[split+'__input_gradient']=xx.grad.numpy().copy()
                probe[split+'__labels']=y[split][:8].numpy()
                model.zero_grad()
            np.savez_compressed(out/(name+'-sample-features.npz'),**probe)
        result['models'][name]={'initialization_seed':cfg['seed']+100+model_index,
            'parameters':sum(p.numel()for p in model.parameters()),'best_step':best_step,
            'states':state_results,'history':history}
        print(name,'best',best_step,'test',state_results['best']['test'],'elapsed',time.perf_counter()-start,flush=True)
        (out/'results.json').write_text(json.dumps(serializable(result),ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'history.csv').open('w',encoding='utf-8',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(all_history[0]));writer.writeheader();writer.writerows(all_history)
    result['elapsed_seconds']=time.perf_counter()-start
    (out/'results.json').write_text(json.dumps(serializable(result),ensure_ascii=False,indent=2),encoding='utf-8')
    print('DONE',out,result['elapsed_seconds'],flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(HERE/'training'))
    p.add_argument('--steps',type=int)
    p.add_argument('--side',type=int)
    p.add_argument('--channels',nargs=3,type=int)
    p.add_argument('--config',type=str)
    a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text('utf-8'))if a.config else {}
    cfg.update({key:value for key,value in dict(steps=a.steps,side=a.side,channels=a.channels).items()if value is not None})
    run(a.out,cfg)
