"""Measured versions of the 2017 lecture's memorization and distillation examples."""
from pathlib import Path
import argparse, copy, json, shutil, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
DATA=ROOT/'data'
SEED=20171122
torch.set_num_threads(2)

def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def make_model(width=256,depth=2):
    layers=[];incoming=64
    for _ in range(depth):
        layers.extend([nn.Linear(incoming,width),nn.ReLU()]);incoming=width
    layers.append(nn.Linear(incoming,10))
    return nn.Sequential(*layers)

def accuracy(logits,y):
    return float((logits.argmax(1)==y).double().mean())

def evaluate(model,x,y,indices):
    model.eval()
    with torch.no_grad():
        logits=model(x[indices])
        return {'count':len(indices),'correct':int((logits.argmax(1)==y[indices]).sum()),
                'accuracy':accuracy(logits,y[indices]),'cross_entropy':float(F.cross_entropy(logits,y[indices])),
                'predictions':logits.argmax(1).tolist()}

def estimated_csr(model,x,radius=.1,steps=15,restarts=2,seed=9001,step_size=.02):
    """Bounded input search for a change from the model's original predicted label."""
    model.eval()
    with torch.no_grad():original=model(x).argmax(1)
    rng=torch.Generator().manual_seed(seed)
    found=torch.zeros(len(x),dtype=torch.bool)
    witness=x.clone()
    for restart in range(restarts):
        point=(x+torch.rand(x.shape,generator=rng)*2*radius-radius).clamp(0,1)
        for step in range(steps+1):
            with torch.no_grad():changed=model(point).argmax(1)!=original
            new=changed&~found;witness[new]=point[new];found|=changed
            if step==steps:break
            point.requires_grad_(True)
            loss=F.cross_entropy(model(point),original)
            gradient=torch.autograd.grad(loss,point)[0]
            point=(point.detach()+step_size*gradient.sign()).maximum(x-radius).minimum(x+radius).clamp(0,1)
    distances=(witness-x).abs().amax(1)
    return {'found':int(found.sum()),'total':len(x),'ratio':float(found.double().mean()),
            'radius':radius,'step_size':step_size,'steps':steps,'random_starts':restarts,
            'max_witness_linf':float(distances.max())},witness.numpy(),found.numpy(),original.numpy()

def train_one(name,x_np,y_np,split,epochs=200,seed=SEED,csr=False,width=256,depth=2,teacher_logits=None,objective='hard'):
    torch.manual_seed(seed)
    model=make_model(width,depth)
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    x=torch.from_numpy(np.asarray(x_np,dtype=np.float32))
    y=torch.from_numpy(np.asarray(y_np,dtype=np.int64))
    train=torch.from_numpy(split['train']);dev=torch.from_numpy(split['dev'])
    order_rng=torch.Generator().manual_seed(seed+1)
    teacher=torch.from_numpy(teacher_logits) if teacher_logits is not None else None
    history=[];best_key=None;best_state=None;best_epoch=None;best_dev=None
    csr_trace=[];last_witness=None
    moments={0,1,2,5,10,20,40,80,120,160,epochs}
    begin=time.perf_counter()
    for epoch in range(epochs+1):
        if epoch:
            model.train();order=train[torch.randperm(len(train),generator=order_rng)]
            total_loss=0.
            for start in range(0,len(order),100):
                batch=order[start:start+100];logits=model(x[batch])
                if objective=='hard':loss=F.cross_entropy(logits,y[batch])
                elif objective=='soft_T1':
                    targets=F.softmax(teacher[batch],dim=1)
                    loss=-(targets*F.log_softmax(logits,dim=1)).sum(1).mean()
                elif objective=='distill_T3':
                    targets=F.softmax(teacher[batch]/3,dim=1)
                    soft=F.kl_div(F.log_softmax(logits/3,dim=1),targets,reduction='batchmean')
                    loss=.8*9*soft+.2*F.cross_entropy(logits,y[batch])
                elif objective=='logit_L2':
                    loss=.5*(logits-teacher[batch]).square().sum(1).mean()
                else:raise ValueError(objective)
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
                total_loss+=float(loss.detach())*len(batch)
        train_eval=evaluate(model,x,y,train);dev_eval=evaluate(model,x,y,dev)
        row={'epoch':epoch,'updates':epoch*((len(train)+99)//100),
             'train_accuracy':train_eval['accuracy'],'train_ce':train_eval['cross_entropy'],
             'dev_accuracy':dev_eval['accuracy'],'dev_ce':dev_eval['cross_entropy']}
        if epoch:row['training_objective']=total_loss/len(train)
        history.append(row)
        key=(-dev_eval['accuracy'],dev_eval['cross_entropy'])
        if epoch and (best_key is None or key<best_key):
            best_key=key;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch;best_dev=dev_eval
        if csr and epoch in moments:
            small=x[dev[:128]]
            record,witness,found,labels=estimated_csr(model,small)
            record['epoch']=epoch;csr_trace.append(record)
            if epoch==epochs:last_witness={'x':small.numpy(),'witness':witness,'found':found,'base_prediction':labels,'dev_indices':dev[:128].numpy()}
        if epoch and epoch%50==0:
            print(json.dumps({'run':name,'epoch':epoch,'train_accuracy':row['train_accuracy'],'dev_accuracy':row['dev_accuracy']},ensure_ascii=False),flush=True)
    folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),folder/'final.pt');torch.save(best_state,folder/'best-dev.pt')
    final={part:evaluate(model,x,y,torch.from_numpy(split[part])) for part in ('train','dev','test')}
    model.load_state_dict(best_state)
    selected={part:evaluate(model,x,y,torch.from_numpy(split[part])) for part in ('train','dev','test')}
    if last_witness is not None:np.savez_compressed(folder/'csr-final.npz',**last_witness)
    result={'name':name,'seed':seed,'epochs':epochs,'batch_size':100,'updates':epochs*((len(train)+99)//100),
            'width':width,'depth':depth,'parameter_count':sum(p.numel() for p in model.parameters()),
            'optimizer':'Adam','learning_rate':.003,'objective':objective,'history':history,
            'selected_epoch':best_epoch,'selection':'maximum dev accuracy, then minimum dev hard-label CE',
            'final':final,'selected':selected,'csr':csr_trace,'elapsed_seconds':time.perf_counter()-begin}
    write_json(folder/'result.json',result)
    return result,model

def prepare_data():
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    data=np.load(DATA/'digits-split.npz')
    return data['x'],data['y'],{part:data[part] for part in ('train','dev','test')}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=200)
    parser.add_argument('--group',choices=['all','memorization','distillation'],default='all')
    args=parser.parse_args()
    x,y,split=prepare_data();rng=np.random.default_rng(SEED+100)
    perm=rng.permutation(64)
    per_image=np.stack([rng.permutation(64) for _ in x])
    gaussian=rng.normal(float(x[split['train']].mean()),float(x[split['train']].std()),x.shape).astype(np.float32)
    random_y=rng.integers(0,10,len(y),dtype=np.int64)
    transformed={'clean':x,'shared_pixel_permutation':x[:,perm],'per_image_pixel_permutation':np.take_along_axis(x,per_image,axis=1),'gaussian_inputs':gaussian,'random_labels':x}
    np.savez_compressed(DATA/'transformations.npz',shared_permutation=perm,per_image_permutation=per_image,gaussian=gaussian,random_y=random_y)
    manifest={'data_source':'scikit-learn load_digits, original UCI/NIST 8x8 digits','data_split':{k:len(v) for k,v in split.items()},
              'pixels':'Original pixels /16; Gaussian uses training-set global mean/std and is not clipped.',
              'epochs':args.epochs,'memorization':{},'noise':{},'distillation':{}}
    if args.group in ['all','memorization']:
        for name,xx in transformed.items():
            yy=random_y if name=='random_labels' else y
            result,_=train_one(name,xx,yy,split,epochs=args.epochs,csr=name=='clean')
            manifest['memorization'][name]={'path':str((OUT/name/'result.json').relative_to(ROOT)),
                'final_train_accuracy':result['final']['train']['accuracy'],'final_test_accuracy':result['final']['test']['accuracy']}
            if name=='clean':manifest['noise']['0.0']={'run':name,'requested_replacement_rate':0.,'selected_for_replacement':0,'actual_changed_labels':0,'actual_changed_rate':0.}
            write_json(OUT/'manifest-memorization.json',manifest)
        replacements=rng.integers(0,10,len(split['train']),dtype=np.int64)
        uniform=rng.random(len(split['train']))
        noise_records={}
        for rate in [.2,.4,.6,.8]:
            mask=uniform<rate;yy=y.copy();indices=split['train'][mask];yy[indices]=replacements[mask]
            changed=int(np.count_nonzero(yy[split['train']]!=y[split['train']]))
            name='noise-'+str(rate)
            noise_records[name]=yy
            result,_=train_one(name,x,yy,split,epochs=args.epochs,csr=True)
            # Evaluate true training labels with the same final and selected weights.
            model=make_model();tx=torch.from_numpy(x);ty=torch.from_numpy(y)
            truth={}
            for phase,file in [('final','final.pt'),('selected','best-dev.pt')]:
                model.load_state_dict(torch.load(OUT/name/file,weights_only=True,map_location='cpu'))
                truth[phase]=evaluate(model,tx,ty,torch.from_numpy(split['train']))
            result['true_training_labels']=truth;write_json(OUT/name/'result.json',result)
            manifest['noise'][str(rate)]={'run':name,'requested_replacement_rate':rate,'selected_for_replacement':int(mask.sum()),
                'actual_changed_labels':changed,'actual_changed_rate':changed/len(split['train']),'final_train_accuracy':result['final']['train']['accuracy'],
                'final_test_accuracy':result['final']['test']['accuracy'],'selected_test_accuracy':result['selected']['test']['accuracy']}
            write_json(OUT/'manifest-memorization.json',manifest)
        np.savez_compressed(DATA/'noise-labels.npz',uniform=uniform,replacements=replacements,**noise_records)
    if args.group in ['all','distillation']:
        for seed in [SEED+200,SEED+201,SEED+202]:
            teacher_name='teacher-'+str(seed)
            teacher_result,teacher=train_one(teacher_name,x,y,split,epochs=args.epochs,seed=seed)
            with torch.no_grad():targets=teacher(torch.from_numpy(x)).numpy()
            # Only training-set rows are used as student targets; dev/test labels select and evaluate.
            np.save(OUT/teacher_name/'teacher-logits.npy',targets)
            row={'teacher':{'run':teacher_name,'selected_epoch':teacher_result['selected_epoch'],'test_accuracy':teacher_result['selected']['test']['accuracy']},'students':{}}
            for objective in ['hard','soft_T1','distill_T3','logit_L2']:
                name='student-'+str(seed)+'-'+objective
                result,_=train_one(name,x,y,split,epochs=args.epochs,seed=seed+1000,width=64,depth=1,
                                   teacher_logits=targets,objective=objective)
                row['students'][objective]={'run':name,'selected_epoch':result['selected_epoch'],
                     'dev_accuracy':result['selected']['dev']['accuracy'],'test_accuracy':result['selected']['test']['accuracy'],
                     'parameter_count':result['parameter_count']}
            manifest['distillation'][str(seed)]=row;write_json(OUT/'manifest-distillation.json',manifest)
    write_json(OUT/('manifest-'+args.group+'.json'),manifest)
    print(json.dumps({'finished':args.group,'memorization':manifest['memorization'],'noise':manifest['noise'],'distillation':manifest['distillation']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
