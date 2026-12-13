"""Run the three original HW3 methods on the preserved assignment pickle files."""
from pathlib import Path
import argparse,json,time,copy
import numpy as np
import torch
import torch.nn.functional as F
from image_model import (read_assignment,stratified_split,image_batch,Classifier,Autoencoder,state_cpu,
                         predict,classification_metrics,write_submission)

DEFAULT={'seed':2016,'validation_fraction':.2,'batch_size':128,'learning_rate':.001,'weight_decay':.0001,
         'supervised_epochs':20,'self_training_epochs':10,'autoencoder_epochs':4,'finetune_epochs':20,
         'confidence_threshold':.8,'pseudo_weight':.5,'threads':4,'refit':True}

def write_json(path,obj):
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=convert),encoding='utf-8')

def save_first(out,model,optimizer,trace,x,targets,weights,loss,ids,step):
    arrays={k:v.detach().cpu().numpy() for k,v in trace.items()}
    arrays.update(input=x.detach().cpu().numpy(),batch_ids=ids,loss=np.asarray(float(loss.detach())))
    if targets is not None:arrays['targets']=targets.detach().cpu().numpy()
    if weights is not None:arrays['weights']=weights.detach().cpu().numpy()
    np.savez_compressed(out/'first-forward.npz',**arrays)
    np.savez_compressed(out/'first-gradients.npz',**{k:p.grad.detach().cpu().numpy() for k,p in model.named_parameters()})
    optimizer.step()
    torch.save({'state_dict':state_cpu(model),'optimizer':optimizer.state_dict(),'step':step},out/'step1.pt')

def fit_classifier(x,y,initial,out,cfg,epochs,seed,validation=None,weights=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    model=Classifier();model.load_state_dict(initial)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    rng=np.random.default_rng(seed);weights=np.ones(len(y),dtype=np.float32) if weights is None else np.asarray(weights,dtype=np.float32)
    torch.save({'state_dict':state_cpu(model),'epoch':0},out/'initial.pt')
    write_json(out/'config.json',{'method':'classifier','examples':len(y),'epochs':epochs,'seed':seed,
             'batch_size':cfg['batch_size'],'learning_rate':cfg['learning_rate'],'weight_decay':cfg['weight_decay'],
             'weighted_objective':'sum_i weight_i CE_i / sum_i weight_i, within each minibatch',
             'weight_decay_scope':'Adam L2 on every parameter, including biases; first-gradients stores data-loss gradients before optimizer L2',
             'selection':'highest validation accuracy, then lowest CE; final refit uses last epoch'})
    np.savez_compressed(out/'targets-weights.npz',targets=y,weights=weights)
    history=[];all_steps=[];orders=[];val_outputs={};best_key=(-1.,-float('inf'));best_epoch=0;step=0
    start=time.perf_counter()
    if validation is not None:
        z=predict(model,validation[0]);m=classification_metrics(z,validation[1]);val_outputs['epoch_000']=z
        history.append({'epoch':0,'validation':m});best_key=(m['accuracy'],-m['cross_entropy'])
    torch.save({'state_dict':state_cpu(model),'epoch':0},out/'best.pt')
    for epoch in range(1,epochs+1):
        model.train();order=rng.permutation(len(y));orders.append(order);loss_sum=0.;weight_sum=0.;t0=time.perf_counter()
        for lo in range(0,len(order),cfg['batch_size']):
            ids=order[lo:lo+cfg['batch_size']];xb=image_batch(x,ids);yb=torch.from_numpy(np.asarray(y[ids],dtype=np.int64))
            wb=torch.from_numpy(weights[ids]);optimizer.zero_grad(set_to_none=True)
            if step==0:logits,trace=model(xb,True)
            else:logits=model(xb)
            individual=F.cross_entropy(logits,yb,reduction='none')
            loss=(individual*wb).sum()/wb.sum();loss.backward()
            norm=float(torch.sqrt(sum((p.grad*p.grad).sum() for p in model.parameters())))
            step+=1
            if step==1:save_first(out,model,optimizer,trace,xb,yb,wb,loss,ids,step)
            else:optimizer.step()
            loss_sum+=float((individual.detach()*wb).sum());weight_sum+=float(wb.sum())
            all_steps.append([epoch,step,len(ids),float(loss.detach()),norm])
        record={'epoch':epoch,'training_weighted_cross_entropy':loss_sum/weight_sum,
                'seconds':time.perf_counter()-t0,'steps':step}
        if validation is not None:
            z=predict(model,validation[0]);m=classification_metrics(z,validation[1]);record['validation']=m
            val_outputs[f'epoch_{epoch:03d}']=z;key=(m['accuracy'],-m['cross_entropy'])
            if key>best_key:
                best_key=key;best_epoch=epoch;torch.save({'state_dict':state_cpu(model),'epoch':epoch},out/'best.pt')
        else:
            best_epoch=epoch;torch.save({'state_dict':state_cpu(model),'epoch':epoch},out/'best.pt')
        history.append(record);torch.save({'state_dict':state_cpu(model),'epoch':epoch},out/f'epoch-{epoch:03d}.pt')
        print(json.dumps({'method_directory':out.name,**record},ensure_ascii=False),flush=True)
    elapsed=time.perf_counter()-start
    torch.save({'state_dict':state_cpu(model),'epoch':epochs},out/'last.pt')
    np.savez_compressed(out/'batch-orders.npz',orders=np.asarray(orders,dtype=np.int64))
    np.savez_compressed(out/'step-history.npz',columns=np.array(['epoch','step','batch_size','loss','gradient_l2']),values=np.asarray(all_steps))
    if val_outputs:np.savez_compressed(out/'validation-logits.npz',**val_outputs)
    best=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(best['state_dict'])
    train_logits=predict(model,x);np.save(out/'best-training-logits.npy',train_logits)
    result={'best_epoch':best_epoch,'last_epoch':epochs,'steps':step,'fit_seconds':elapsed,
            'training':classification_metrics(train_logits,y)}
    if validation is not None:
        val_logits=predict(model,validation[0]);result['validation']=classification_metrics(val_logits,validation[1])
        np.save(out/'best-validation-logits.npy',val_logits)
    result['total_method_seconds']=time.perf_counter()-start
    write_json(out/'history.json',history);write_json(out/'results.json',result)
    return model,result

def reconstruction_loss(model,x,batch_size):
    model.eval();s=0.;n=0
    with torch.no_grad():
        for lo in range(0,len(x),batch_size):
            xb=image_batch(x,np.arange(lo,min(len(x),lo+batch_size)));rec=model(xb)
            s+=float(.5*((rec-xb)**2).sum());n+=xb.numel()
    return s/n

def fit_autoencoder(x,encoder_initial,out,cfg,epochs,seed,validation=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);torch.manual_seed(seed)
    model=Autoencoder();model.encoder.load_state_dict(encoder_initial)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    rng=np.random.default_rng(seed);torch.save({'state_dict':state_cpu(model),'epoch':0},out/'initial.pt')
    write_json(out/'config.json',{'examples':len(x),'epochs':epochs,'seed':seed,'batch_size':cfg['batch_size'],
        'learning_rate':cfg['learning_rate'],'weight_decay':cfg['weight_decay'],
        'objective':'0.5*mean((reconstruction-input)^2) over N*C*H*W; no class labels used',
        'weight_decay_scope':'Adam L2 on all parameters; saved raw gradients precede optimizer L2',
        'selection':'lowest held-out reconstruction objective; final refit uses last epoch'})
    baseline=reconstruction_loss(model,validation if validation is not None else x,cfg['batch_size'])
    history=[{'epoch':0,'validation_half_mse':baseline}] if validation is not None else []
    best_loss=baseline;best_epoch=0;step=0;orders=[];all_steps=[];start=time.perf_counter()
    torch.save({'state_dict':state_cpu(model),'epoch':0},out/'best.pt')
    for epoch in range(1,epochs+1):
        model.train();order=rng.permutation(len(x));orders.append(order);loss_sum=0.;n=0;t0=time.perf_counter()
        for lo in range(0,len(order),cfg['batch_size']):
            ids=order[lo:lo+cfg['batch_size']];xb=image_batch(x,ids);optimizer.zero_grad(set_to_none=True)
            if step==0:rec,trace=model(xb,True)
            else:rec=model(xb)
            loss=.5*F.mse_loss(rec,xb);loss.backward();norm=float(torch.sqrt(sum((p.grad*p.grad).sum() for p in model.parameters())))
            step+=1
            if step==1:save_first(out,model,optimizer,trace,xb,None,None,loss,ids,step)
            else:optimizer.step()
            loss_sum+=float(loss.detach())*len(ids);n+=len(ids);all_steps.append([epoch,step,len(ids),float(loss.detach()),norm])
        val_loss=reconstruction_loss(model,validation,cfg['batch_size']) if validation is not None else loss_sum/n
        record={'epoch':epoch,'training_half_mse':loss_sum/n,'validation_half_mse':val_loss,
                'seconds':time.perf_counter()-t0,'steps':step};history.append(record)
        if validation is None or val_loss<best_loss:
            best_loss=val_loss;best_epoch=epoch;torch.save({'state_dict':state_cpu(model),'epoch':epoch},out/'best.pt')
        torch.save({'state_dict':state_cpu(model),'epoch':epoch},out/f'epoch-{epoch:03d}.pt')
        print(json.dumps({'method_directory':out.name,**record},ensure_ascii=False),flush=True)
    elapsed=time.perf_counter()-start;torch.save({'state_dict':state_cpu(model),'epoch':epochs},out/'last.pt')
    np.savez_compressed(out/'batch-orders.npz',orders=np.asarray(orders,dtype=np.int64))
    np.savez_compressed(out/'step-history.npz',columns=np.array(['epoch','step','batch_size','loss','gradient_l2']),values=np.asarray(all_steps))
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True)['state_dict'])
    result={'best_epoch':best_epoch,'last_epoch':epochs,'steps':step,'fit_seconds':elapsed,'selected_half_mse':best_loss}
    if validation is not None:
        with torch.no_grad():
            xb=image_batch(validation,np.arange(min(40,len(validation))));rec,trace=model(xb,True)
        np.savez_compressed(out/'reconstruction-examples.npz',original=xb.numpy(),reconstruction=rec.numpy(),code=trace['code'].numpy())
    result['total_method_seconds']=time.perf_counter()-start
    write_json(out/'history.json',history);write_json(out/'results.json',result)
    return model,result

def pseudo_dataset(teacher,fit_x,fit_y,unlabelled,out,cfg):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    logits=predict(teacher,unlabelled);z=logits.astype(np.float64);z-=z.max(axis=1,keepdims=True)
    p=np.exp(z);p/=p.sum(axis=1,keepdims=True);confidence=p.max(axis=1);labels=p.argmax(axis=1)
    selected=np.flatnonzero(confidence>=cfg['confidence_threshold'])
    np.savez_compressed(out/'pseudo-labels.npz',logits=logits,probabilities=p,pseudo_labels=labels,confidence=confidence,selected=selected)
    x=np.concatenate([fit_x,unlabelled[selected]]);y=np.concatenate([fit_y,labels[selected]])
    w=np.r_[np.ones(len(fit_y)),cfg['pseudo_weight']*confidence[selected]].astype(np.float32)
    info={'all_unlabelled_count':len(unlabelled),'threshold':cfg['confidence_threshold'],'pseudo_weight':cfg['pseudo_weight'],
          'selected_count':len(selected),'selected_per_class':np.bincount(labels[selected],minlength=10).tolist(),
          'labelled_count':len(fit_y),'mixed_count':len(y),'selection':'confidence >= threshold; teacher fixed before student training',
          'pool_row_map':'rows below labelled_count use fitting labelled order; following rows follow selected original unlabelled indices'}
    write_json(out/'pseudo-info.json',info)
    return x,y,w,info

def run(data_directory,out,cfg=None):
    all_start=time.perf_counter()
    cfg={**DEFAULT,**(cfg or {})};out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(cfg['threads']);torch.manual_seed(cfg['seed']);data=read_assignment(data_directory)
    x=data['labelled'];y=data['labels'];u=data['unlabelled'];fit_ids,val_ids=stratified_split(y,cfg['validation_fraction'],cfg['seed'])
    fit_x=x[fit_ids];fit_y=y[fit_ids];val=(x[val_ids],y[val_ids])
    write_json(out/'config.json',cfg)
    np.savez_compressed(out/'split.npz',fit_ids=fit_ids,validation_ids=val_ids,fit_labels=fit_y,validation_labels=y[val_ids])
    write_json(out/'data-summary.json',{'labelled_shape':list(x.shape),'unlabelled_shape':list(u.shape),
              'test_shape':list(data['test'].shape),'fitting_count':len(fit_ids),'validation_count':len(val_ids),
              'fitting_per_class':np.bincount(fit_y,minlength=10),'validation_per_class':np.bincount(y[val_ids],minlength=10),
              'preprocessing':'uint8 pixels /255; no estimated statistics','test_labels_used':False})
    base=Classifier();initial=state_cpu(base);encoder_initial=state_cpu(base.encoder)
    sup,rs=fit_classifier(fit_x,fit_y,initial,out/'supervised',cfg,cfg['supervised_epochs'],cfg['seed']+1,val)
    mix_x,mix_y,mix_w,info=pseudo_dataset(sup,fit_x,fit_y,u,out/'self-training',cfg)
    self_model,rt=fit_classifier(mix_x,mix_y,state_cpu(sup),out/'self-training',cfg,cfg['self_training_epochs'],cfg['seed']+2,val,mix_w)
    rt['training_target_meaning']='Agreement with the mixed pool targets; selected unlabelled targets are teacher predictions.'
    rt['fitting_labelled']=classification_metrics(predict(self_model,fit_x),fit_y)
    write_json(out/'self-training'/'results.json',rt)
    ae_input=np.concatenate([fit_x,u])
    ae,ra=fit_autoencoder(ae_input,encoder_initial,out/'autoencoder',cfg,cfg['autoencoder_epochs'],cfg['seed']+3,val[0])
    transferred=copy.deepcopy(initial)
    for k,v in state_cpu(ae.encoder).items():transferred['encoder.'+k]=v
    ae_classifier,rf=fit_classifier(fit_x,fit_y,transferred,out/'ae-classifier',cfg,cfg['finetune_epochs'],cfg['seed']+1,val)
    models={'supervised':sup,'self-training':self_model,'ae-classifier':ae_classifier}
    results={'supervised':rs,'self-training':rt,'autoencoder':ra,'ae-classifier':rf,'pseudo':info}
    selected=max(models,key=lambda m:(results[m]['validation']['accuracy'],-results[m]['validation']['cross_entropy']))
    results['selected_method']=selected
    if cfg['refit']:
        final=out/'final';final.mkdir(exist_ok=True)
        full_sup,frs=fit_classifier(x,y,initial,final/'supervised',cfg,rs['best_epoch'],cfg['seed']+1)
        mix_x,mix_y,mix_w,finfo=pseudo_dataset(full_sup,x,y,u,final/'self-training',cfg)
        full_self,frt=fit_classifier(mix_x,mix_y,state_cpu(full_sup),final/'self-training',cfg,rt['best_epoch'],cfg['seed']+2,weights=mix_w)
        frt['training_target_meaning']='Agreement with labelled and teacher pseudo targets.'
        frt['fitting_labelled']=classification_metrics(predict(full_self,x),y)
        write_json(final/'self-training'/'results.json',frt)
        full_ae,fra=fit_autoencoder(np.concatenate([x,u]),encoder_initial,final/'autoencoder',cfg,ra['best_epoch'],cfg['seed']+3)
        transferred=copy.deepcopy(initial)
        for k,v in state_cpu(full_ae.encoder).items():transferred['encoder.'+k]=v
        full_aec,frf=fit_classifier(x,y,transferred,final/'ae-classifier',cfg,rf['best_epoch'],cfg['seed']+1)
        final_models={'supervised':full_sup,'self-training':full_self,'ae-classifier':full_aec}
        results['final']={'supervised':frs,'self-training':frt,'autoencoder':fra,'ae-classifier':frf,'pseudo':finfo}
        for name,model in final_models.items():
            t0=time.perf_counter();z=predict(model,data['test']);elapsed=time.perf_counter()-t0
            np.savez_compressed(final/name/'test-predictions.npz',ids=data['test_ids'],logits=z,predictions=z.argmax(axis=1))
            write_submission(final/name/'prediction.csv',data['test_ids'],z.argmax(axis=1))
            results['final'][name]['test_forward_seconds']=elapsed
            results['final'][name]['test_predicted_counts']=np.bincount(z.argmax(axis=1),minlength=10).tolist()
            torch.save({'state_dict':state_cpu(model),'method':name,'config':cfg},final/name/'trained_model')
    results['workflow_seconds']=time.perf_counter()-all_start
    results['timing_scope']='Load, split, all comparison fits, evaluation, optional refit and test CSV creation; excludes Python import/startup.'
    write_json(out/'results.json',results)
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--config',type=Path);a=parser.parse_args()
    c=json.loads(a.config.read_text(encoding='utf-8')) if a.config else None
    print(json.dumps(run(a.data,a.out,c),ensure_ascii=False,indent=2))
