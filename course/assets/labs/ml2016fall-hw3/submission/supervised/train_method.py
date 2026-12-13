"""Original train.sh DATA_DIRECTORY MODEL_PATH interface, one method at a time."""
from pathlib import Path
import argparse,json,time,copy
import torch
import numpy as np
from image_model import read_training,Classifier,state_cpu,classification_metrics,predict
from train_experiments import DEFAULT,fit_classifier,fit_autoencoder,pseudo_dataset,write_json

def train_method(data_directory,model_path,method,config=None):
    start=time.perf_counter();cfg={**DEFAULT,**(config or {})}
    torch.set_num_threads(cfg['threads']);torch.manual_seed(cfg['seed'])
    data=read_training(data_directory);x=data['labelled'];y=data['labels'];u=data['unlabelled']
    model_path=Path(model_path);model_path.parent.mkdir(parents=True,exist_ok=True)
    out=model_path.parent/(model_path.name+'.training');out.mkdir(parents=True,exist_ok=True)
    write_json(out/'run-config.json',{'method':method,**cfg,'labelled_count':len(y),'unlabelled_count':len(u)})
    base=Classifier();initial=state_cpu(base);encoder_initial=state_cpu(base.encoder)
    results={}
    if method in ['supervised','self-training']:
        model,results['supervised']=fit_classifier(x,y,initial,out/'supervised',cfg,cfg['supervised_epochs'],cfg['seed']+1)
        if method=='self-training':
            mix_x,mix_y,mix_w,results['pseudo']=pseudo_dataset(model,x,y,u,out/'self-training',cfg)
            model,results['self-training']=fit_classifier(mix_x,mix_y,state_cpu(model),out/'self-training',
                cfg,cfg['self_training_epochs'],cfg['seed']+2,weights=mix_w)
            results['self-training']['fitting_labelled']=classification_metrics(predict(model,x),y)
            results['self-training']['training_target_meaning']='Mixed labels include fixed teacher pseudo targets.'
            write_json(out/'self-training'/'results.json',results['self-training'])
    elif method=='ae-classifier':
        ae,results['autoencoder']=fit_autoencoder(np.concatenate([x,u]),encoder_initial,out/'autoencoder',
            cfg,cfg['autoencoder_epochs'],cfg['seed']+3)
        transferred=copy.deepcopy(initial)
        for k,v in state_cpu(ae.encoder).items():transferred['encoder.'+k]=v
        model,results['ae-classifier']=fit_classifier(x,y,transferred,out/'ae-classifier',
            cfg,cfg['finetune_epochs'],cfg['seed']+1)
    else:raise ValueError(method)
    torch.save({'state_dict':state_cpu(model),'method':method,'config':cfg},model_path)
    results['train_entry_seconds']=time.perf_counter()-start
    results['timing_scope']='Load, training, saved diagnostics and model export; excludes Python import/startup.'
    results['model_path']=str(model_path);write_json(out/'results.json',results)
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data_directory');p.add_argument('model_path')
    p.add_argument('--method',choices=['supervised','self-training','ae-classifier'],default='self-training')
    p.add_argument('--config',type=Path);a=p.parse_args()
    config_path=a.config or Path(__file__).with_name('experiment-config.json')
    cfg=json.loads(config_path.read_text(encoding='utf-8'))
    print(json.dumps(train_method(a.data_directory,a.model_path,a.method,cfg),ensure_ascii=False,indent=2))
