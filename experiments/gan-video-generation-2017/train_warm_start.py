import copy,json
from pathlib import Path
import torch
from torch.nn import functional as F
from core import load_models,PyramidDiscriminator,make_batch,bce_logits,pixel_losses,evaluate


def train_warm_start(output='results/warm-start',steps=1500):
    torch.set_num_threads(2);torch.manual_seed(2018)
    base,old_settings=load_models();models={k:copy.deepcopy(base['mse']) for k in ['warm_l1_gdl','warm_l1_gdl_adv']}
    d=PyramidDiscriminator();opts={k:torch.optim.Adam(g.parameters(),lr=.0003,betas=(.5,.999)) for k,g in models.items()};od=torch.optim.Adam(d.parameters(),lr=.0003,betas=(.5,.999));out=Path(output);out.mkdir(parents=True,exist_ok=True)
    logs=[{'step':0,'evaluation':{k:evaluate(g) for k,g in models.items()}}]
    for step in range(1,steps+1):
        x,y,_=make_batch(32,2017+3000+step);od.zero_grad(set_to_none=True)
        with torch.no_grad():fake=models['warm_l1_gdl_adv'](x,True)
        dl=(bce_logits(d(x,[F.avg_pool2d(y,2),y]),1)+bce_logits(d(x,fake),0))/2;dl.backward();od.step()
        for p in d.parameters():p.requires_grad_(False)
        values={}
        for name,g in models.items():
            opts[name].zero_grad(set_to_none=True);preds=g(x,True);lp,edge=pixel_losses(preds,y,p=1);adv=bce_logits(d(x,preds),1) if name.endswith('_adv') else lp.new_zeros(())
            loss=lp+edge+.05*adv;loss.backward();opts[name].step();values[name]={'lp':float(lp.detach()),'gdl':float(edge.detach()),'adv':float(adv.detach()),'total':float(loss.detach())}
        for p in d.parameters():p.requires_grad_(True)
        if step==1 or step%250==0 or step==steps:
            row={'step':step,'d_loss':float(dl.detach()),'train':values,'evaluation':{k:evaluate(g) for k,g in models.items()}};logs.append(row);(out/'training-log.json').write_text(json.dumps(logs,indent=2)+'\n',encoding='utf-8');print(json.dumps(row),flush=True)
    settings={'initial_weights':'reference/mse after 3000 updates','steps_after_initialization':steps,'total_generator_updates':3000+steps,'fresh_adam':True,'fresh_discriminator_seed':2018,'lr_g':.0003,'lr_d':.0003,'betas':[.5,.999],'lambda_adv':.05,'batch':32,'same_minibatches_for_two_models':True,'evaluation_seed':6712,'evaluation_contexts':160}
    torch.save({'settings':settings,'models':{k:g.state_dict() for k,g in models.items()},'discriminator':d.state_dict()},out/'models.pt')
    summary={'settings':settings,'metrics':{k:evaluate(g) for k,g in models.items()},'initial_mse_metrics':evaluate(base['mse'])};(out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');return summary

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Continue the attached reference MSE model with two loss choices.')
    parser.add_argument('--output',default='results/warm-start')
    parser.add_argument('--steps',type=int,default=1500)
    args=parser.parse_args()
    print(json.dumps(train_warm_start(output=args.output,steps=args.steps)),flush=True)
