"""Re-evaluate every supplied checkpoint on the saved 20 test seeds."""
from pathlib import Path
import json, math, time
import numpy as np
import torch
from control import ActorCritic, DeterministicActor, evaluate_a3c, evaluate_ddpg, save_json

HERE=Path(__file__).resolve().parent

def compare_values(actual,expected,path=''):
    count=0;maximum=0.
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys(),path
        for key in expected:
            n,d=compare_values(actual[key],expected[key],path+'/'+key);count+=n;maximum=max(maximum,d)
    elif isinstance(expected,list):
        assert len(actual)==len(expected),path
        for i,(a,e) in enumerate(zip(actual,expected)):
            n,d=compare_values(a,e,path+f'/{i}');count+=n;maximum=max(maximum,d)
    elif isinstance(expected,(int,float)) and not isinstance(expected,bool):
        difference=abs(float(actual)-float(expected))
        assert math.isclose(float(actual),float(expected),rel_tol=1e-7,abs_tol=1e-7),(path,actual,expected)
        return 1,difference
    else:assert actual==expected,(path,actual,expected)
    return count,maximum

def reproduce():
    torch.set_num_threads(1)
    start=time.perf_counter();rows=[];seeds=list(range(201700,201720))
    a=json.loads((HERE/'output/a3c/results.json').read_text(encoding='utf-8'))
    for checkpoint,key,stochastic in [('initial.pt','initial',False),('trained.pt','final_argmax',False),('trained.pt','final_sample',True)]:
        model=ActorCritic();model.load_state_dict(torch.load(HERE/'output/a3c'/checkpoint,map_location='cpu',weights_only=True))
        result=evaluate_a3c(model,seeds,stochastic)
        count,difference=compare_values(result,a[key])
        rows.append({'algorithm':'A3C','mode':key,'mean':result['mean'],'episodes':20,
                     'transitions':sum(r['length'] for r in result['records']),
                     'numeric_values_compared':count,'max_absolute_difference':difference})
    d=json.loads((HERE/'output/ddpg/results.json').read_text(encoding='utf-8'))
    checkpoint_rows=[{'path':'initial.pt','step':0,'evaluation':d['initial']}]+d['checkpoints']
    for ck in checkpoint_rows:
        actor=DeterministicActor();actor.load_state_dict(torch.load(HERE/'output/ddpg'/ck['path'],map_location='cpu',weights_only=True))
        result=evaluate_ddpg(actor,seeds);count,difference=compare_values(result,ck['evaluation'])
        rows.append({'algorithm':'DDPG','training_step':ck['step'],'mean':result['mean'],'episodes':20,
                     'transitions':sum(r['length'] for r in result['records']),
                     'numeric_values_compared':count,'max_absolute_difference':difference})
    record={'status':'passed','evaluation_seeds':seeds,'rows':rows,
            'total_numeric_values_compared':sum(r['numeric_values_compared'] for r in rows),
            'total_evaluation_transitions':sum(r['transitions'] for r in rows),
            'max_absolute_difference':max(r['max_absolute_difference'] for r in rows),
            'seconds':time.perf_counter()-start}
    save_json(HERE/'output/checkpoint-reproduction.json',record)
    return record

if __name__=='__main__':
    print(json.dumps(reproduce(),ensure_ascii=False,indent=2))
