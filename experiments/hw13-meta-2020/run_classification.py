"""執行 HW13 分類實驗；每個測試預測都附上 support/query 檔名。"""
from pathlib import Path
import argparse, csv, json, sys
import numpy as np
import torch
from core import EpisodeBank, Classifier, CONFIGS, train_classification, evaluate

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--variants',nargs='+',default=['maml'])
    p.add_argument('--data',type=Path,default=(Path(__file__).resolve().parent/'data' if (Path(__file__).resolve().parent/'data').is_dir() else Path(__file__).resolve().parents[2]/'sources/data/ml2020-hw13'))
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results/classification')
    p.add_argument('--updates',type=int,default=400);p.add_argument('--meta-batch',type=int,default=8)
    p.add_argument('--width',type=int,default=64);p.add_argument('--seed',type=int,default=202013)
    p.add_argument('--device',default='cpu');p.add_argument('--eval-every',type=int,default=50)
    p.add_argument('--eval-tasks',type=int,default=80);p.add_argument('--test-tasks',type=int,default=120)
    args=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    split=json.loads((args.data/'split.json').read_text(encoding='utf-8'))
    train=EpisodeBank(args.data/'images_background.npz',split['train_indices'])
    valid=EpisodeBank(args.data/'images_background.npz',split['validation_indices'])
    test=EpisodeBank(args.data/'images_evaluation.npz')
    for variant in args.variants:
        folder=args.output/variant
        model,training=train_classification(variant,train,valid,folder,updates=args.updates,meta_batch=args.meta_batch,width=args.width,seed=args.seed,device=args.device,eval_every=args.eval_every,eval_tasks=args.eval_tasks)
        conf=CONFIGS[variant];steps=conf['steps'] if conf['steps']>1 else 3
        result=evaluate(model,test,tasks=args.test_tasks,seed=72013,inner_steps=steps,inner_lr=conf['inner_lr'],inner_optimizer=conf['inner_optimizer'],device=args.device,keep_rows=True)
        rows=result.pop('predictions')
        with (folder/'test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        result['prediction_file']='test_predictions.csv';result['class_count']=len(test.indices)
        result['used_classes']=args.test_tasks*5;result['unused_classes']=len(test.indices)-args.test_tasks*5
        result['original_test_meta_batch']=20;result['test_meta_batches']=args.test_tasks//20
        (folder/'test.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print('FINAL',variant,json.dumps(result),flush=True)
if __name__=='__main__':main()
