"""官方兩個 shell 入口使用的 Reptile 訓練與測試。"""
from pathlib import Path
import argparse,csv,json
import numpy as np
import torch
from core import Classifier,EpisodeBank,prepare_cache,train_classification,evaluate

def split_path(path,name):
    path=Path(path).resolve()
    if (path/name).is_dir():return path/name
    if (path/'Omniglot'/name).is_dir():return path/'Omniglot'/name
    return path
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','test']);p.add_argument('data',type=Path);p.add_argument('model_dir',type=Path)
    p.add_argument('--updates',type=int,default=800);p.add_argument('--meta-batch',type=int,default=32);p.add_argument('--device',default='cpu')
    p.add_argument('--eval-every',type=int,default=100);p.add_argument('--test-tasks',type=int,default=None);args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);args.model_dir.mkdir(parents=True,exist_ok=True)
    if args.mode=='train':
        cache=args.model_dir/'training-cache.npz';prepare_cache(split_path(args.data,'images_background'),cache)
        count=len(np.load(cache)['classes']);perm=torch.randperm(count,generator=torch.Generator().manual_seed(202013)).numpy();cut=3200 if count==3856 else int(.83*count)
        train=EpisodeBank(cache,perm[:cut]);val=EpisodeBank(cache,perm[cut:]);tasks=min(80,len(val.indices)//5)
        train_classification('reptile',train,val,args.model_dir,updates=args.updates,meta_batch=args.meta_batch,device=args.device,eval_every=args.eval_every,eval_tasks=tasks)
        print('Saved',str(args.model_dir/'model.bin'),flush=True)
    else:
        cache=args.model_dir/'testing-cache.npz';prepare_cache(split_path(args.data,'images_evaluation'),cache)
        bank=EpisodeBank(cache);checkpoint=torch.load(args.model_dir/'model.bin',map_location=args.device,weights_only=True)
        model=Classifier(width=checkpoint['width']).to(args.device);model.load_state_dict(checkpoint['state_dict'])
        tasks=args.test_tasks if args.test_tasks is not None else (len(bank.indices)//5//20)*20
        result=evaluate(model,bank,tasks=tasks,inner_steps=5,inner_lr=.4,device=args.device,keep_rows=True)
        rows=result.pop('predictions')
        with (args.model_dir/'test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        (args.model_dir/'test.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print('Testing accuracy:',result['accuracy'],'(',result['correct'],'/',result['queries'],')',flush=True)
if __name__=='__main__':main()
