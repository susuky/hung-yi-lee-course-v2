"""把官方 Omniglot 目錄或 tar.gz 準備為本講義的固定 split。"""
from pathlib import Path
import argparse,json,tarfile
import numpy as np
import torch
from core import prepare_cache

def prepare(source,output,seed=202013):
    source=Path(source).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if source.is_file():
        with tarfile.open(source,'r:gz') as archive:archive.extractall(output,filter='data')
        source=output/'Omniglot'
    if source.name=='images_background':source=source.parent
    if not (source/'images_background').is_dir() and (source/'Omniglot').is_dir():source=source/'Omniglot'
    for name in ['images_background','images_evaluation']:
        target=output/(name+'.npz')
        if not target.exists():prepare_cache(source/name,target)
    z=np.load(output/'images_background.npz');count=len(z['images'])
    generator=torch.Generator().manual_seed(seed);order=torch.randperm(count,generator=generator).tolist()
    train_count=3200 if count==3856 else int(count*.83)
    split={'seed':seed,'train_indices':order[:train_count],'validation_indices':order[train_count:],'training_classes':train_count,'validation_classes':count-train_count,'background_class_count':count}
    (output/'split.json').write_text(json.dumps(split,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in split.items() if not k.endswith('_indices')}),flush=True)
    return output
def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);args=p.parse_args();prepare(args.source,args.output)
if __name__=='__main__':main()
