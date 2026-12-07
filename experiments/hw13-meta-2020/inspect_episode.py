from pathlib import Path
import json,csv
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import Classifier,EpisodeBank,adapt
ROOT=Path(__file__).resolve().parent
def main():
 torch.set_num_threads(1)
 data=ROOT/'data' if (ROOT/'data').exists() else ROOT.parent.parent/'sources/data/ml2020-hw13'
 figdir=ROOT/'figures' if (ROOT/'data').exists() else ROOT.parent.parent/'assets/figures/hw13-meta-2020';figdir.mkdir(parents=True,exist_ok=True)
 checkpoint=torch.load(ROOT/'results/classification/maml/model.bin',weights_only=True,map_location='cpu')
 model=Classifier(width=checkpoint['width']);model.load_state_dict(checkpoint['state_dict'])
 bank=EpisodeBank(data/'images_evaluation.npz');rng=np.random.default_rng(72013);order=rng.permutation(bank.indices)
 sx,sy,qx,qy,details=bank.sample(rng,record=True,classes=order[:5])
 fast=adapt(model,sx,sy,steps=3,lr=.4,outer_grad=False)
 with torch.no_grad():probs=model(qx,fast).softmax(1);pred=probs.argmax(1)
 rows=list(csv.DictReader((ROOT/'results/classification/maml/test_predictions.csv').open()))
 assert [int(r['prediction']) for r in rows[:5]]==pred.tolist()
 altered=qx.clone();alt_files=[]
 for j,c in enumerate(order[:5]):
  if j==0:alt_files.append(details[j]['query'][0]);continue
  forbidden=set(details[j]['support']+details[j]['query'])
  index=next(k for k,f in enumerate(bank.files[c]) if f not in forbidden)
  altered[j]=torch.from_numpy(bank.images[c,index].copy()).unsqueeze(0).float()/255
  alt_files.append(bank.files[c][index])
 with torch.no_grad():newprobs=model(altered,fast).softmax(1)
 assert torch.equal(qx[0],altered[0])
 record={'variant':'maml','training_updates':400,'meta_batch':8,'test_seed':72013,'task_id':0,'classes':details,'predictions':pred.tolist(),'targets':qy.tolist(),'same_first_query_image':True,'first_query_original_probabilities':probs[0].tolist(),'first_query_new_batch_probabilities':newprobs[0].tolist(),'other_queries_replaced_with_same_class_examples':alt_files,'max_absolute_probability_difference_first_query':float((newprobs[0]-probs[0]).abs().max())}
 (ROOT/'results/episode-and-bn.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 fig,axes=plt.subplots(2,5,figsize=(10,5.4))
 for j in range(5):
  for row,images in [(0,sx),(1,qx)]:
   axes[row,j].imshow(images[j,0],cmap='gray',vmin=0,vmax=1);axes[row,j].set_xticks([]);axes[row,j].set_yticks([])
   axes[row,j].set_title(f'Support: label {j}' if row==0 else f'Query: true {j}, pred {int(pred[j])}',fontsize=10)
  axes[1,j].set_xlabel(details[j]['class'].replace('/','\n'),fontsize=8)
 fig.suptitle('First fixed evaluation task | MAML after 3 support-only SGD steps',fontsize=12);fig.tight_layout(h_pad=2.4,pad=1.2)
 fig.savefig(figdir/'omniglot-first-task.png',dpi=150,bbox_inches='tight',facecolor='white');plt.close(fig)
 print(json.dumps(record,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
