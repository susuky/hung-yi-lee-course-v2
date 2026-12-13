"""2019 HW5: untargeted transfer attacks on all 200 original images."""
from pathlib import Path
import argparse,csv,io,json,re,tarfile
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models
from scipy.ndimage import gaussian_filter,median_filter
LAB=Path(__file__).resolve().parent
MEAN=(.485,.456,.406);STD=(.229,.224,.225)

class ImageClassifier(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base
  self.register_buffer('mean',torch.tensor(MEAN).reshape(1,3,1,1))
  self.register_buffer('std',torch.tensor(STD).reshape(1,3,1,1))
 def forward(self,pixels):return self.base((pixels-self.mean)/self.std)

def load_model(name,device='cpu'):
 constructors={'densenet121':models.densenet121,'resnet50':models.resnet50,'densenet169':models.densenet169}
 base=constructors[name](weights=None)
 state=torch.load(io.BytesIO((LAB/'models'/f'{name}.pth').read_bytes()),map_location='cpu',weights_only=False)
 # Original torchvision DenseNet checkpoints used norm.1 / conv.2 names.
 pattern=re.compile(r'^(.*denselayer\d+\.(?:norm|relu|conv))\.([12]\.(?:weight|bias|running_mean|running_var))$')
 for key in list(state):
  match=pattern.match(key)
  if match:state[match.group(1)+match.group(2)]=state.pop(key)
 base.load_state_dict(state)
 model=ImageClassifier(base).to(device).eval()
 for parameter in model.parameters():parameter.requires_grad_(False)
 return model

def pixels_tensor(images,device='cpu'):
 return torch.from_numpy(np.asarray(images,dtype=np.float32).transpose(0,3,1,2)/255.).to(device)

def to_png_pixels(tensor):
 return np.clip(np.rint(tensor.detach().cpu().numpy().transpose(0,2,3,1)*255.),0,255).astype(np.uint8)

def image_logits(model,images,device,batch_size=16):
 outputs=[]
 with torch.no_grad():
  for start in range(0,len(images),batch_size):
   outputs.append(model(pixels_tensor(images[start:start+batch_size],device)).cpu().numpy())
 return np.concatenate(outputs)

def attack_batch(proxies,original,labels,epsilon=8.,method='fgsm',steps=10,momentum=1.):
 """epsilon and alpha are expressed in raw 0-255 pixel units."""
 x0=original.detach();x=x0.clone();g=torch.zeros_like(x0)
 steps=1 if method=='fgsm' else steps
 alpha=epsilon/steps
 trace=[]
 for step in range(steps):
  x=x.detach().requires_grad_(True)
  logits=sum(model(x) for model in proxies)/len(proxies)
  loss=F.cross_entropy(logits,labels)
  gradient=torch.autograd.grad(loss,x)[0]
  if method=='mifgsm':
   g=momentum*g+gradient/(gradient.abs().mean(dim=(1,2,3),keepdim=True)+1e-12)
   direction=g.sign()
  else:direction=gradient.sign()
  with torch.no_grad():
   x=x+(alpha/255.)*direction
   x=torch.maximum(torch.minimum(x,x0+epsilon/255.),x0-epsilon/255.)
   x=x.clamp(0,1)
  trace.append({'step':step+1,'mean_proxy_cross_entropy_before_update':float(loss.detach()),'max_float_linf_pixels':float((x-x0).abs().max()*255)})
 return x.detach(),trace

def make_adversarial(proxies,images,labels,config,device,batch_size=8):
 outputs=[];traces=[]
 for start in range(0,len(images),batch_size):
  original=pixels_tensor(images[start:start+batch_size],device)
  y=torch.as_tensor(labels[start:start+batch_size],dtype=torch.long,device=device)
  adversarial,trace=attack_batch(proxies,original,y,config['epsilon_pixels'],config['method'],config.get('steps',10),config.get('momentum',1.))
  outputs.append(to_png_pixels(adversarial))
  traces.append({'start_index':start,'count':len(original),'iterations':trace})
 return np.concatenate(outputs),traces

def evaluate_predictions(clean_logits,adv_logits,truth):
 clean=np.argmax(clean_logits,axis=1);pred=np.argmax(adv_logits,axis=1);truth=np.asarray(truth)
 initially_correct=clean==truth
 success=initially_correct&(pred!=truth)
 return {'images':len(truth),'clean_correct':int(initially_correct.sum()),'clean_accuracy':float(initially_correct.mean()),'adversarial_correct':int((pred==truth).sum()),'adversarial_error_rate':float((pred!=truth).mean()),'successful_attacks_on_initially_correct':int(success.sum()),'attack_success_rate_on_initially_correct':float(success.sum()/initially_correct.sum()),'prediction_change_rate':float((pred!=clean).mean())}

def perturbation_metrics(original,adversarial):
 delta=adversarial.astype(np.int16)-original.astype(np.int16)
 linf=np.abs(delta).reshape(len(delta),-1).max(1)
 return {'mean_linf_pixels':float(linf.mean()),'max_linf_pixels':int(linf.max()),'min_linf_pixels':int(linf.min()),'per_image_linf_pixels':linf.tolist()}

def write_images(images,names,folder):
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
 for image,name in zip(images,names):Image.fromarray(image).save(folder/str(name))

def smooth(images,method):
 if method=='gaussian':
  out=gaussian_filter(images.astype(np.float32),sigma=(0,.8,.8,0),mode='reflect',truncate=2.)
  return np.rint(np.clip(out,0,255)).astype(np.uint8)
 if method=='median':return median_filter(images,size=(1,3,3,1),mode='reflect')
 raise ValueError(method)

def experiment(out=LAB/'results',device=None):
 torch.manual_seed(19);torch.set_num_threads(2)
 device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 data=np.load(io.BytesIO((LAB/'original-data.npz').read_bytes()))
 images=data['images'];truth=data['labels'];names=data['names']
 network_names=['densenet121','resnet50','densenet169']
 networks={name:load_model(name,device) for name in network_names}
 target='densenet169'
 clean_logits={name:image_logits(model,images,device) for name,model in networks.items()}
 print('clean',{name:float((logits.argmax(1)==truth).mean()) for name,logits in clean_logits.items()},flush=True)
 configs=[]
 for epsilon in [2,4,8,16]:
  configs.append({'id':f'dense-fgsm-{epsilon}','proxies':['densenet121'],'method':'fgsm','epsilon_pixels':epsilon,'steps':1})
 for epsilon in [4,8,16]:
  configs.append({'id':f'resnet-fgsm-{epsilon}','proxies':['resnet50'],'method':'fgsm','epsilon_pixels':epsilon,'steps':1})
 configs += [
  {'id':'dense-bim-8','proxies':['densenet121'],'method':'bim','epsilon_pixels':8,'steps':10},
  {'id':'dense-mi-8','proxies':['densenet121'],'method':'mifgsm','epsilon_pixels':8,'steps':10,'momentum':1.},
  {'id':'resnet-mi-8','proxies':['resnet50'],'method':'mifgsm','epsilon_pixels':8,'steps':10,'momentum':1.},
  {'id':'ensemble-mi-4','proxies':['densenet121','resnet50'],'method':'mifgsm','epsilon_pixels':4,'steps':10,'momentum':1.},
  {'id':'ensemble-mi-8','proxies':['densenet121','resnet50'],'method':'mifgsm','epsilon_pixels':8,'steps':10,'momentum':1.}
 ]
 rows=[];all_logits={};traces={};fgsm_choice=None;best_choice=None
 for config in configs:
  adv,trace=make_adversarial([networks[n] for n in config['proxies']],images,truth,config,device)
  logits={name:image_logits(model,adv,device) for name,model in networks.items()}
  metrics={name:evaluate_predictions(clean_logits[name],logits[name],truth) for name in network_names}
  row={**config,**perturbation_metrics(images,adv),'evaluation':metrics}
  rows.append(row);traces[config['id']]=trace
  for name in network_names:all_logits[config['id']+'__'+name]=logits[name]
  key=(metrics[target]['adversarial_error_rate'],-row['mean_linf_pixels'])
  if config['method']=='fgsm' and (fgsm_choice is None or key>fgsm_choice['key']):
   fgsm_choice={'key':key,'config':dict(config),'images':adv.copy(),'logits':logits}
  if config['method']!='fgsm' and (best_choice is None or key>best_choice['key']):
   best_choice={'key':key,'config':dict(config),'images':adv.copy(),'logits':logits}
  print(config['id'],'Linf',row['mean_linf_pixels'],'target',metrics[target],flush=True)
 # Save the two original shell-script outputs as actual PNG images.
 for name,choice in [('fgsm',fgsm_choice),('best',best_choice)]:
  write_images(choice['images'],names,out/name)
  (out/(name+'-config.json')).write_text(json.dumps(choice['config'],indent=2)+'\n',encoding='utf-8')
  with tarfile.open(out/(name+'-images.tgz'),'w:gz') as tar:
   for filename in names:tar.add(out/name/str(filename),arcname=str(filename))
 defense_rows=[];defense_logits={};defense_images={}
 for method in ['gaussian','median']:
  clean_smoothed=smooth(images,method);adv_smoothed=smooth(best_choice['images'],method)
  clean_out=image_logits(networks[target],clean_smoothed,device)
  adv_out=image_logits(networks[target],adv_smoothed,device)
  defense_logits[method+'__clean']=clean_out;defense_logits[method+'__adversarial']=adv_out
  defense_images[method]=adv_smoothed
  defense_rows.append({'method':method,'settings':{'sigma':.8,'kernel':5,'mode':'reflect','round_to_uint8':True} if method=='gaussian' else {'kernel':3,'mode':'reflect','channelwise':True},'clean_accuracy_after_filter':float((clean_out.argmax(1)==truth).mean()),'adversarial':evaluate_predictions(clean_logits[target],adv_out,truth),'restored_from_best_attack':int(((best_choice['logits'][target].argmax(1)!=truth)&(adv_out.argmax(1)==truth)).sum()),'new_errors_after_filter':int(((best_choice['logits'][target].argmax(1)==truth)&(adv_out.argmax(1)!=truth)).sum())})
  print('defense',defense_rows[-1],flush=True)
 np.savez_compressed(out/'logits.npz',truth=truth,names=names,**{'clean__'+n:v for n,v in clean_logits.items()},**all_logits,**defense_logits)
 # Pick first three originally correct images that the selected transfer attack changes to wrong.
 candidates=np.where((clean_logits[target].argmax(1)==truth)&(best_choice['logits'][target].argmax(1)!=truth))[0]
 example_ids=candidates[:3].tolist()
 np.savez_compressed(out/'examples.npz',indices=np.array(example_ids),names=names[example_ids],truth=truth[example_ids],original=images[example_ids],fgsm=fgsm_choice['images'][example_ids],best=best_choice['images'][example_ids],gaussian=defense_images['gaussian'][example_ids],median=defense_images['median'][example_ids])
 result={'original_data':'2019 HW5 original200 PNG images and labels from slide9','n_images':len(images),'image_shape':list(images.shape[1:]),'device':str(device),'seed':19,'pixel_scale':'RGB float32 in [0,1], ImageNet channel mean/std inside model; input already224 square, no extra resize or crop','normalization':{'mean':MEAN,'std':STD},'model_weights':'torchvision ImageNet1K V1, fixed eval models; exact public URLs in model-provenance.json','proxy_models':['densenet121','resnet50'],'held_out_local_target':target,'target_used_for_input_gradient':False,'selection':'local target adversarial error rate first, average raw-pixel Linf as tie-breaker; every candidate and score retained','quantization':'round x*255 to nearest integer, uint8 PNG; all evaluations use these actual saved-pixel values','conditional_asr_denominator':'images correctly classified by original clean local target; fixed for defense comparisons','clean':{name:evaluate_predictions(clean_logits[name],clean_logits[name],truth) for name in network_names},'experiments':rows,'fgsm_config':fgsm_choice['config'],'best_config':best_choice['config'],'defenses':defense_rows,'example_indices':example_ids,'historical_server':'Historical JudgeBoi rules are in the original2019 slides; all numeric experiment results here use the declared local DenseNet169 target.'}
 (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 (out/'attack-traces.json').write_text(json.dumps(traces,indent=2)+'\n',encoding='utf-8')
 print('completed',json.dumps({'fgsm':result['fgsm_config'],'best':result['best_config'],'examples':example_ids},ensure_ascii=False),flush=True)
 return result

def export_attack(input_folder,output_folder,config_path,labels_path=LAB/'data/labels.csv',device=None):
 device=device or ('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(2)
 config=json.loads(Path(config_path).read_text(encoding='utf-8'))
 with Path(labels_path).open(encoding='utf-8-sig',newline='') as f:labels={int(r['ImgId']):int(r['TrueLabel']) for r in csv.DictReader(f)}
 paths=sorted(Path(input_folder).glob('*.png'),key=lambda p:int(p.stem))
 images=np.stack([np.asarray(Image.open(p).convert('RGB')) for p in paths]);truth=np.array([labels[int(p.stem)] for p in paths])
 proxies=[load_model(n,device) for n in config['proxies']]
 adv,trace=make_adversarial(proxies,images,truth,config,device)
 write_images(adv,[p.name for p in paths],output_folder)
 print(json.dumps({'images':len(images),'config':config,**perturbation_metrics(images,adv)},ensure_ascii=False),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
 q=sub.add_parser('experiment');q.add_argument('--out',type=Path,default=LAB/'results');q.add_argument('--device')
 q=sub.add_parser('export');q.add_argument('--input',type=Path,required=True);q.add_argument('--output',type=Path,required=True);q.add_argument('--config',type=Path,required=True);q.add_argument('--labels',type=Path,default=LAB/'data/labels.csv');q.add_argument('--device')
 a=p.parse_args()
 if a.command=='experiment':experiment(a.out,a.device)
 else:export_attack(a.input,a.output,a.config,a.labels,a.device)
