"""Small CPU experiments for ML2026 HW7, using MergeKit 0.1.5 kernels."""
from pathlib import Path
import ast,itertools,json,math,time,importlib.metadata
import numpy as np
import torch
from mergekit.merge_methods.registry import get
from mergekit.merge_methods.base import TensorGroup,PerInputValues
from mergekit.config import ConditionalParameter,evaluate_setting
from mergekit.sparsify import magnitude,rescaled_masked_tensor,RescaleNorm,bernoulli
from mergekit.merge_methods.generalized_task_arithmetic import get_mask
from mergekit.merge_methods.sce import sce_mask,sce_weight

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/morning-merging2026'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(2026)
DT=torch.float64

def merge(method,tensors,base_index=None,**params):
    group=TensorGroup.from_tensors([x.clone() for x in tensors],base_index=base_index)
    for key in ['weight','density']:
        if key in params and isinstance(params[key],list):
            ids=range(len(tensors))
            if method!='linear' and base_index is not None:
                ids=[i for i in ids if i!=base_index]
            params[key]=PerInputValues(list(zip(ids,params[key])))
    return get(method)([group],parameters=params)[0]

def plain(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x

result={'versions':{k:importlib.metadata.version(k) for k in ['mergekit','torch','transformers']},
        'device':'cpu','threads':2,'seed':2026}
base=torch.full((8,),10.,dtype=DT)
deltas=torch.tensor([[4,2,-3,.2,.1,-1,.5,3],[-5,1,-1,.1,.3,2,.25,.2],
                    [2,-6,-2,.4,-.2,1,.125,-.1]],dtype=DT)
experts=[base+x for x in deltas]
trim=torch.stack([magnitude(x,.5) for x in deltas])
ties=merge('ties',[base,*experts],0,weight=[1.,1.,1.],density=[.5,.5,.5])-base
ties_w=merge('ties',[base,*experts],0,weight=[.5,1.,1.5],density=[.5,.5,.5])-base
smask=sce_mask(deltas,.5)
selected=deltas*smask
sweights=sce_weight(selected)
sce=merge('sce',[base,*experts],0,select_topk=.5)-base
result['operators']={'base':base,'deltas':deltas,'trim_density':.5,'trimmed':trim,
    'trimmed_sum':trim.sum(0),'ties_mask':get_mask(trim),'ties_delta':ties,
    'weighted_ties_delta':ties_w,'weighted_ties_weights':[.5,1.,1.5],
    'sce_variance':torch.var(deltas,dim=0,unbiased=False),'sce_mask':smask,
    'sce_selected':selected,'sce_weights':sweights,'sce_delta':sce,
    'tie_positive_result':merge('ties',[torch.tensor([0.],dtype=DT),
        torch.tensor([2.],dtype=DT),torch.tensor([-2.],dtype=DT)],0,weight=[1.,1.]).item()}
single={}
a,b=experts[:2]
for w in [.2,.8]:
    single[f'ties_normalized_weight_{w}']=merge('ties',[a,b],0,weight=[w],density=[.5])
    single[f'ties_unnormalized_weight_{w}']=merge('ties',[a,b],0,weight=[w],density=[.5],normalize=False)
single['sce_select_half']=merge('sce',[a,b],0,select_topk=.5)
single['sce_select_all']=merge('sce',[a,b],0,select_topk=1.)
result['single_nonbase']={'base_A':a,'expert_B':b,'results':single}

# Enumerate all eight Bernoulli masks: exact expectation, not a Monte Carlo estimate.
tau=torch.tensor([1.,2.,7.],dtype=DT);density=.5;rows=[]
for bits in itertools.product([0.,1.],repeat=3):
    mask=torch.tensor(bits,dtype=DT)
    paper=tau*mask/density
    actual=rescaled_masked_tensor(tau,mask,RescaleNorm.l1)
    rows.append({'mask':mask,'probability':.125,'paper_1_over_d':paper,'mergekit_l1':actual})
paper_mean=sum(r['probability']*r['paper_1_over_d'] for r in rows)
actual_mean=sum(r['probability']*r['mergekit_l1'] for r in rows)
torch.manual_seed(2026)
result['dare']={'tau':tau,'density':density,'all_masks':rows,'paper_expectation':paper_mean,
    'mergekit_l1_expectation':actual_mean,
    'seeded_library_draw':bernoulli(tau,density,RescaleNorm.l1)}

# Each five-value gradient is interpolated over layer position layer/31.
settings=[ConditionalParameter(filter='self_attn',value=[0,.5,.3,.7,1]),
          ConditionalParameter(filter='mlp',value=[1,.5,.7,.3,0]),
          ConditionalParameter(value=.5)]
schedule=[]
for layer in range(32):
    row={'layer':layer,'layer_position':layer/31}
    for kind in ['self_attn','mlp','input_layernorm']:
        row[kind]=evaluate_setting(f'model.layers.{layer}.{kind}.weight',
                                  settings,t=layer/31,validate=float)
    schedule.append(row)
result['layer_schedule']=schedule

# Actual SLERP kernel, both equal and unequal endpoint norms.
slerp={}
for name,va,vb in [('unit',[1.,0.],[0.,1.]),('unequal',[2.,0.],[0.,1.]),
                  ('antipodal',[1.,0.],[-1.,0.])]:
    va=torch.tensor(va,dtype=DT);vb=torch.tensor(vb,dtype=DT);path=[]
    for t in np.linspace(0,1,101):
        y=merge('slerp',[va,vb],0,t=float(t))
        path.append([float(t),*y.tolist(),float(y.norm())])
    slerp[name]={'A':va,'B':vb,'path':path}
result['slerp']=slerp

# Train two tiny experts from exactly the same nonzero starting weights.
torch.manual_seed(2026)
base2=torch.tensor([.5,.5],dtype=DT)
x=torch.linspace(-1,1,128,dtype=DT)
trained=[];logs=[]
for feature,target in [(0,2.),(1,-3.)]:
    model=torch.nn.Linear(2,1,bias=False,dtype=DT)
    with torch.no_grad():model.weight.copy_(base2[None])
    inputs=torch.zeros((128,2),dtype=DT);inputs[:,feature]=x
    y=target*x
    opt=torch.optim.SGD(model.parameters(),lr=.2)
    log=[]
    for step in range(200):
        opt.zero_grad();loss=((model(inputs).squeeze(-1)-y)**2).mean()
        loss.backward();opt.step()
        if step%20==0 or step==199:log.append({'step':step+1,'mse':loss.item()})
    trained.append(model.weight.detach().squeeze(0).clone());logs.append(log)
grid=torch.linspace(-1,1,25,dtype=DT)
xx,yy=torch.meshgrid(grid,grid,indexing='ij')
test=torch.stack([xx.reshape(-1),yy.reshape(-1)],dim=1)
target=test@torch.tensor([2.,-3.],dtype=DT)
models={'base':base2,'expert_A':trained[0],'expert_B':trained[1],
        'linear_half':merge('linear',trained,weight=[.5,.5]),
        'task_arithmetic':merge('task_arithmetic',[base2,*trained],0,weight=[1.,1.]),
        'ties_shared_base':merge('ties',[base2,*trained],0,weight=[1.,1.],density=[.5,.5]),
        'ties_base_A_half_density':merge('ties',trained,0,weight=[.2],density=[.5])}
modelrows=[]
for name,w in models.items():
    pred=test@w
    modelrows.append({'name':name,'weights':w,'joint_mse':((pred-target)**2).mean().item(),
                     'A_mse':(((w[0]-2)*grid)**2).mean().item(),
                     'B_mse':(((w[1]+3)*grid)**2).mean().item()})
coeffs=np.linspace(0,1.5,61);surface=np.empty((len(coeffs),len(coeffs)))
for i,alpha in enumerate(coeffs):
    for j,beta in enumerate(coeffs):
        w=base2+alpha*(trained[0]-base2)+beta*(trained[1]-base2)
        surface[j,i]=((test@w-target)**2).mean().item()
np.savez(OUT/'toy-data.npz',coefficients=coeffs,mse_surface=surface,test=test.numpy(),
         target=target.numpy(),expert_A=trained[0].numpy(),expert_B=trained[1].numpy())
result['trained_toy']={'architecture':'torch.nn.Linear(2,1,bias=False)',
    'parameter_count':2,'base':base2,'train_samples_per_expert':128,'steps':200,
    'optimizer':'SGD lr=0.2','test_grid_points':625,'test_axis':[-1,1],
    'target':'2*x1 - 3*x2','logs':logs,'models':modelrows}

# Execute the original notebook extraction function on invented outputs.
nb=json.loads((ROOT/'sources/code/morning-merging2026-hw7.ipynb').read_text(encoding='utf-8'))
src=''.join(nb['cells'][17]['source']);tree=ast.parse(src)
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='extract_number')
scope={'re':__import__('re')}
exec(compile(ast.Module(body=[node],type_ignores=[]),'<original HW7 cell 17>','exec'),scope)
texts=['答え: 42','答え： 42','答え: 12。確認すると答え: 15',
       '答え: -12','答え: 3.5','答え: 1,234','計算では18、確認回数は2',
       '答え: ００７','答えは七です。']
result['parser']=[{'raw':s,'predicted':scope['extract_number'](s)} for s in texts]

# Closed-form Gaussian optimal transport from LS-Merge equation (2).
rng=np.random.default_rng(2026)
source=rng.normal(size=(1000,2))@np.diag([2.,.5])+[3.,-1.]
angle=.7;rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
target_points=rng.normal(size=(1000,2))@np.diag([1.2,.7])@rot.T+[-1.,1.]
ms=source.mean(0);mt=target_points.mean(0)
cs=np.cov(source,rowvar=False,bias=True);ct=np.cov(target_points,rowvar=False,bias=True)
def symmetric_power(matrix,power):
    values,vectors=np.linalg.eigh(matrix)
    return (vectors*(values**power))@vectors.T
cs_half=symmetric_power(cs,.5);cs_invhalf=symmetric_power(cs,-.5)
A=cs_invhalf@symmetric_power(cs_half@ct@cs_half,.5)@cs_invhalf
mapped=(source-ms)@A.T+mt
np.savez(OUT/'ot-data.npz',source=source,target=target_points,mapped=mapped)
result['gaussian_ot']={'samples_per_cloud':1000,'covariance_ddof':0,'A':A,
    'source_mean':ms,'target_mean':mt,'mapped_mean':mapped.mean(0),
    'source_covariance':cs,'target_covariance':ct,
    'mapped_covariance':np.cov(mapped,rowvar=False,bias=True),
    'mean_max_abs_error':np.max(np.abs(mapped.mean(0)-mt)),
    'covariance_max_abs_error':np.max(np.abs(np.cov(mapped,rowvar=False,bias=True)-ct))}
result=plain(result)
(OUT/'examples.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'versions':result['versions'],'ties_delta':result['operators']['ties_delta'],
                 'sce_delta':result['operators']['sce_delta'],'dare_expectation':result['dare']['mergekit_l1_expectation'],
                 'toy_results':result['trained_toy']['models'],'parser':result['parser'],
                 'ot_mean_error':result['gaussian_ot']['mean_max_abs_error'],
                 'ot_covariance_error':result['gaussian_ot']['covariance_max_abs_error']},ensure_ascii=False,indent=2))
