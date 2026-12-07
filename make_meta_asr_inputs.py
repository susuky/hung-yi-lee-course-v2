from pathlib import Path
from copy import deepcopy
import json

ROOT=Path(__file__).resolve().parent
P='20261123-conference-asr-separation-full'
LAB=ROOT/'assets/labs/conference_asr_separation_2020/meta_asr'
tables=json.loads((ROOT/f'sources/notes/{P}-meta-asr-original-tables.json').read_text())
tasks=[
 {'name':'language A','train_center':[-1,.8],'query_center':[-.8,.6],
  'train_hessian':[[2,.4],[.4,1]],'query_hessian':[[1.5,.2],[.2,1.2]]},
 {'name':'language B','train_center':[1.5,-.5],'query_center':[1.2,-.3],
  'train_hessian':[[.8,-.2],[-.2,2.5]],'query_hessian':[[1.2,-.1],[-.1,2]]},
]
base={
 'M01':{'symbols':['blank','A','B'],'logits':[[.1,.8,-.3],[-.2,.4,.7],[.3,-.1,.6]],'target':[1,2],
  'cer_cases':[{'reference':'CAT','hypothesis':'CUT'},{'reference':'ABA','hypothesis':'BA'},{'reference':'AA','hypothesis':'AAA'}]},
 'M02':{'theta':[.25,-.4],'inner_lr':.2,'outer_lr':.25,'tasks':tasks},
 'M03':{'encoder':[.3,-.2,.1],'inner_lr':.25,'outer_lr':.3,
  'tasks':[
   {'name':'language A','head':[.7,-.1],
    'support':{'x':[[1,.2],[-.3,.8]],'y':[1,0]},'query':{'x':[[.8,.4],[-.6,.5]],'y':[1,0]}},
   {'name':'language B','head':[-.6,.2],
    'support':{'x':[[.4,-1],[-.7,-.2]],'y':[0,1]},'query':{'x':[[.2,-.8],[-.5,-.4]],'y':[0,1]}}
  ]},
 'M04':{'theta':[.25,-.4],'inner_lr':.2,'outer_lr':.25,'pretrain_steps':6,'tasks':tasks,
  'target':{'center':[.1,-.2],'hessian':[[1.4,.3],[.3,1.8]],'learning_rate':.15,'adapt_steps':4}},
 'M05':{'languages':['Vi','Sw','Ta','Ku'],'checkpoints':[0,20000,40000,60000],
  'reference_characters':[100,200,80,120],
  'dev_errors':[[60,108,58,72],[54,90,55,68],[55,78,56,66],[51,84,54,69]],
  'test_reference_characters':[110,180,90,130],
  'test_errors':[[68,103,66,81],[62,87,61,75],[63,81,62,74],[59,85,60,77]],
  'selection':'macro_cer','adapt_epochs':{'FLP':18,'LLP':20}},
 'M06':{'tables':tables,'reference':'multi','focus_target':'Ku'}
}
custom=deepcopy(base)
custom['M01']['logits']=[[.2,.6,-.1],[.4,-.2,.3],[-.3,.8,.1],[.3,.4,-.2]]
custom['M01']['target']=[1,1]
custom['M01']['cer_cases']=[{'reference':'語音辨識','hypothesis':'語音識'},
 {'reference':'台語','hypothesis':'臺語'},{'reference':'AB','hypothesis':'ACB'}]
custom['M02']['theta']=[-.3,.5];custom['M02']['inner_lr']=.3;custom['M02']['outer_lr']=.2
custom['M03']['encoder']=[-.15,.4,-.05];custom['M03']['inner_lr']=.4;custom['M03']['outer_lr']=.2
custom['M03']['tasks'][0]['head']=[.9,.05];custom['M03']['tasks'][1]['head']=[-.45,-.1]
custom['M04']['theta']=[-.3,.5];custom['M04']['inner_lr']=.3;custom['M04']['outer_lr']=.2;custom['M04']['pretrain_steps']=5
custom['M04']['target']={'center':[.6,.8],'hessian':[[1.1,-.2],[-.2,1.6]],'learning_rate':.2,'adapt_steps':5}
custom['M05']['selection']='micro_cer';custom['M05']['reference_characters']=[100,500,50,150]
custom['M05']['dev_errors']=[[60,270,36,90],[54,230,34,84],[55,190,35,83],[51,215,33,86]]
custom['M06']['reference']='random';custom['M06']['focus_target']='Ta'
LAB.mkdir(parents=True,exist_ok=True)
for mode,data in [('default',base),('custom',custom)]:
 (LAB/f'inputs-{mode}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('M01–M06 default/custom inputs written')
