from pathlib import Path
from copy import deepcopy
import json
import sys

ROOT=Path(__file__).resolve().parent
LAB=ROOT/'assets/labs/conference_asr_separation_2020'
sys.path.insert(0,str(LAB))
from asr_embedding import calculate

head={'vocabulary':['how','what','are','you'],'h':[.6,-.4],
      'E':[[1.,0.],[.8,.6],[0.,1.],[-.6,.8]],'target':0,'lambda_reg':.7,'lambda_f':.3,'tau':.4,'learning_rate':.03,
      'parameters':{'W':[[.4,-.2],[-.3,.5],[.2,.1],[-.1,-.4]],'b':[.1,-.05,.02,0.],
                    'B1':[[.5,.2],[-.4,.6],[.3,-.5]],'c1':[.1,-.1,.05],
                    'B2':[[.7,-.2,.3],[.1,.5,-.4]],'c2':[.08,.12]}}
high={'columns':['clean Dev','clean Test','other Dev','other Test','LM clean Dev','LM clean Test','LM other Dev','LM other Test'],
      'rows':{'baseline':[13.41,14.28,37.95,40.03,11.18,12.37,36.84,38.96],
              'skipgram_reg':[12.23,12.78,36.72,38.54,10.79,11.62,35.72,38.13],
              'skipgram_fused':[12.36,13.06,37.02,38.69,10.62,11.95,35.99,38.00],
              'cbow_reg':[12.67,13.08,38.11,39.26,11.50,12.19,37.92,39.59],
              'bert_reg':[11.84,12.82,36.12,38.38,10.56,11.79,35.54,38.01]},
      'baseline':'baseline','candidate':'skipgram_reg'}
low={'columns':['Dev','Test','LM Dev','LM Test'],
     'rows':{'baseline':[21.7,22.3,19.1,19.9],'regularization':[20.4,21.5,18.5,19.3],
             'fused':[20.2,21.2,18.2,19.1]},'baseline':'baseline','candidate':'fused'}
config={'E01':deepcopy(head),'E02':deepcopy(head),
 'E03':{'vocabulary':['how','what','are','you'],'p_phi':[.55,.25,.15,.05],'p_theta':[.15,.6,.2,.05],
        'target':1,'lambda_values':[0.,.1,.3,.4,.5,.75,1.]},
 'E04':{'vocabulary':['A','B','C'],'lambda_f':.2,'lm_weight':.3,'beam_widths':[1,2,3],
        'first':{'p_phi':[.45,.35,.2],'p_theta':[.4,.3,.3],'p_lm':[.4,.35,.25]},
        'second':[{'p_phi':[.34,.33,.33],'p_theta':[.36,.32,.32],'p_lm':[.34,.33,.33]},
                  {'p_phi':[.33,.34,.33],'p_theta':[.32,.36,.32],'p_lm':[.33,.34,.33]},
                  {'p_phi':[.95,.03,.02],'p_theta':[.9,.06,.04],'p_lm':[.8,.1,.1]}]},
 'E05':{'high':high,'low':low},
 'E06':{'hidden_size':512,'projection_hidden':256,'embedding_size':256,'vocabulary_size':5000,'bytes_per_scalar':4}}
custom=deepcopy(config)
for k in ['E01','E02']:
    custom[k].update({'h':[-.3,.7],'target':2,'lambda_reg':.35,'lambda_f':.6,'tau':.25,'learning_rate':.015})
    custom[k]['parameters']['c2']=[.15,.18]
custom['E03'].update({'p_phi':[.45,.35,.15,.05],'p_theta':[.15,.25,.5,.1],'target':2,
                      'lambda_values':[0.,.2,.4,.5,.6,.8,1.]})
custom['E04']['lambda_f']=.6;custom['E04']['lm_weight']=.8
custom['E04']['first']['p_lm']=[.25,.3,.45]
custom['E05']['high'].update({'baseline':'skipgram_reg','candidate':'skipgram_fused'})
custom['E05']['low'].update({'baseline':'regularization','candidate':'fused'})
custom['E06'].update({'hidden_size':2,'projection_hidden':3,'embedding_size':2,'vocabulary_size':4})
dest=LAB/'asr-embedding';dest.mkdir(parents=True,exist_ok=True)
for mode,cfg in [('default',config),('custom',custom)]:
    results=calculate(cfg)
    for name,value in [('inputs',cfg),('results',results)]:
        (dest/f'{name}-{mode}.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(mode,results['E01']['loss_before'],results['E01']['loss_after'],results['E02']['loss_before'],results['E02']['loss_after'])
    print('beam',[(b['width'],b['winner'],b['equals_exhaustive']) for b in results['E04']['beams']])
