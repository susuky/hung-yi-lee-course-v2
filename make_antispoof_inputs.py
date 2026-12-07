from lesson_common import *
from copy import deepcopy
import sys
sys.path.insert(0,str(ROOT/'assets/labs/conference_asr_separation_2020'))
from antispoof import calculate

base={
 'D01': {'x':[.2,.1,-.1,.3,-.2,.4,0,-.3,.1], 'w':[.7,-.4,.6,-.3,.8,-.5,.2,.1,-.6],
         'b':-.1,'target':1,'epsilon':.3,'alpha':.12,'steps':4},
 'D02': {'spectrogram':[[1,2,1,3,2],[2,3,4,2,1],[3,4,30,3,2],[2,3,2,4,3],[1,2,3,2,1]]},
 'D03': {'rows':3,'cols':3,'x':[-.2,.1,-.1,.15,-.25,.05,-.05,.2,-.15],
         'w':[2,-1,2,-1,2,-1,2,-1,2],'b':-.3,'target':1,'epsilon':.45,'alpha':.18,'steps':4},
 'D04': {'x':[[-.6,.2,-.4],[-.2,.4,-.1],[.5,-.2,.3],[.2,.1,.6]],'y':[0,0,1,1],
         'w':[.8,-.4,.6],'b':.1,'epsilon':.2,'alpha':.12,'inner_steps':2,'outer_steps':3,
         'adversarial_weight':.5,'learning_rate':.3},
 'D05': {'comparison_reference':'adversarial','accuracy_percent':{
         'SENet':{'normal':[99.97,99.75],'adversarial':[48.32,92.40],'median':[82,93.74],
                  'mean':[82.39,93.76],'gaussian':[78.93,83.72]},
         'VGG':{'normal':[99.99,99.99],'adversarial':[37.06,98.60],'median':[92.72,98.96],
                'mean':[93.95,99.24],'gaussian':[84.39,87.22]}}},
 'D06': {'input_channels':1,'include_bias':True,'fc_widths':[4096,4096,2],'bytes_per_parameter':4}}
custom=deepcopy(base)
custom['D01'].update({'x':[-.1,.3,.2,-.2,.1,-.3,.4,0,.2], 'w':[.4,-.7,.3,-.5,.6,-.2,.1,.8,-.4],
                     'b':.25,'target':0,'epsilon':.25,'alpha':.09,'steps':4})
custom['D02']['spectrogram']=[[.2,.3,.4,.2,.1],[.4,.5,.6,.3,.2],[.6,.7,8,.4,.3],[.5,.4,.3,.2,.1],[.2,.3,.1,.2,.4]]
custom['D03'].update({'x':[.1,-.05,.2,-.1,.25,-.2,.15,0,.1],
                     'w':[-1.5,.8,-1.5,.8,-1.5,.8,-1.5,.8,-1.5],
                     'b':.5,'target':0,'epsilon':.3,'alpha':.11,'steps':4})
custom['D04'].update({'w':[.5,-.2,.9],'b':-.05,'epsilon':.25,'alpha':.15,
                     'outer_steps':2,'adversarial_weight':.7,'learning_rate':.2})
custom['D05']['comparison_reference']='median'
custom['D06'].update({'fc_widths':[512,128,2],'bytes_per_parameter':2})
for mode, data in [('default',base),('custom',custom)]:
 save(f'assets/labs/conference_asr_separation_2020/antispoof/inputs-{mode}.json',data)
 result=calculate(data)
 save(f'assets/labs/conference_asr_separation_2020/antispoof/results-{mode}.json',result)
 print(mode,'targeted loss',result['D01']['targeted_descent']['initial']['loss'],result['D01']['targeted_descent']['final']['loss'])
 print('filtered probabilities',[(x['name'],x['filtered']['p_bonafide']) for x in result['D03']['evaluations']])
 print('training',[(x['loss'],x['after_fixed_batch_loss']) for x in result['D04']['trace']])
 print('parameters',result['D06']['parameters'])
