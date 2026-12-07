from pathlib import Path
import json,math,itertools
from fractions import Fraction
U=[[2.,0.],[0.,1.5]];potts=[]
for y in itertools.product([0,1],repeat=2):
 f=sum(U[i][y[i]] for i in range(2))+int(y[0]==y[1]);loss=sum(y)
 potts.append(dict(labels=list(y),score=f,hamming_loss=loss,loss_augmented_score=f+loss))
E=[0.,1.,2.];z=sum(math.exp(-e) for e in E);p=[math.exp(-e)/z for e in E]
R={'origin':'Explicit supplementary worked examples; input values appear in the questions.',
'potts_two_nodes':{'unary':U,'equal_pair_reward':1,'gold':[0,0],'rows':potts,'required_slack_for_01':1.5},
'box_iou':{'gold':[0,0,2,2],'candidate':[1,0,3,2],'intersection':2,'union':6,'iou_fraction':'1/3','loss_fraction':'2/3'},
'kernel_difference':{'x':[2,-1],'gold_feature':[0,0,2,-1],'wrong_feature':[2,-1,0,0],'difference':[-2,1,2,-1],'squared_norm':10},
'discrete_energy':{'theta':1,'a':[0,1,2],'energies':E,'probabilities':p,'Z':z,'gold_index':0,'nll':math.log(z),'gradient_theta':-sum(a*b for a,b in zip(E,p))},
'alignment_score':{'operation_counts':[6,1,1],'weights':[3,-1,-2],'score':15},
'alignment_quality':{'reference':[[1,1],[2,2],[3,3],[4,4]],'prediction':[[1,1],[6,2],[8,3]],'Q':.25,'Q4':.5,'loss_Q':.75,'loss_Q4':.5}}
Path(__file__).with_name('worked-results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(R,ensure_ascii=False))
