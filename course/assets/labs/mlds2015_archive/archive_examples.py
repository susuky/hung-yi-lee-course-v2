"""講義自訂實算：NTM、四格Viterbi與人臉屬性向量。Python標準函式庫即可執行。"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
def exact(x):
    if isinstance(x,F): return str(x)
    if isinstance(x,dict): return {str(k):exact(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [exact(v) for v in x]
    return x
M=[[F(1),F(2)],[F(3),F(4)]]
w=[F(1,4),F(3,4)];e=[F(1),F(1,2)];a=[F(2),F(-1)]
erased=[[v*(1-wi*ej) for v,ej in zip(row,e)] for row,wi in zip(M,w)]
written=[[v+wi*aj for v,aj in zip(row,a)] for row,wi in zip(erased,w)]
read=[sum(wi*row[j] for wi,row in zip(w,written)) for j in range(2)]
wc=[F(6,10),F(3,10),F(1,10)];previous=[F(1,10),F(2,10),F(7,10)];g=F(4,10)
mixed=[g*x+(1-g)*y for x,y in zip(wc,previous)]
shifted=[mixed[-1]]+mixed[:-1]
sharp=[v*v/sum(y*y for y in shifted) for v in shifted]
X=[(F(12,10),F(26,10)),(F(23,10),F(7,10)),(F(4,10),F(16,10)),(F(15,10),F(25,10))]
U={'A':(1,0),'B':(0,1),'C':(-1,1)}
T={('A','B'):F(2,10),('B','B'):F(3,10),('B','C'):F(-1,10)}
def unary(label,x):return sum(q*z for q,z in zip(U[label],x))
def score(y):
    return sum(unary(label,x) for label,x in zip(y,X))+sum(T.get((p,q),F(0)) for p,q in zip(y,y[1:]))
# 每格留下最佳分數與實際前綴；字典序只用來固定同分時的輸出。
dp={label:(unary(label,X[0]),label) for label in U}
trellis=[dp]
for x in X[1:]:
    dp={label:max((v+T.get((prev,label),F(0))+unary(label,x),path+label)
                  for prev,(v,path) in dp.items()) for label in U}
    trellis.append(dp)
best=max(dp.values())
all_paths=sorted([(score(y),''.join(y)) for y in product(U,repeat=len(X))],reverse=True)
pos=[(F(2),F(1)),(F(4),F(3))];neg=[(F(0),F(1)),(F(2),F(1))]
mean_pos=[sum(x[j] for x in pos)/len(pos) for j in range(2)]
mean_neg=[sum(x[j] for x in neg)/len(neg) for j in range(2)]
direction=[p-n for p,n in zip(mean_pos,mean_neg)]
latent=[F(1,2),F(-1)];edited=[z+F(1,2)*v for z,v in zip(latent,direction)]
result=exact({'provenance':'本講義自訂數值；四個輸入與ABBC特徵沿原Viterbi一頁稿，權重由講義指定。',
'ntm_write':{'old':M,'location_weights':w,'erase':e,'add':a,'after_erase':erased,'after_add':written,'read_same_weights':read},
'ntm_address':{'content':wc,'previous':previous,'gate':g,'mixed':mixed,'right_shift':shifted,'gamma':2,'sharpened':sharp},
'viterbi':{'input':X,'unary_weights':U,'transition_weights':{p+q:v for (p,q),v in T.items()},'trellis':trellis,'ABBC_score':score('ABBC'),'best_score':best[0],'best_path':best[1],'enumerated_paths':len(all_paths),'enumerated_best':all_paths[0],'all_paths':all_paths},
'attribute_vector':{'positive':pos,'negative':neg,'mean_positive':mean_pos,'mean_negative':mean_neg,'direction':direction,'latent':latent,'scale':F(1,2),'edited':edited}})
out=Path(__file__).with_name('results.json')
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'ntm_read':result['ntm_write']['read_same_weights'],'address':result['ntm_address']['sharpened'],'ABBC':result['viterbi']['ABBC_score'],'best':[result['viterbi']['best_path'],result['viterbi']['best_score']],'enumerated':result['viterbi']['enumerated_paths'],'latent':result['attribute_vector']['edited']},ensure_ascii=False))
