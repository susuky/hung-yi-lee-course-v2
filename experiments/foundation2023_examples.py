from pathlib import Path
import json, math
from collections import Counter
probabilities=[0.8,0.6,0.9,0.7,0.5,0.8]
masked_loss=sum(-math.log(p) for p in probabilities)/len(probabilities)
answers=[18,18,26,18,26]
counts=Counter(answers)
candidates=[(5,10,15),(8,16,6),(16,8,6)]
checks=[{'chickens':x,'ducks':y,'rabbits':z,'total':x+y+z,'legs':2*x+2*y+4*z,'ratio_ok':x==2*y} for x,y,z in candidates]
results={'response_token_probabilities':probabilities,'response_mean_nll':masked_loss,'vote_counts':dict(counts),'vote_answer':counts.most_common(1)[0][0],'vote_share':counts.most_common(1)[0][1]/len(answers),'chicken_checks':checks,'score_ratios':{'vicuna_vs_chatgpt':649/652,'gpt4_vs_chatgpt':613/521},'gpu_hours':8*3}
Path('sources/notes/foundation2023-examples-results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(results,ensure_ascii=False,indent=2))
