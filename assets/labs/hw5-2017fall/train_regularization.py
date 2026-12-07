from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'experiments'))
from matrix_factorization2017 import OUT,train_one,write_json
results=[]
for lam in [.02,.1]:
    cfg={'name':'bias32-lambda'+str(lam),'kind':'dot','k':32,'bias':True,'lambda':lam}
    for seed in [17,29,43]:
        results.append(train_one('course-random',cfg,seed))
        write_json(OUT/'regularization-followup-progress.json',results)
write_json(OUT/'regularization-followup.json',{'reason':'The already observed validation curves of 32-dimensional models at lambda .002 increase after early epochs; two stronger coefficients were fixed before inspecting their test scores. Original runs are retained.','models':results,'model_count':len(results),'updates':sum(x['updates'] for x in results)})
print('FOLLOWUP COMPLETE',len(results),sum(x['updates'] for x in results),flush=True)
