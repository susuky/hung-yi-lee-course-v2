from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import importlib.util,json,numpy as np
spec=importlib.util.spec_from_file_location('intro',Path('experiments/machine_learning_introduction2017.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
out=m.OUT/'assignment-sum-loss';out.mkdir(exist_ok=True)
a=np.load(m.OUT/'data.npz');groups={s:{k:a[s+'_'+k]for k in ['x','y','meta']}for s in ['train','validation','test','official240']}
N=len(groups['train']['y']);records=[]
for kind in ['pm','all']:
 for lag in [9,5]:
  for lam_sse in [.1,.01,.001,.0001]:
   r=m.train_linear(groups,kind,lag,lam_sse/N,5000,out)
   old=r['id'];new=f'linear-{kind}{lag}-sse-lambda{lam_sse:g}'
   (out/(old+'.npz')).rename(out/(new+'.npz'));(out/(old+'.json')).unlink()
   r.update(id=new,lambda_sse=lam_sse,lambda_mse_equivalent=lam_sse/N,loss_convention='SSE + lambda_sse * sum(raw coefficients squared), including bias; divide the whole objective by N for the GD implementation.',objective_trace_scale='(SSE + lambda_sse * raw coefficient norm squared)/N',role='Original homework report SSE convention, on the lesson fixed month split.')
   n=np.load(out/(new+'.npz'));ref={}
   for split in groups:
    x=m.feature(groups[split]['x'],kind,lag);z=np.column_stack([np.ones(len(x)),(x-n['mu'])/n['scale']]);ref[split]=m.metrics(groups[split]['y'],z@n['exact_reference'])
   r['exact_reference_metrics']=ref
   m.save_json(out/(new+'.json'),r);records.append(r)
m.save_json(out/'results.json',{'models':records,'model_count':len(records),'optimizer_updates':sum(r['steps']for r in records),'training_samples':N,'original_report_pdf':'sources/pdf/ml2017-hw1-report.pdf','reference_equation':'The report Q4 displays sum_n (y_n-x_n dot w)^2; regularization numeric scales are made explicit.','lambda_relation':'lambda_MSE=lambda_SSE/N','data_split':m.SPLIT_MONTHS})
print('COMPLETE',json.dumps({'models':len(records),'updates':sum(r['steps']for r in records),'ranges':{kind+str(lag):[{'lambda_sse':r['lambda_sse'],'validation_rmse':r['metrics']['validation']['rmse'],'test_rmse':r['metrics']['test']['rmse'],'official240_rmse':r['metrics']['official240']['rmse']}for r in records if r['kind']==kind and r['lag']==lag]for kind in ['pm','all']for lag in [9,5]}}),flush=True)
