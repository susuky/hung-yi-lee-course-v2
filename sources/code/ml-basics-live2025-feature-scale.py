from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
nb=json.loads((ROOT/'sources/code/genai-ml2025-basicml.ipynb').read_text(encoding='utf-8'))
data={'np':np}
exec(''.join(nb['cells'][3]['source']),data)
pages=data['page_2024'].astype(float)
words=data['word_2024'].astype(float)
duration=data['duration_2024'].astype(float)
val_pages=data['page_2025'].astype(float)
val_words=data['word_2025'].astype(float)
val_duration=data['duration_2025'].astype(float)
records=[]
for feature,extra,val_extra,rates in [
 ('total_words',words,val_words,[1e-4,1e-7]),
 ('words_per_page',words/pages,val_words/val_pages,[1e-4])
]:
 A=np.column_stack([pages,extra,np.ones_like(pages)])
 A_val=np.column_stack([val_pages,val_extra,np.ones_like(val_pages)])
 H=2*A.T@A/len(A)
 eigen=np.linalg.eigvalsh(H)
 for lr in rates:
  theta=np.array([1.,1.,15.])
  error=A@theta-duration
  initial_loss=float(np.mean(error**2))
  initial_gradient=2*A.T@error/len(A)
  first_update=-lr*initial_gradient
  loss_records=[initial_loss]
  first_nonfinite_loss=None
  first_nonfinite_parameter=None
  first_nan_parameter=None
  with np.errstate(over='ignore',invalid='ignore'):
   for step in range(1,10001):
    error=A@theta-duration
    gradient=2*A.T@error/len(A)
    theta-=lr*gradient
    error_after=A@theta-duration
    loss=float(np.mean(error_after**2))
    if step<=10:loss_records.append(loss if np.isfinite(loss) else str(loss))
    if not np.isfinite(loss) and first_nonfinite_loss is None:first_nonfinite_loss=step
    if not np.all(np.isfinite(theta)) and first_nonfinite_parameter is None:first_nonfinite_parameter=step
    if np.any(np.isnan(theta)):
     first_nan_parameter=step
     break
  final_loss=float(np.mean((A@theta-duration)**2))
  validation_loss=float(np.mean((A_val@theta-val_duration)**2))
  records.append({
   'feature':feature,'learning_rate':lr,'initial_parameters':[1.,1.,15.],
   'feature_min':float(extra.min()),'feature_max':float(extra.max()),
   'hessian':H.tolist(),'hessian_eigenvalues':eigen.tolist(),
   'fixed_step_stability_upper_bound':float(2/eigen[-1]),
   'initial_loss':initial_loss,'initial_gradient':initial_gradient.tolist(),
   'first_update':first_update.tolist(),'first_10_loss_values':loss_records,
   'first_nonfinite_loss_step':first_nonfinite_loss,
   'first_nonfinite_parameter_step':first_nonfinite_parameter,
   'first_nan_parameter_step':first_nan_parameter,
   'executed_steps':step,
   'last_parameters':theta.tolist() if np.all(np.isfinite(theta)) else [str(x) for x in theta],
   'final_loss':final_loss if np.isfinite(final_loss) else str(final_loss),
   'validation_loss':validation_loss if np.isfinite(validation_loss) else str(validation_loss)
  })
out={'python':sys.version.split()[0],'numpy':np.__version__,'data_source':'sources/code/genai-ml2025-basicml.ipynb, cell 4 (one-based)','training_samples':18,'validation_samples':5,'runs':records}
path=ROOT/'sources/notes/ml-basics-live2025-feature-scale-20261112.json'
path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
