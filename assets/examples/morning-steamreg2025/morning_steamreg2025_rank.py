import sys,json,pathlib,numpy as np
sys.path.insert(0,'experiments')
from morning_steamreg2025_mechanics import read_rows,numeric_matrix,split_indices,DEFAULT,SELECTED
rows=read_rows('train');tr,dv=split_indices(len(rows),False)
out={}
for name,features in [('default',DEFAULT),('selected',SELECTED)]:
 X=numeric_matrix(rows,features)[tr]
 D=np.column_stack([np.ones(len(X)),X])
 out[name]={'features':features,'shape':list(D.shape),'rank':int(np.linalg.matrix_rank(D)),
            'singular_values':np.linalg.svd(D,compute_uv=False).tolist()}
p=pathlib.Path('experiments/output/morning-steamreg2025/linear-rank.json')
p.write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out))
