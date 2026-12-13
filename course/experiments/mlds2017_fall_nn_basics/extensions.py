"""Small deterministic supplements; reads the completed experiments."""
from pathlib import Path
import json
import numpy as np
from numerics import sigmoid, plain
ROOT=Path(__file__).resolve().parent
def shuffle_example():
    rows=[]
    for ys in [[1.,-1.],[-1.,1.]]:
        w=0.; trace=[dict(step=0,w=w)]
        for step,y in enumerate(ys,1):
            gradient=w-y
            w-=.1*gradient
            trace.append(dict(step=step,target=y,gradient=gradient,w=w))
        rows.append(dict(order=ys,learning_rate=.1,trace=trace,final_w=w,
                         full_mean_loss=float(np.mean(.5*(w-np.array([1.,-1.]))**2))))
    return dict(loss='0.5*(w-y)**2',initial_w=0.,rows=rows,full_batch_gradient_at_zero=0.)
def ridge_bump(x,y,k=12.,halfwidth=.5):
    rx=sigmoid(k*(x+halfwidth))-sigmoid(k*(x-halfwidth))
    ry=sigmoid(k*(y+halfwidth))-sigmoid(k*(y-halfwidth))
    return rx,ry,sigmoid(k*(rx+ry-1.5))
if __name__=='__main__':
    p=ROOT/'outputs/results.json';d=json.loads(p.read_text(encoding='utf-8'))
    d['shuffle']=shuffle_example()
    d['ridge_bump']={'steepness':12.,'halfwidth':.5,'output_threshold':1.5,
                     'ridge_formula':'sigmoid(k*(x+h))-sigmoid(k*(x-h))',
                     'bump_formula':'sigmoid(k*(ridge_x+ridge_y-1.5))'}
    p.write_text(json.dumps(plain(d),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'shuffle':d['shuffle'],'preserved_training_runs':len(d['xor_training'])},ensure_ascii=False))
