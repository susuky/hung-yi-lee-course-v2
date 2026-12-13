from pathlib import Path
import time, numpy as np, caffe
from caffe_support import lenet_text,save_json
caffe.set_mode_cpu()
out=Path("benchmark");out.mkdir(exist_ok=True)
netpath=out/"lenet.prototxt";netpath.write_text(lenet_text(),encoding="utf-8")
sp=out/"solver.prototxt"
sp.write_text('net: "%s"\ntype: "SGD"\nbase_lr: .01\nmomentum: .9\nweight_decay: .0005\nlr_policy: "inv"\ngamma: .0001\npower: .75\nrandom_seed: 771\nmax_iter: 1000\ndisplay: 0\nsnapshot: 0\nsolver_mode: CPU\n'%netpath,encoding="utf-8")
s=caffe.get_solver(str(sp))
x=np.random.RandomState(1).rand(64,1,28,28).astype(np.float32);y=(np.arange(64)%10).astype(np.float32)
s.net.set_input_arrays(x,y)
t=time.perf_counter();s.step(20);elapsed=time.perf_counter()-t
r={"steps":20,"seconds":elapsed,"param_count":sum(b.data.size for bs in s.net.params.values() for b in bs),"shapes":{k:list(v.data.shape) for k,v in s.net.blobs.items()},"loss":float(s.net.blobs["loss"].data)}
save_json(out/"result.json",r);print(r,flush=True)
