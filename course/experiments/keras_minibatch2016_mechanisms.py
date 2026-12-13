"""Small mechanisms for the 2016 Keras lesson. All arrays and timing samples are saved."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]: os.environ.setdefault(key,"1")
os.environ.setdefault("KERAS_BACKEND","torch")
import json,time,platform
import numpy as np
import torch,keras
from threadpoolctl import threadpool_limits,threadpool_info
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/keras-mini-batch-2016"
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def main():
    x=np.array([1.,2.]);y=np.array([1.,0.]);w0=0.;eta=.1
    g=(w0*x-y)*x
    orders=[]
    for order in [[0,1],[1,0]]:
        w=w0;steps=[]
        for i in order:
            grad=(w*x[i]-y[i])*x[i];before=w;w-=eta*grad
            steps.append({"sample":i,"w_before":before,"gradient":grad,"w_after":w})
        orders.append({"order":order,"steps":steps,"final_w":w,"full_mean_loss":float(.5*np.mean((w*x-y)**2))})
    toy={"x":x.tolist(),"y":y.tolist(),"w0":w0,"lr":eta,"loss":"0.5*(w*x-y)^2",
         "fixed_sample_gradients":g.tolist(),"mean_gradient":float(g.mean()),
         "batch_mean_w":float(w0-eta*g.mean()),"sum_with_same_lr_w":float(w0-eta*g.sum()),
         "sum_with_lr_divided_by_m_w":float(w0-eta/len(x)*g.sum()),"sequential":orders}
    X=np.array([[1.,2.],[3.,4.],[-1.,2.]])
    K=np.array([[2.,-1.,.5],[1.,3.,-2.]])
    b=np.array([.5,0.,1.]);Z=X@K+b
    labels=np.array([0,1,2]);scaled=.2*Z
    exp=np.exp(scaled-scaled.max(1,keepdims=True));p=exp/exp.sum(1,keepdims=True)
    delta=(p-np.eye(3)[labels])/3
    matrix={"X":X.tolist(),"kernel":K.tolist(),"bias":b.tolist(),"Z":Z.tolist(),
            "column_convention_result":(K.T@X.T+b[:,None]).tolist(),
            "scaled_logits":scaled.tolist(),"labels":labels.tolist(),"probabilities":p.tolist(),
            "mean_ce":float(-np.log(p[np.arange(3),labels]).mean()),
            "delta":delta.tolist(),"kernel_gradient":(X.T@delta).tolist(),
            "bias_gradient":delta.sum(0).tolist()}
    # The logits here are X @ (0.2 K) + 0.2 b: derivatives are with respect to that scaled kernel/bias.
    adapter_records={}
    from keras.src.trainers.data_adapters.array_data_adapter import ArrayDataAdapter
    for shuffle in [False,True]:
        keras.utils.set_random_seed(101)
        ids=np.arange(11,dtype="float32")[:,None]
        ad=ArrayDataAdapter(ids,np.arange(11,dtype="int64"),batch_size=4,shuffle=shuffle)
        loader=ad.get_torch_dataloader()
        epochs=[]
        for _ in range(2):
            batches=[]
            for xx,yy in loader:
                batches.append({"ids":xx[:,0].tolist(),"labels":yy.tolist()})
            epochs.append(batches)
        adapter_records[str(shuffle)]=epochs
    rng=np.random.default_rng(113)
    tx=rng.normal(size=(2048,784)).astype("float32")
    wk=rng.normal(0,.05,size=(784,64)).astype("float32");bb=np.zeros(64,dtype="float32")
    timing=[]
    with threadpool_limits(limits=1):
        reference=tx@wk+bb
        for bs in [1,8,32,128,512,2048]:
            elapsed=[]
            for trial in range(8):
                start=time.perf_counter()
                z=np.concatenate([tx[j:j+bs]@wk+bb for j in range(0,len(tx),bs)])
                sec=time.perf_counter()-start
                if trial: elapsed.append(sec)
            timing.append({"batch":bs,"calls":int(np.ceil(len(tx)/bs)),"seconds":elapsed,
                           "median_ms":1000*float(np.median(elapsed)),
                           "max_abs_vs_one_matmul":float(np.max(np.abs(z-reference)))})
    arrays={"matrix_X":X,"matrix_K":K,"matrix_b":b,"matrix_Z":Z,
            "timing_X":tx,"timing_kernel":wk,"timing_bias":bb,"timing_reference":reference}
    # A four-word, binary bag-of-words example: duplicates and word order disappear.
    vocab=["stock","president","wins","rises"]
    sentences=[["stock","rises","president","wins"],["president","wins","stock","rises"],
               ["stock","stock","rises"]]
    binary=[];counts=[]
    for words in sentences:
        c=np.array([words.count(w) for w in vocab]);counts.append(c.tolist());binary.append((c>0).astype(int).tolist())
    result={"toy_order":toy,"matrix":matrix,"array_adapter":adapter_records,
            "batch_timing":{"N":2048,"D":784,"H":64,"dtype":"float32","repeats":7,"warmup":1,
              "device":"CPU","numpy":np.__version__,"python":platform.python_version(),
              "threadpool":threadpool_info(),"rows":timing},
            "bag_of_words":{"vocabulary":vocab,"sentences":sentences,"counts":counts,"binary":binary}}
    np.savez_compressed(OUT/"mechanisms.npz",**arrays)
    save(OUT/"mechanisms.json",result)
    print(json.dumps({"toy":toy,"matrix":matrix,"shuffle":adapter_records,"timings":timing}),flush=True)
if __name__=="__main__":main()
