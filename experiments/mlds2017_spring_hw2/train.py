from pathlib import Path
import argparse,json,time
import numpy as np
from core import tf,ROOT,build_model,load_data,load_features,encode_caption,token_loss,greedy_captions
from metrics import evaluate

def train_model(name,epochs=100,seed=20170324):
    data=load_data();vocab=data["vocab"];refs=data["references"]
    train_ids=data["splits"]["train"];dev_ids=data["splits"]["dev"]
    features=load_features(train_ids);dev_features=load_features(dev_ids)
    model=build_model(name=="attention",seed)
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001)
    @tf.function
    def update(x,previous,target):
        with tf.GradientTape() as tape:
            logits,_=model((x,previous),training=True)
            loss,numerator,count=token_loss(logits,target)
        gradients=tape.gradient(loss,model.trainable_variables)
        optimizer.apply_gradients(zip(gradients,model.trainable_variables))
        return numerator,count
    rng=np.random.default_rng(seed);history=[];best=-1.;best_epoch=0;start=time.time()
    for epoch in range(1,epochs+1):
        order=rng.permutation(len(train_ids));total=0.;tokens=0.
        chosen={int(i):int(rng.integers(len(refs[train_ids[int(i)]]))) for i in order}
        for begin in range(0,len(order),16):
            ix=order[begin:begin+16]
            pairs=[encode_caption(refs[train_ids[int(i)]][chosen[int(i)]],vocab) for i in ix]
            previous=np.stack([p[0] for p in pairs]);target=np.stack([p[1] for p in pairs])
            numerator,count=update(features[ix],previous,target)
            total+=float(numerator.numpy());tokens+=float(count.numpy())
        row={"epoch":epoch,"updates":int(optimizer.iterations.numpy()),"train_token_cross_entropy":total/tokens,
             "caption_draws":len(train_ids),"target_tokens":int(tokens),"seconds":round(time.time()-start,3)}
        if epoch==1 or epoch%5==0:
            captions,_,_=greedy_captions(model,dev_features,vocab)
            score=evaluate(dev_ids,captions,refs)
            row.update(dev_caption_average=score["caption_average"],dev_joint_multireference=score["joint_multireference"],
                       dev_captions=captions)
            if score["caption_average"]>best:
                best=score["caption_average"];best_epoch=epoch
                model.save_weights(ROOT/"weights"/(name+"-best.weights.h5"))
            print(json.dumps({"model":name,**{k:v for k,v in row.items() if k!="dev_captions"}},ensure_ascii=False),flush=True)
        history.append(row)
    model.save_weights(ROOT/"weights"/(name+"-last.weights.h5"))
    record={"model":name,"seed":seed,"epochs":epochs,"updates":int(optimizer.iterations.numpy()),
      "caption_draws":len(train_ids)*epochs,"train_videos":len(train_ids),"dev_videos":len(dev_ids),
      "parameters":model.count_params(),"projection":64,"hidden":96,"embedding":64,"vocabulary":len(vocab),
      "visual_steps":80,"max_caption_words":28,"prediction_steps":29,"batch_size":16,"learning_rate":0.001,
      "optimizer":"Adam, default beta1=.9 beta2=.999 epsilon=1e-7; no clipping or dropout.",
      "caption_sampling":"One uniformly drawn reference per training video per epoch; deterministic seed and same draws for both models.",
      "selection":"Highest validation macro average of per-reference BLEU-1; evaluation at epoch 1 and every 5 epochs; first best wins.",
      "best_epoch":best_epoch,"best_dev_caption_average":best,"seconds":round(time.time()-start,3),
      "tensorflow":tf.__version__,"history":history}
    (ROOT/"outputs"/(name+"-training.json")).write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print("FINISHED",json.dumps({k:v for k,v in record.items() if k!="history"},ensure_ascii=False),flush=True)
    return record

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--epochs",type=int,default=100);ap.add_argument("--model",choices=["s2vt","attention","both"],default="both")
    args=ap.parse_args()
    for name in (["s2vt","attention"] if args.model=="both" else [args.model]):
        train_model(name,args.epochs)
