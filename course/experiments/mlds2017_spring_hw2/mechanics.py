"""Inspect the recurrent computation and perform one scheduled-sampling update."""
from pathlib import Path
import json
import numpy as np
from core import ROOT,tf,PAD,BOS,load_data,load_features,encode_caption,build_model,restored_model,token_loss

def scheduled_training_step(teacher_probability=.5,seed=123):
    data=load_data()
    ids=data["splits"]["train"][:8]
    features=load_features(ids)
    pairs=[encode_caption(data["references"][i][0],data["vocab"]) for i in ids]
    previous=np.stack([p[0] for p in pairs])
    target=np.stack([p[1] for p in pairs])
    model=restored_model("attention")
    before=[x.numpy().copy() for x in model.trainable_variables]
    optimizer=tf.keras.optimizers.Adam(learning_rate=.001)
    rng=np.random.default_rng(seed)
    incoming=np.full(len(ids),BOS,dtype=np.int32)
    used=[];teacher_choices=[];logits_rows=[]
    with tf.GradientTape() as tape:
        memory,state=model.encode(tf.constant(features))
        for t in range(previous.shape[1]):
            used.append(incoming.tolist())
            logits,state,_=model.step(tf.constant(incoming),state,memory)
            logits_rows.append(logits)
            # Choosing an integer token is outside the differentiable path.
            scores=logits.numpy()
            scores[:,[PAD,BOS]]=-np.inf
            predicted=scores.argmax(axis=1).astype(np.int32)
            choose=rng.random(len(ids))<teacher_probability
            teacher_choices.append(choose.tolist())
            incoming=np.where(choose,target[:,t],predicted).astype(np.int32)
        loss,_,count=token_loss(tf.stack(logits_rows,axis=1),target)
    gradients=tape.gradient(loss,model.trainable_variables)
    assert all(g is not None and np.isfinite(tf.convert_to_tensor(g).numpy()).all() for g in gradients)
    norm=float(tf.linalg.global_norm(gradients).numpy())
    optimizer.apply_gradients(zip(gradients,model.trainable_variables))
    changes=[x.numpy()-old for x,old in zip(model.trainable_variables,before)]
    change=float(np.sqrt(sum(np.square(d.astype(np.float64)).sum() for d in changes)))
    used=np.asarray(used).T
    choices=np.asarray(teacher_choices,dtype=bool).T
    valid_next=target[:,1:]!=PAD
    result={"teacher_probability":teacher_probability,"seed":seed,"videos":ids,
            "optimizer":"Adam","learning_rate":.001,"updates":int(optimizer.iterations.numpy()),
            "token_cross_entropy":float(loss.numpy()),"valid_targets":int(count.numpy()),
            "global_gradient_norm":norm,"parameter_change_l2":change,
            "valid_next_input_choices":int(valid_next.sum()),
            "truth_choices":int((choices[:,:-1]&valid_next).sum()),
            "model_choices":int((~choices[:,:-1]&valid_next).sum()),
            "first_example_used_inputs":[data["vocab"][i] for i in used[0,:int((target[0]!=PAD).sum())]],
            "first_example_target":[data["vocab"][i] for i in target[0] if i!=PAD],
            "saved_weights_changed":False}
    return result

def main():
    data=load_data();ids=data["splits"]["train"][:2]
    features=load_features(ids)
    pairs=[encode_caption(data["references"][i][0],data["vocab"]) for i in ids]
    previous=np.stack([p[0] for p in pairs]);target=np.stack([p[1] for p in pairs])
    result={}
    for use_attention in [False,True]:
        model=build_model(use_attention)
        with tf.GradientTape() as tape:
            full,alpha=model((features,previous),training=True)
            loss,_,_=token_loss(full,target)
        gradients=tape.gradient(loss,model.trainable_variables)
        assert all(g is not None and np.isfinite(tf.convert_to_tensor(g).numpy()).all() for g in gradients)
        memory,state=model.encode(tf.constant(features))
        rows=[]
        for t in range(previous.shape[1]):
            logits,state,_=model.step(tf.constant(previous[:,t]),state,memory);rows.append(logits.numpy())
        difference=float(np.max(np.abs(full.numpy()-np.stack(rows,axis=1))))
        predicted,_=model.greedy(tf.constant(features))
        result["attention" if use_attention else "s2vt"]={
            "vectorized_vs_step_max_abs":difference,"loss":float(loss.numpy()),"parameters":model.count_params(),
            "attention_sum_error":float(np.max(np.abs(alpha.numpy().sum(axis=-1)-1))) if use_attention else None,
            "gradient_norms":{v.path:float(tf.linalg.global_norm([g]).numpy()) for v,g in zip(model.trainable_variables,gradients)},
            "greedy_shape":list(predicted.shape)}
    result["scheduled_training_update"]=scheduled_training_step()
    (ROOT/"outputs/mechanisms.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result

if __name__=="__main__":main()
