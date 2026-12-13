"""Train the two HW0 teaching models on a fixed 55k/5k MNIST split."""
import json, time, platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
from mnist_lab import ROOT, load_data, split_indices, tensors, make_model, evaluate, write_predictions

def simple_stats(r):
    return {k:r[k] for k in ("nll","accuracy","correct")}

def snapshot(model):
    return {k:v.detach().clone() for k,v in model.state_dict().items()}

def run(epochs=10):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out=ROOT/"outputs";out.mkdir(exist_ok=True)
    images,labels,test_images,test_labels=load_data()
    train_ids,val_ids=split_indices(labels)
    np.savez_compressed(out/"split-indices.npz",train=train_ids,validation=val_ids)
    x,y=tensors(images,labels)
    xtrain,ytrain=x[train_ids],y[train_ids]
    xval,yval=x[val_ids],y[val_ids]
    # Test tensors are evaluated after validation has selected a checkpoint.
    xtest,ytest=tensors(test_images,test_labels)
    rng=np.random.default_rng(3017)
    orders=np.stack([rng.permutation(len(train_ids)).astype(np.int32) for _ in range(epochs)])
    np.savez_compressed(out/"epoch-orders.npz",order=orders)
    metadata={
        "seed":2017,"split_seed":2017,"order_seed":3017,"training_count":len(train_ids),
        "validation_count":len(val_ids),"validation_per_class":500,"test_count":len(test_images),
        "normalization":"uint8 / 255.0","epochs":epochs,"batch_size":128,
        "optimizer":{"name":"Adam","learning_rate":0.001,"betas":[0.9,0.999],"eps":1e-8,"weight_decay":0},
        "selection":"Minimum validation cross-entropy; test evaluated once after checkpoint selection.",
        "torch":str(torch.__version__),"numpy":str(np.__version__),"python":platform.python_version(),
        "device":"cpu","threads":4,"data_augmentation":"none","dropout":"none",
        "train_class_counts":np.bincount(labels[train_ids],minlength=10).tolist(),
        "validation_class_counts":np.bincount(labels[val_ids],minlength=10).tolist(),
        "standard_test_class_counts":np.bincount(test_labels,minlength=10).tolist(),
        "standard_test_role":"Original MNIST benchmark used for local measured evaluation.",
        "csv_id_start":0,"csv_id_basis":"Original assignment slide 7"
    }
    (out/"config.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    all_results={"config":metadata,"models":{}}
    for name in ["mlp","cnn"]:
        torch.manual_seed(2017)
        model=make_model(name)
        optim=torch.optim.Adam(model.parameters(),lr=0.001)
        criterion=nn.CrossEntropyLoss()
        started=time.perf_counter()
        history=[]
        initial_val=simple_stats(evaluate(model,xval,yval))
        initial_train=simple_stats(evaluate(model,xtrain,ytrain))
        history.append({"epoch":0,"train":initial_train,"validation":initial_val,"seconds":time.perf_counter()-started})
        best_loss=float("inf");best_epoch=None
        first_trace=None
        for epoch in range(1,epochs+1):
            model.train()
            order=orders[epoch-1]
            for start in range(0,len(order),128):
                ids=torch.from_numpy(order[start:start+128].astype(np.int64))
                if epoch==1 and start==0:
                    first_trace={"model":name,"train_local_indices":ids.clone(),
                                 "original_indices":torch.from_numpy(train_ids[ids.numpy()]),
                                 "x":xtrain[ids].clone(),"y":ytrain[ids].clone(),"before":snapshot(model)}
                optim.zero_grad()
                logits=model(xtrain[ids])
                loss=criterion(logits,ytrain[ids])
                loss.backward()
                if epoch==1 and start==0:
                    first_trace["logits"]=logits.detach().clone()
                    first_trace["loss"]=float(loss.detach())
                    first_trace["gradients"]={k:p.grad.detach().clone() for k,p in model.named_parameters()}
                optim.step()
                if epoch==1 and start==0:
                    first_trace["after"]=snapshot(model)
                    first_trace["optimizer_after"]=optim.state_dict()
                    torch.save(first_trace,out/f"{name}-first-update.pt")
            train_result=simple_stats(evaluate(model,xtrain,ytrain))
            val_result=simple_stats(evaluate(model,xval,yval))
            row={"epoch":epoch,"train":train_result,"validation":val_result,
                 "seconds":time.perf_counter()-started}
            history.append(row)
            print(json.dumps({"model":name,**row}),flush=True)
            checkpoint={"model":name,"epoch":epoch,"state_dict":snapshot(model)}
            if val_result["nll"] < best_loss:
                best_loss=val_result["nll"];best_epoch=epoch
                torch.save(checkpoint,out/f"{name}-best.pt")
            torch.save(checkpoint,out/f"{name}-final.pt")
            (out/f"{name}-history.json").write_text(json.dumps(history,indent=2)+"\n",encoding="utf-8")
        selected=torch.load(out/f"{name}-best.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(selected["state_dict"])
        test_result=evaluate(model,xtest,ytest)
        pred=test_result["predictions"]
        probabilities=torch.from_numpy(test_result["logits"]).softmax(1).numpy()
        confusion=np.zeros((10,10),dtype=np.int64)
        np.add.at(confusion,(test_labels,pred),1)
        error_ids=np.flatnonzero(pred!=test_labels)
        error_conf=probabilities[error_ids,pred[error_ids]]
        ordered_errors=error_ids[np.argsort(-error_conf,kind="stable")]
        np.savez_compressed(out/f"{name}-standard-test.npz",
                            logits=test_result["logits"],predictions=pred,labels=test_labels,
                            confusion=confusion,error_indices=error_ids)
        write_predictions(out/f"{name}-standard-test.csv",pred)
        result={
            "parameter_count":sum(p.numel() for p in model.parameters()),"selected_epoch":best_epoch,
            "selected_validation":history[best_epoch]["validation"],"history":history,
            "standard_test":simple_stats(test_result),"confusion_matrix":confusion.tolist(),
            "standard_test_error_count":len(error_ids),
            "highest_confidence_errors":[{"index":int(i),"label":int(test_labels[i]),"prediction":int(pred[i]),
                                          "probability":float(probabilities[i,pred[i]])} for i in ordered_errors[:24]],
            "elapsed_seconds":time.perf_counter()-started,
            "checkpoint":f"outputs/{name}-best.pt","csv":f"outputs/{name}-standard-test.csv",
            "first_update_loss":first_trace["loss"]
        }
        all_results["models"][name]=result
        (out/"training-results.json").write_text(json.dumps(all_results,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({"finished":name,"selected_epoch":best_epoch,"test":result["standard_test"],
                          "parameters":result["parameter_count"],"seconds":result["elapsed_seconds"]}),flush=True)
    return all_results

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=10)
    args=parser.parse_args()
    run(args.epochs)
