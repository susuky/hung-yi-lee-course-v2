"""A real, small autoregressive architecture search on 8x8 handwritten digits."""
from pathlib import Path
import itertools,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WIDTHS=(16,32,64)
DEPTHS=(1,2)
ACTIVATIONS=("relu","tanh","silu")
SEED=20171122

def prepare_data(path):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=load_digits()
    index=np.arange(len(data.target))
    train_dev,test=train_test_split(index,test_size=400,random_state=SEED,stratify=data.target)
    train,dev=train_test_split(train_dev,test_size=397,random_state=SEED+1,stratify=data.target[train_dev])
    np.savez_compressed(path,x=data.data.astype(np.float32)/16,
                        images=data.images.astype(np.uint8),y=data.target.astype(np.int64),
                        train=train,dev=dev,test=test)
    path.with_suffix(".txt").write_text(data.DESCR,encoding="utf-8")
    return {"samples":len(index),"train":len(train),"dev":len(dev),"test":len(test),
            "source":"https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html"}

def decode(tokens):
    return {"width":WIDTHS[tokens[0]],"depth":DEPTHS[tokens[1]],"activation":ACTIVATIONS[tokens[2]]}

def architecture_name(architecture):
    return f'{architecture["width"]} units / {architecture["depth"]} layers / {architecture["activation"]}'

def make_child(architecture):
    activation={"relu":nn.ReLU,"tanh":nn.Tanh,"silu":nn.SiLU}[architecture["activation"]]
    layers=[];incoming=64
    for _ in range(architecture["depth"]):
        layers.extend([nn.Linear(incoming,architecture["width"]),activation()])
        incoming=architecture["width"]
    layers.append(nn.Linear(incoming,10))
    return nn.Sequential(*layers)

def train_child(tokens,data,epochs=12):
    architecture=decode(tokens)
    x=torch.from_numpy(data["x"]);y=torch.from_numpy(data["y"])
    train=torch.from_numpy(data["train"]);dev=torch.from_numpy(data["dev"])
    # Child initialization/training must not consume the controller's sampling RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED+10)
        model=make_child(architecture)
        optimizer=torch.optim.Adam(model.parameters(),lr=.003,betas=(.9,.999),eps=1e-8)
        order_generator=torch.Generator().manual_seed(SEED+11)
        history=[];first_step=None
        for epoch in range(epochs):
            model.train();order=train[torch.randperm(len(train),generator=order_generator)]
            total_loss=0.
            for start in range(0,len(order),100):
                batch=order[start:start+100]
                loss=F.cross_entropy(model(x[batch]),y[batch])
                optimizer.zero_grad(set_to_none=True);loss.backward()
                if first_step is None:
                    first_step={"loss":loss.item(),"indices":batch.tolist(),
                                "gradient_norm":float(torch.sqrt(sum((p.grad.double()**2).sum() for p in model.parameters())))}
                optimizer.step();total_loss+=loss.item()*len(batch)
            model.eval()
            with torch.no_grad():
                dev_correct=int((model(x[dev]).argmax(1)==y[dev]).sum())
            history.append({"epoch":epoch+1,"train_cross_entropy":total_loss/len(train),
                            "dev_correct":dev_correct,"dev_count":len(dev),"dev_accuracy":dev_correct/len(dev)})
        model.eval()
        with torch.no_grad():train_correct=int((model(x[train]).argmax(1)==y[train]).sum())
    return model,{"architecture":architecture,"parameter_count":sum(p.numel() for p in model.parameters()),
                  "history":history,"train_correct":train_correct,"train_count":len(train),
                  "dev_correct":dev_correct,"dev_count":len(dev),"first_step":first_step,
                  "updates":epochs*((len(train)+99)//100)}

class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(9,16)
        self.cell=nn.LSTMCell(16,32)
        self.heads=nn.ModuleList([nn.Linear(32,3),nn.Linear(32,2),nn.Linear(32,3)])
        for parameter in self.parameters():nn.init.uniform_(parameter,-.08,.08)

    def sequence(self,tokens=None):
        h=torch.zeros(1,32);c=torch.zeros(1,32);previous=torch.tensor([8])
        choices=[];log_probs=[];conditionals=[]
        for step,head in enumerate(self.heads):
            h,c=self.cell(self.embedding(previous),(h,c))
            distribution=torch.distributions.Categorical(logits=head(h))
            choice=distribution.sample() if tokens is None else torch.tensor([tokens[step]])
            choices.append(int(choice.item()))
            log_probs.append(distribution.log_prob(choice).squeeze(0))
            conditionals.append(distribution.probs.detach().squeeze(0).tolist())
            previous=choice+(0,3,5)[step]
        return choices,torch.stack(log_probs).sum(),conditionals

    def all_probabilities(self):
        with torch.no_grad():
            return [{"tokens":list(t),"architecture":decode(t),
                     "probability":float(self.sequence(t)[1].exp())}
                    for t in itertools.product(range(3),range(2),range(3))]

def run_nas(data_file,output,trials=48,child_epochs=12,controller_lr=.01):
    torch.set_num_threads(1);torch.manual_seed(SEED)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    with np.load(data_file) as source:data={k:source[k].copy() for k in source.files}
    controller=Controller()
    controller_optimizer=torch.optim.Adam(controller.parameters(),lr=controller_lr)
    initial_probabilities=controller.all_probabilities()
    baseline=0.;rows=[];best=None;best_state=None;t0=time.perf_counter()
    for trial in range(1,trials+1):
        tokens,log_probability,conditionals=controller.sequence()
        before=float(log_probability.detach())
        child,child_record=train_child(tokens,data,child_epochs)
        accuracy=child_record["dev_correct"]/child_record["dev_count"]
        reward=accuracy**3
        baseline_before=baseline
        advantage=reward-baseline_before
        controller_loss=-advantage*log_probability
        controller_optimizer.zero_grad(set_to_none=True);controller_loss.backward()
        gradient_norm=float(torch.sqrt(sum((p.grad.double()**2).sum() for p in controller.parameters())))
        controller_optimizer.step()
        baseline=.9*baseline+.1*reward
        with torch.no_grad():after=float(controller.sequence(tokens)[1])
        row={"trial":trial,"tokens":tokens,"conditional_probabilities_before":conditionals,
             "log_probability_before":before,"log_probability_after":after,
             "reward":reward,"baseline_before":baseline_before,"advantage":advantage,
             "controller_loss":float(controller_loss.detach()),"controller_gradient_norm":gradient_norm,
             "baseline_after":baseline,**child_record}
        rows.append(row)
        if best is None or child_record["dev_correct"]>best["dev_correct"]:
            best={"trial":trial,"tokens":tokens,"architecture":decode(tokens),
                  "dev_correct":child_record["dev_correct"],"dev_count":child_record["dev_count"]}
            best_state={k:v.detach().clone() for k,v in child.state_dict().items()}
        print(json.dumps({"trial":trial,"architecture":decode(tokens),"dev":f'{child_record["dev_correct"]}/{child_record["dev_count"]}',
                          "reward":round(reward,6),"baseline_before":round(baseline_before,6)},ensure_ascii=False),flush=True)
    # Selection uses validation counts only. Evaluate the selected saved child on test now.
    selected=make_child(best["architecture"]);selected.load_state_dict(best_state);selected.eval()
    test=data["test"];x=torch.from_numpy(data["x"][test]);truth=data["y"][test]
    with torch.no_grad():
        probabilities=selected(x).softmax(1).numpy()
        prediction=probabilities.argmax(1)
    confusion=np.zeros((10,10),dtype=np.int64)
    np.add.at(confusion,(truth,prediction),1)
    test_correct=int((prediction==truth).sum())
    best.update(test_correct=test_correct,test_count=len(test),test_accuracy=test_correct/len(test),
                confusion=confusion.tolist(),prediction=prediction.tolist(),
                test_indices=test.tolist(),true_labels=truth.tolist(),
                predicted_class_probability=probabilities.max(1).tolist())
    torch.save({"architecture":best["architecture"],"state_dict":best_state},output/"selected-child.pt")
    torch.save(controller.state_dict(),output/"controller.pt")
    record={"scope":f"Teaching-scale architecture search on real UCI digits;{trials} separately trained child models.",
            "dataset":"scikit-learn bundled UCI test subset, newly split for this teaching experiment.",
            "data_source":"https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html",
            "seed":SEED,"train_count":len(data["train"]),"dev_count":len(data["dev"]),"test_count":len(data["test"]),
            "pixel_scaling":"raw/16","choices":{"width":WIDTHS,"depth":DEPTHS,"activation":ACTIVATIONS},
            "controller":{"embedding":16,"lstm_hidden":32,"layers":1,"optimizer":"Adam",
                          "learning_rate":controller_lr,"reward":"validation_accuracy**3",
                          "baseline":"EMA0.9;initialized0;baseline_before excludes the current reward",
                          "entropy_bonus":0.0,"trials":trials},
            "child":{"epochs":child_epochs,"batch_size":100,"optimizer":"Adam","learning_rate":.003,
                     "betas":[.9,.999],"epsilon":1e-8,"initialization_seed":SEED+10,"batch_order_seed":SEED+11,
                     "unique_architectures":len({tuple(r["tokens"]) for r in rows}),
                     "total_trained_children":trials,"total_updates":sum(r["updates"] for r in rows)},
            "initial_probabilities":initial_probabilities,"final_probabilities":controller.all_probabilities(),
            "trials":rows,"selected":best}
    (output/"nas.json").write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (output/"nas-run-time.json").write_text(json.dumps({"elapsed_seconds":time.perf_counter()-t0,"torch":torch.__version__},indent=2)+"\n",encoding="utf-8")
    return record
