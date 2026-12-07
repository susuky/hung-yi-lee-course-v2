"""Small CNN, autoencoder and original-data interfaces for ML2016 Fall HW3."""
from pathlib import Path
import pickle
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CLASS_NAMES=['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']

def read_training(directory):
    directory=Path(directory)
    with (directory/'all_label.p').open('rb') as f: labelled=pickle.load(f,encoding='latin1')
    with (directory/'all_unlabel.p').open('rb') as f: unlabelled=pickle.load(f,encoding='latin1')
    labelled=np.asarray(labelled,dtype=np.uint8)
    count=labelled.shape[1]
    labelled=labelled.reshape(10,count,3,32,32)
    return {'labelled':labelled.reshape(-1,3,32,32),
            'labels':np.repeat(np.arange(10,dtype=np.int64),count),
            'unlabelled':np.asarray(unlabelled,dtype=np.uint8).reshape(-1,3,32,32)}

def read_test(directory):
    with (Path(directory)/'test.p').open('rb') as f: test=pickle.load(f,encoding='latin1')
    key_data='data' if 'data' in test else b'data'
    key_ids='ID' if 'ID' in test else b'ID'
    return {'test':np.asarray(test[key_data],dtype=np.uint8).reshape(-1,3,32,32),
            'test_ids':np.asarray(test[key_ids])}

def read_assignment(directory):
    return {**read_training(directory),**read_test(directory)}


def stratified_split(labels,validation_fraction=.2,seed=2016):
    labels=np.asarray(labels);rng=np.random.default_rng(seed);fit=[];val=[]
    for c in np.unique(labels):
        ids=np.flatnonzero(labels==c);order=rng.permutation(ids)
        n=int(round(len(ids)*validation_fraction))
        val.extend(order[:n]);fit.extend(order[n:])
    return np.sort(np.asarray(fit,dtype=np.int64)),np.sort(np.asarray(val,dtype=np.int64))

def image_batch(x,ids):
    return torch.from_numpy(np.ascontiguousarray(x[np.asarray(ids,dtype=np.int64)])).float()/255.

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,12,3,padding=1)
        self.conv2=nn.Conv2d(12,24,3,padding=1)
        self.conv3=nn.Conv2d(24,16,3,padding=1)
    def forward(self,x,trace=False):
        out={}
        for i in [1,2,3]:
            z=getattr(self,'conv'+str(i))(x);a=F.relu(z);x=F.max_pool2d(a,2)
            if trace:
                out['conv'+str(i)]=z;out['relu'+str(i)]=a;out['pool'+str(i)]=x
        return (x,out) if trace else x

class Classifier(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=Encoder();self.hidden=nn.Linear(256,64);self.output=nn.Linear(64,10)
    def forward(self,x,trace=False):
        if trace:code,out=self.encoder(x,True)
        else:code=self.encoder(x)
        hidden_pre=self.hidden(code.flatten(1));hidden=F.relu(hidden_pre);logits=self.output(hidden)
        if trace:
            out.update(code=code,hidden_pre=hidden_pre,hidden=hidden,logits=logits)
            return logits,out
        return logits

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=Encoder()
        self.dec1=nn.Conv2d(16,24,3,padding=1)
        self.dec2=nn.Conv2d(24,12,3,padding=1)
        self.dec3=nn.Conv2d(12,3,3,padding=1)
    def forward(self,x,trace=False):
        if trace:code,out=self.encoder(x,True)
        else:code=self.encoder(x)
        z1=self.dec1(F.interpolate(code,scale_factor=2,mode='nearest'));a1=F.relu(z1)
        z2=self.dec2(F.interpolate(a1,scale_factor=2,mode='nearest'));a2=F.relu(z2)
        z3=self.dec3(F.interpolate(a2,scale_factor=2,mode='nearest'));reconstruction=torch.sigmoid(z3)
        if trace:
            out.update(code=code,decoder1=z1,decoder2=z2,decoder_logits=z3,reconstruction=reconstruction)
            return reconstruction,out
        return reconstruction

def state_cpu(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def predict(model,x,batch_size=256):
    model.eval();out=[]
    with torch.no_grad():
        for start in range(0,len(x),batch_size):
            out.append(model(image_batch(x,np.arange(start,min(len(x),start+batch_size)))).cpu().numpy())
    return np.concatenate(out)

def classification_metrics(logits,labels):
    logits=np.asarray(logits,dtype=np.float64);labels=np.asarray(labels,dtype=np.int64)
    stable=logits-logits.max(axis=1,keepdims=True)
    logs=stable-np.log(np.exp(stable).sum(axis=1,keepdims=True))
    p=np.exp(logs);pred=p.argmax(axis=1);cm=np.zeros((10,10),dtype=np.int64)
    np.add.at(cm,(labels,pred),1)
    return {'examples':len(labels),'correct':int((labels==pred).sum()),
            'accuracy':float((labels==pred).mean()),'cross_entropy':float(-logs[np.arange(len(labels)),labels].mean()),
            'confusion':cm.tolist(),'class_recall':(np.diag(cm)/np.maximum(cm.sum(axis=1),1)).tolist()}

def write_submission(path,ids,classes):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        f.write('ID,class\n')
        for i,c in zip(ids,classes):f.write(f'{int(i)},{int(c)}\n')
