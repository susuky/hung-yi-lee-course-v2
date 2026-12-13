"""Small HW0 calculations: IDX offsets, model sizes, and one CE update."""
import json,math,gzip,struct
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def softmax(z):
    shifted=z-np.max(z)
    e=np.exp(shifted)
    return e/e.sum()

def nll(z,label):
    m=np.max(z)
    return float(m+np.log(np.exp(z-m).sum())-z[label])

def run():
    header=gzip.open(ROOT/"data/train-images-idx3-ubyte.gz","rb").read(16)
    fields=struct.unpack(">IIII",header)
    x=np.array([1.0,0.5])
    W=np.zeros((10,2))
    b=np.zeros(10);b[7]=math.log(2)
    z=W@x+b
    p=softmax(z)
    grad=p.copy();grad[7]-=1
    dW=grad[:,None]*x[None,:]
    alpha=.1
    Wnew=W-alpha*dW;bnew=b-alpha*grad
    znew=Wnew@x+bnew;pnew=softmax(znew)
    h=1e-5
    fd=[]
    for j in range(10):
        d=np.zeros(10);d[j]=h
        fd.append((nll(z+d,7)-nll(z-d,7))/(2*h))
    result={
      "idx":{"image_header_bytes":list(header),"header_hex":header.hex(" "),
             "header_fields":list(fields),"train_image_bytes":16+60000*28*28,
             "test_image_bytes":16+10000*28*28,"train_label_bytes":8+60000,
             "example_index":17,"row":10,"column":12,
             "image_offset":16+17*784+10*28+12,"label_offset":8+17},
      "normalization":{"raw":[0,128,255],"float":[0.,128/255,1.]},
      "parameters":{"mlp_hidden":784*128+128,"mlp_output":128*10+10,"mlp_total":101770,
                    "cnn_conv1":(3*3*1+1)*16,"cnn_conv2":(3*3*16+1)*32,
                    "cnn_dense":(7*7*32+1)*128,"cnn_output":(128+1)*10,"cnn_total":206922},
      "cross_entropy":{"x":x.tolist(),"W":W.tolist(),"b":b.tolist(),"target":7,
                       "logits":z.tolist(),"probabilities":p.tolist(),"loss":nll(z,7),
                       "gradient_logits":grad.tolist(),"gradient_W":dW.tolist(),"gradient_b":grad.tolist(),
                       "learning_rate":alpha,"W_after":Wnew.tolist(),"b_after":bnew.tolist(),
                       "logits_after":znew.tolist(),"probabilities_after":pnew.tolist(),"loss_after":nll(znew,7),
                       "finite_difference_gradient":fd,"finite_difference_max_error":float(np.max(np.abs(np.array(fd)-grad)))},
      "batch":{"n_train":55000,"batch_size":128,"full_batches":55000//128,
               "last_batch":55000%128,"steps_per_epoch":math.ceil(55000/128),"steps_10_epochs":math.ceil(55000/128)*10}
    }
    (ROOT/"outputs").mkdir(exist_ok=True)
    (ROOT/"outputs/fixed-calculations.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
    return result

if __name__=="__main__":run()
