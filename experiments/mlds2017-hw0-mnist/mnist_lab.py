"""Read the original MNIST IDX files and define two digit classifiers."""
from pathlib import Path
import gzip, struct, csv
import numpy as np
import torch
from torch import nn
ROOT = Path(__file__).resolve().parent

def read_images(path):
    path = Path(path)
    data = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    magic, count, rows, cols = struct.unpack(">IIII", data[:16])
    if magic != 2051 or (rows, cols) != (28, 28):
        raise ValueError(f"Expected MNIST image header, got {(magic,count,rows,cols)}")
    images = np.frombuffer(data, dtype=np.uint8, offset=16)
    if images.size != count * rows * cols:
        raise ValueError("Image payload length differs from its header.")
    return images.reshape(count, rows, cols).copy()

def read_labels(path):
    path = Path(path)
    data = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    magic, count = struct.unpack(">II", data[:8])
    labels = np.frombuffer(data, dtype=np.uint8, offset=8)
    if magic != 2049 or len(labels) != count:
        raise ValueError("Expected MNIST label header and payload.")
    return labels.astype(np.int64)

def load_data(folder=None):
    folder = Path(folder) if folder else ROOT / "data"
    return (read_images(folder / "train-images-idx3-ubyte.gz"),
            read_labels(folder / "train-labels-idx1-ubyte.gz"),
            read_images(folder / "t10k-images-idx3-ubyte.gz"),
            read_labels(folder / "t10k-labels-idx1-ubyte.gz"))

def split_indices(labels, seed=2017, validation_per_class=500):
    rng = np.random.default_rng(seed)
    validation = np.concatenate([rng.permutation(np.flatnonzero(labels == k))[:validation_per_class] for k in range(10)])
    validation = np.sort(validation)
    mask = np.ones(len(labels), dtype=bool)
    mask[validation] = False
    return np.flatnonzero(mask), validation

def tensors(images, labels=None):
    x = torch.from_numpy(images.copy()).unsqueeze(1).float() / 255.0
    return (x, torch.from_numpy(labels.copy()).long()) if labels is not None else x

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784,128), nn.ReLU(), nn.Linear(128,10))
    def forward(self, x): return self.net(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32*7*7,128), nn.ReLU(), nn.Linear(128,10))
    def forward(self, x): return self.net(x)

def make_model(name):
    return {"mlp": MLP, "cnn": CNN}[name]()

@torch.no_grad()
def evaluate(model, x, y=None, batch_size=512):
    model.eval()
    logits = torch.cat([model(x[i:i+batch_size]) for i in range(0,len(x),batch_size)])
    result = {"logits":logits.cpu().numpy(), "predictions":logits.argmax(1).cpu().numpy()}
    if y is not None:
        result.update(nll=float(nn.functional.cross_entropy(logits,y)),
                      accuracy=float((logits.argmax(1)==y).double().mean()),
                      correct=int((logits.argmax(1)==y).sum()))
    return result

def write_predictions(path, predictions, id_start=0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["id","label"])
        writer.writerows((i+id_start,int(label)) for i,label in enumerate(predictions))

def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(saved["model"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved

def predict(images_path, checkpoint, output, id_start=0):
    images=read_images(images_path)
    model,saved=load_checkpoint(checkpoint)
    result=evaluate(model,tensors(images))
    write_predictions(output,result["predictions"],id_start)
    return {"input":str(images_path),"rows":len(images),"output":str(output),
            "first_id":id_start,"last_id":id_start+len(images)-1,"checkpoint_epoch":saved["epoch"]}

if __name__ == "__main__":
    import argparse,json
    parser=argparse.ArgumentParser(description="Use a trained classifier on an IDX image file.")
    parser.add_argument("--images",required=True)
    parser.add_argument("--checkpoint",default=str(ROOT/"outputs/cnn-best.pt"))
    parser.add_argument("--output",default=str(ROOT/"outputs/predictions.csv"))
    parser.add_argument("--id-start",type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(predict(args.images,args.checkpoint,args.output,args.id_start),indent=2))
