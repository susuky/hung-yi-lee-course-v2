"""Prepare the exact MNIST subsets from an existing complete MNIST npz."""
from pathlib import Path
import argparse,json,shutil,numpy as np
from core import ROOT

def prepare(data_path,gan_weights=None,gan_record=None):
    for d in ("data","weights","results","figures"): (ROOT/d).mkdir(exist_ok=True)
    for source,name in [(gan_weights,"dcgan-weights.pt"),(gan_record,"dcgan-training-record.json")]:
        if source is not None and Path(source).resolve()!=(ROOT/"weights"/name).resolve():
            shutil.copy2(source,ROOT/"weights"/name)
    raw=np.load(data_path);order=np.random.default_rng(20170421).permutation(len(raw["x_train"]))
    tr=order[:8000];va=order[8000:8800]
    te=np.concatenate([np.flatnonzero(raw["y_test"]==k)[:20] for k in range(10)])
    np.savez_compressed(ROOT/"data"/"mnist-subset.npz",
        x_train=raw["x_train"][tr],y_train=raw["y_train"][tr],train_source_indices=tr,
        x_valid=raw["x_train"][va],y_valid=raw["y_train"][va],valid_source_indices=va,
        x_test=raw["x_test"][te],y_test=raw["y_test"][te],test_source_indices=te)
    record={"source":"https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
      "source_path_at_preparation":str(data_path),"train_n":8000,"valid_n":800,"test_n":200,
      "selection":"train/validation: permutation seed 20170421, positions 0:8000 and 8000:8800; test: first 20 official-test rows of each label 0..9",
      "train_validation_overlap":len(set(tr)&set(va)),"generator_training_rows":"identical to encoder training rows",
      "test_selection_uses":"labels for balanced class selection, before any output is inspected",
      "generator_source":"experiments/mlds2017-dcgan-mnist-results/dcgan-weights.pt",
      "generator_seed":20170421,"generator_updates":2400,"generator_frozen":True}
    (ROOT/"data"/"provenance.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(record,ensure_ascii=False))
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True,help="complete official MNIST npz")
    ap.add_argument("--gan-weights",type=Path,help="optional source weights; bundled weights are used by default")
    ap.add_argument("--gan-record",type=Path,help="optional original GAN training record")
    a=ap.parse_args();prepare(a.data,a.gan_weights,a.gan_record)
