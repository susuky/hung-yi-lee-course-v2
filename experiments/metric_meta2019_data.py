"""Prepare the original-orientation Omniglot images already supplied by NTU HW15 (2021)."""
import io,json,tarfile,collections
from pathlib import Path
import numpy as np
from PIL import Image
ARCHIVE=Path("sources/data/ml2021-hw15/Omniglot.tar.gz")
OUT=Path("experiments/output/metric-meta-learning-2019")
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 records={}
 with tarfile.open(ARCHIVE,"r|gz") as tf:
  for m in tf:
   if not(m.isfile() and m.name.endswith(".png") and "/._" not in m.name and ".0/" in m.name):continue
   parts=m.name.split("/");key="/".join(parts[1:-1])
   a=np.asarray(Image.open(io.BytesIO(tf.extractfile(m).read())).convert("L"))
   records.setdefault(key,[]).append((parts[-1],m.name,a))
 names=sorted(records);all_images=[];all_paths=[]
 for name in names:
  rs=sorted(records[name])
  if len(rs)!=20 or any(a.shape!=(28,28) for _,_,a in rs):raise ValueError(name)
  all_images.append(np.stack([a for _,_,a in rs]));all_paths.append([p for _,p,_ in rs])
 images=np.stack(all_images);background=np.array([i for i,n in enumerate(names) if n.startswith("images_background/")],dtype=np.int64);test=np.array([i for i,n in enumerate(names) if n.startswith("images_evaluation/")],dtype=np.int64)
 permutation=np.random.default_rng(2701).permutation(background);train=permutation[:800];dev=permutation[800:]
 np.savez_compressed(OUT/"data.npz",images_uint8=images,class_paths=np.array(names),image_paths=np.array(all_paths),train_class_ids=train,dev_class_ids=dev,test_class_ids=test,background_class_permutation=permutation)
 manifest={"source_archive":ARCHIVE.as_posix(),"source_notebook":"sources/code/ml2021-hw15.ipynb","source_cells_read":[6,8,25,51,53],"source_scope":"Archive download and class/image organization; the present experimental class split is defined here.","source_download":"https://drive.google.com/uc?id=1FLDrQ0k-iJ-mk8ors0WItqvwgu0w9J0U","images":int(images.shape[0]*images.shape[1]),"classes":len(names),"images_per_class":20,"shape_per_image":[28,28],"stored_dtype":"uint8","model_preprocessing":"1 - images_uint8 / 255, float32; white background becomes 0 and dark ink approaches 1","rotations_used":[0],"train_classes":len(train),"validation_classes":len(dev),"test_classes":len(test),"split_seed":2701,"split_method":"Permute the 964 original background characters once, take 800 train and 164 validation; all 659 original evaluation characters form test. All 20 images of one character remain together.","train_class_ids":train.tolist(),"validation_class_ids":dev.tolist(),"test_class_ids":test.tolist(),"class_paths":names}
 (OUT/"data-protocol.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
 print(json.dumps({k:manifest[k] for k in ["images","classes","train_classes","validation_classes","test_classes","shape_per_image"]}),flush=True)
if __name__=="__main__":main()
