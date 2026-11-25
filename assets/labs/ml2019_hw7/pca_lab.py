"""Full 415-image, 600x600 RGB PCA companion for the original 2019 HW7."""
from pathlib import Path
import argparse,json
import numpy as np
from skimage.io import imread,imsave
LAB=Path(__file__).resolve().parent
def display_pixels(array):
 values=np.asarray(array,dtype=np.float64).copy()
 values-=values.min()
 values/=values.max()
 return (values*255).astype(np.uint8)
def fit(images_dir,components=5,block=65536):
 paths=sorted(Path(images_dir).glob("*.jpg"),key=lambda p:int(p.stem))
 images=np.stack([imread(p) for p in paths])
 shape=images.shape[1:];raw=images.reshape(len(images),-1)
 n,d=raw.shape;mean=np.empty(d,dtype=np.float64);gram=np.zeros((n,n),dtype=np.float64)
 for start in range(0,d,block):
  stop=min(start+block,d)
  part=raw[:,start:stop].astype(np.float64)
  mean[start:stop]=part.mean(axis=0);part-=mean[start:stop]
  gram+=part@part.T
  print("centered pixel columns",stop,"of",d,flush=True)
 values,left=np.linalg.eig(gram)
 order=np.argsort(values)[::-1];values=np.maximum(values[order],0.);left=left[:,order]
 singular=np.sqrt(values);basis=np.empty((components,d),dtype=np.float64)
 for start in range(0,d,block):
  stop=min(start+block,d)
  part=raw[:,start:stop].astype(np.float64)-mean[start:stop]
  basis[:,start:stop]=(left[:,:components].T@part)/singular[:components,None]
 for k in range(components):
  if basis[k,np.abs(basis[k]).argmax()]<0:basis[k]*=-1
 return {"mean":mean,"basis":basis,"singular_values":singular,"eigenvalues":values,
         "shape":np.array(shape),"filenames":np.array([p.name for p in paths])},images
def reconstruct(model,image,k=5):
 x=np.asarray(image,dtype=np.float64).reshape(-1)-model["mean"]
 basis=model["basis"][:k]
 weights=basis@x
 values=weights@basis+model["mean"]
 return values.reshape(tuple(model["shape"])),weights
def run(images_dir=LAB/"data/Aberdeen",out=LAB/"results"):
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 model,images=fit(images_dir)
 np.savez_compressed(out/"pca-model.npz",**model)
 shape=tuple(model["shape"]);mean=model["mean"].reshape(shape)
 display_mean=display_pixels(mean);imsave(out/"average.png",display_mean,check_contrast=False)
 faces=[display_mean]
 for k in range(5):
  face=display_pixels(model["basis"][k].reshape(shape));faces.append(face)
  imsave(out/f"eigenface-{k+1}.png",face,check_contrast=False)
 fig,axs=plt.subplots(2,3,figsize=(10,7))
 for i,ax in enumerate(axs.flat):
  ax.imshow(faces[i]);ax.set_title("mean" if i==0 else f"eigenface {i}");ax.axis("off")
 fig.tight_layout();fig.savefig(out/"mean-and-eigenfaces.jpg",dpi=160);plt.close(fig)
 choices=["1.jpg","10.jpg","22.jpg","37.jpg","72.jpg"];records=[]
 fig,axs=plt.subplots(len(choices),5,figsize=(12,12))
 for row,name in enumerate(choices):
  img=imread(Path(images_dir)/name);axs[row,0].imshow(img);axs[row,0].set_title(name+" / original")
  axs[row,1].imshow(display_mean);axs[row,1].set_title("mean only")
  rec={"file":name,"reconstructions":[]}
  for column,k in enumerate([1,3,5],start=2):
   values,weights=reconstruct(model,img,k);rendered=display_pixels(values)
   mse=float(np.mean((values-img.astype(np.float64))**2))
   rec["reconstructions"].append({"components":k,"weights":weights.tolist(),"raw_reconstruction_mse":mse,"render_min":float(values.min()),"render_max":float(values.max())})
   axs[row,column].imshow(rendered);axs[row,column].set_title(f"k={k}, MSE={mse:.1f}")
   if k==5:imsave(out/(Path(name).stem+"_reconstruction.jpg"),rendered,check_contrast=False)
  records.append(rec)
  for ax in axs[row]:ax.axis("off")
 fig.tight_layout();fig.savefig(out/"reconstruction-five-images.jpg",dpi=160);plt.close(fig)
 s=model["singular_values"];sv_fraction=s/s.sum();variance_fraction=model["eigenvalues"]/model["eigenvalues"].sum()
 fig,axs=plt.subplots(1,2,figsize=(10,4))
 positions=np.arange(1,6)
 axs[0].bar(positions,100*sv_fraction[:5]);axs[0].set_title("Assignment: singular-value fractions")
 axs[1].bar(positions,100*variance_fraction[:5]);axs[1].set_title("Variance: squared singular-value fractions")
 for ax in axs:ax.set_xlabel("component");ax.set_ylabel("percent");ax.set_xticks(positions);ax.grid(axis="y",alpha=.2)
 fig.tight_layout();fig.savefig(out/"two-ratios.png",dpi=160);plt.close(fig)
 result={"source":"2019 official updated Aberdeen archive, 415 original RGB images","images":len(images),"image_shape":[int(v) for v in shape],"matrix_shape":[len(images),int(np.prod(shape))],"dtype":"float64 centering and Gram accumulation, original JPEG pixels loaded as uint8","method":"exact centered PCA through eigendecomposition of X X^T; v_k=X^T u_k/s_k; retain five components","normalization":"original pixel values; subtract per-pixel mean across all 415 images","sign":"largest-absolute entry of each retained component made positive; reconstructed image unchanged","singular_value_fraction_percent":(100*sv_fraction[:5]).tolist(),"variance_fraction_percent":(100*variance_fraction[:5]).tolist(),"singular_value_fraction_top5_percent":float(100*sv_fraction[:5].sum()),"variance_fraction_top5_percent":float(100*variance_fraction[:5].sum()),"singular_values":s.tolist(),"examples":records,"display":"copy array, subtract its min, divide by its new max, multiply by255 and cast uint8; reconstruction MSE computed before display scaling"}
 (out/"pca-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({k:v for k,v in result.items() if k not in ["singular_values","examples"]},ensure_ascii=False),flush=True)
 return result
def predict(model_path,image_path,output,k=5):
 model=dict(np.load(model_path))
 values,weights=reconstruct(model,imread(image_path),k)
 Path(output).parent.mkdir(parents=True,exist_ok=True)
 imsave(output,display_pixels(values),check_contrast=False)
 print(json.dumps({"input":str(image_path),"output":str(output),"components":k,"weights":weights.tolist()}),flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
 q=sub.add_parser("fit");q.add_argument("--images",type=Path,default=LAB/"data/Aberdeen");q.add_argument("--out",type=Path,default=LAB/"results")
 q=sub.add_parser("predict");q.add_argument("--model",type=Path,default=LAB/"results/pca-model.npz");q.add_argument("--image",type=Path,required=True);q.add_argument("--output",type=Path,required=True);q.add_argument("--components",type=int,default=5)
 q=sub.add_parser("submission");q.add_argument("images",type=Path);q.add_argument("name");q.add_argument("output",type=Path)
 a=p.parse_args()
 if a.command=="fit":run(a.images,a.out)
 elif a.command=="predict":predict(a.model,a.image,a.output,a.components)
 else:
  model,_=fit(a.images);values,_=reconstruct(model,imread(a.images/a.name),5)
  a.output.parent.mkdir(parents=True,exist_ok=True);imsave(a.output,display_pixels(values),check_contrast=False)
