"""Replay the published 2017 Team XD checkpoint on the three official samples.

The 2017 inference script is preserved in historical/; this adapter keeps its
preprocessing, activation thresholds, selected Grad-CAM layer, and box rules.
"""
from pathlib import Path
import json, re
import numpy as np
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
from skimage.transform import resize
from scipy import ndimage
import cv2
from scorer_walkthrough import medical_samples, medical_score, load_original

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
HIST=ROOT/"historical"
CLASSES=["Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule","Pneumonia","Pneumothorax"]
AVERAGE=np.array([[411.8,512.5,219.0,139.1],[348.5,392.3,479.8,381.1],
 [396.5,415.8,221.6,318.0],[394.5,389.1,294.0,297.4],
 [434.3,366.7,168.7,189.8],[502.4,458.7,71.9,70.4],
 [378.7,416.7,276.5,304.5],[369.3,209.4,198.9,246.0]],float)

def prepare_model():
    torch.set_num_threads(4)
    model=models.densenet121(weights=None)
    model.classifier=nn.Sequential(nn.Linear(model.classifier.in_features,8),nn.Sigmoid())
    old=torch.load(HIST/"model.pkl",map_location="cpu",weights_only=True)
    state={}
    for key,value in old.items():
        key=key.removeprefix("module.densenet121.")
        key=re.sub(r"(denselayer\d+\.(?:norm|relu|conv))\.([12])\.",r"\1\2.",key)
        state[key]=value
    model.load_state_dict(state,strict=True)
    model.eval()
    return model

def image_tensor(path):
    image=np.array(Image.open(path).convert("L"))
    scaled=resize(image,(256,256),order=1,mode="constant",
                  preserve_range=False,clip=True,anti_aliasing=False)
    rgb=np.tile(np.uint8(scaled[...,None]*255),(1,1,3))
    transform=transforms.Compose([transforms.ToPILImage(),transforms.CenterCrop(224),
        transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    return transform(rgb).unsqueeze(0)

def local_boxes(cam,k):
    width,height=(AVERAGE[k][2:]*.25).astype(int)
    maximum=ndimage.maximum_filter(cam,100)
    minimum=ndimage.minimum_filter(cam,100)
    maxima=(cam==maximum) & ((maximum-minimum)>.1)
    for _ in range(5):
        maxima=ndimage.binary_dilation(maxima)
    labeled,count=ndimage.label(maxima)
    points=ndimage.center_of_mass(cam,labeled,range(1,count+1))
    boxes=[]
    for row,col in points:
        if cam[int(row),int(col)]>cam.max()*.9:
            top=int(max(row-height/2,0));left=int(max(col-width/2,0))
            right=int(min(left+width,224));bottom=int(min(top+height,224))
            boxes.append([CLASSES[k],float((left+16)*4),float((top+16)*4),
                          float((right-left)*4),float((bottom-top)*4)])
    return boxes

def per_image_matches(gt,pred):
    scorer=load_original("judger_medical")
    results=[]
    for truth in gt:
        matches=[float(scorer._IoU(truth[1:],p[1:])) for p in pred if p[0]==truth[0]]
        best=max(matches,default=0.)
        results.append({"class":truth[0],"gt_xywh":truth[1:],
                        "best_same_class_iou":best,
                        "hit_025":best>=.25,"hit_050":best>=.5})
    return results

def run_checkpoint():
    OUT.mkdir(exist_ok=True)
    model=prepare_model()
    thresholds=np.load(HIST/"thresholds.npy")
    capture={}
    def hook(module,inputs,output):
        capture["features"]=output
    handle=model.features.denseblock4.denselayer16.conv2.register_forward_hook(hook)
    truth=medical_samples()
    default,local,combined,ranked={},{},{},{}
    records=[]
    for image_name,gt in truth.items():
        path=ROOT/"original"/"judger_medical"/image_name
        x=image_tensor(path)
        probabilities=model(x)
        fmap=capture["features"]
        active=np.flatnonzero(probabilities[0].detach().numpy()>thresholds)
        cams={}
        default[image_name]=[];local[image_name]=[];combined[image_name]=[]
        for k_np in active:
            k=int(k_np)
            grad=torch.autograd.grad(probabilities[0,k],fmap,retain_graph=True)[0]
            normalized=grad/(torch.sqrt(torch.mean(grad**2))+1e-5)
            weights=normalized.mean((2,3),keepdim=True)
            raw=(fmap*weights).sum(1).relu()[0].detach().numpy()
            raw=raw-raw.min()
            # A constant map has no localized maximum to draw.
            cam=cv2.resize(raw/raw.max(),(224,224),interpolation=cv2.INTER_LINEAR) if raw.max()>0 else np.zeros((224,224))
            cams[CLASSES[k]]=cam
            prior=[CLASSES[k],*AVERAGE[k].tolist()]
            detected=local_boxes(cam,k)
            default[image_name].append(prior)
            local[image_name].extend(detected)
            combined[image_name].extend([prior,*detected])
        record={"image":image_name,"probabilities":probabilities[0].detach().tolist(),
                "active_classes":[CLASSES[k] for k in active],
                "default_boxes":default[image_name],"local_boxes":local[image_name],
                "combined_boxes":combined[image_name],"ground_truth":gt,
                "matches":per_image_matches(gt,combined[image_name])}
        ranked[image_name]=sorted(combined[image_name],key=lambda b: -record["probabilities"][CLASSES.index(b[0])])[:10]
        record["ranked_top10_boxes"]=ranked[image_name]
        record["ranked_top10_matches"]=per_image_matches(gt,ranked[image_name])
        records.append(record)
        np.savez_compressed(OUT/(Path(image_name).stem+"-cams.npz"),**cams)
        print(json.dumps({"image":image_name,"active":record["active_classes"],
                         "boxes":len(record["combined_boxes"]),
                         "matches":record["matches"]}),flush=True)
    handle.remove()
    result={"checkpoint_source":"https://github.com/thtang/CheXNet-with-localization",
      "checkpoint_file":"DenseNet121_aug4_pretrain_WeightBelow1_1_0.829766922537.pkl",
      "classes":CLASSES,"thresholds":thresholds.tolist(),"samples":records,
      "scores":{"default_boxes":medical_score(truth,default),
                "local_boxes":medical_score(truth,local),
                "combined_boxes":medical_score(truth,combined),
                "ranked_top10":medical_score(truth,ranked)},
      "top10_policy":"Sort combined boxes by the predicted probability of their class; stable within each class, retain the first 10. Added for the observed box-count errors.",
      "scope":"Three official demonstration images; historical checkpoint inference.",
      "adaptations":["CPU execution; current torch/torchvision API",
          "DataParallel prefix removed; DenseNet norm.1/conv.2 keys converted",
          "PIL replaces removed scipy.misc.imread",
          "skimage resize uses bilinear constant padding without anti-aliasing",
          "Single target-layer autograd replaces deprecated backward hooks"],
      "coordinate_mapping":{"resize":[256,256],"center_crop":[224,224],
          "offset":[16,16],"scale_to_original":4},
      "versions":{"torch":torch.__version__}}
    (OUT/"historical-inference.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

def plots(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    for record in result["samples"]:
        filename=Path(record["image"]).name
        original=Image.open(ROOT/"original"/"judger_medical"/record["image"]).convert("L")
        cams=np.load(OUT/(Path(filename).stem+"-cams.npz"))
        selected=next((g[0] for g in record["ground_truth"] if g[0] in cams.files),
                      cams.files[0] if cams.files else None)
        fig,axs=plt.subplots(1,3,figsize=(13.5,4.5))
        axs[0].imshow(original,cmap="gray")
        for i,b in enumerate(record["ground_truth"]):
            axs[0].add_patch(Rectangle(b[1:3],b[3],b[4],fill=False,edgecolor="#5fffa0",linewidth=1.6))
            axs[0].text(b[1],max(15,b[2]-10),b[0],color="#5fffa0",fontsize=8,
                        bbox={"facecolor":"black","alpha":.6,"pad":1})
        axs[0].set_title(filename+" · official sample labels");axs[0].axis("off")
        y=np.arange(8)
        axs[1].barh(y,record["probabilities"],color="#2b65ba")
        axs[1].scatter(result["thresholds"],y,color="#e4863d",marker="|",s=170,label="Published threshold")
        axs[1].set(yticks=y,yticklabels=CLASSES,xlim=(0,1),xlabel="Predicted probability")
        axs[1].invert_yaxis();axs[1].legend(fontsize=8,loc="lower right")
        axs[1].set_title("Eight sigmoid outputs")
        axs[2].imshow(original,cmap="gray")
        if selected is not None:
            axs[2].imshow(cams[selected],extent=(64,960,960,64),cmap="magma",vmin=0,vmax=1,alpha=.55)
            for b in record["ground_truth"]:
                if b[0]==selected:
                    axs[2].add_patch(Rectangle(b[1:3],b[3],b[4],fill=False,edgecolor="#5fffa0",linewidth=1.8))
            for b in record["combined_boxes"]:
                if b[0]==selected:
                    axs[2].add_patch(Rectangle(b[1:3],b[3],b[4],fill=False,edgecolor="#ffffff",linewidth=1.3,linestyle="--"))
        axs[2].set_xlim(0,original.width);axs[2].set_ylim(original.height,0)
        axs[2].set_title(str(selected)+" · heatmap + boxes");axs[2].axis("off")
        fig.suptitle("Published 2017 checkpoint · green = provided GT; white = model/box-rule output",fontsize=12)
        fig.tight_layout()
        name="historical-sample-"+Path(filename).stem
        fig.savefig(OUT/(name+".png"),dpi=150,bbox_inches="tight",facecolor="white");plt.close(fig)
        with Image.open(OUT/(name+".png")) as im:im.convert("RGB").save(OUT/(name+".webp"),quality=92)

if __name__=="__main__":
    result=run_checkpoint()
    plots(result)
    print(json.dumps(result["scores"]),flush=True)
